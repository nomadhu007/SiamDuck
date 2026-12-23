#!/usr/bin/env python3
"""SiamDuck 走偏根因复现：同一个行走模型，逐项注入“真机才有”的偏差，看哪一项让它往一边偏。

每个 case = (IMU 安装偏差 roll/pitch/yaw 度, 关节零位偏差 {关节名: 度}, 陀螺零偏 rad/s)，
每个 case × 每条指令 各 k 个环境。观测随机化里的 IMU 偏差、编码器偏差、观测噪声全部关掉，
只留物理随机化，保证看到的偏差只来自注入项。

  注入方式（都在环境外面做，等价于真机）：
    IMU 偏 R      -> 策略看到的角速度/重力 = R·真值
    关节零位偏 δ  -> 真实关节角 = 策略以为的角 + δ：目标 += δ，观测关节角 -= δ，观测上一步动作保持策略原始输出

  MICRODUCK_SERVO_JSON=... MICRODUCK_KP_FW=5 uv run --no-sync python scripts/siamduck_drift.py <walk.onnx> --cases cases.json
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from velstand_bench import Bench, OnnxMLP, build_env  # noqa: E402

from mjlab_microduck import layout  # noqa: E402

CMDS = [("fwd0.3", (0.3, 0, 0)), ("fwd0.15", (0.15, 0, 0)), ("left0.6", (0, 0, 0.6)), ("right0.6", (0, 0, -0.6)), ("stand", (0, 0, 0))]


def rot(roll, pitch, yaw):
    r, p, y = (math.radians(v) for v in (roll, pitch, yaw))
    cx, sx, cy, sy, cz, sz = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--cases", required=True)
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep-dr", action="store_true")
    ap.add_argument("--rise", action="store_true", help="倒地起身测试：每个 case 三种起始（趴/仰/侧）各 k 个，零指令 12 秒")
    ap.add_argument("--alpha-leg", type=float, default=1.0, help="起身测试：运行端目标低通，腿的新值权重（真机 0.7）")
    ap.add_argument("--alpha-head", type=float, default=1.0, help="起身测试：头颈的新值权重（真机 0.5）")
    ap.add_argument("--joint-rand", type=float, default=0.0, help="起身测试：倒地时关节随机摆放的比例（真机摔倒后腿和头是乱的）")
    ap.add_argument("--so3", type=float, default=0.0, help="起身测试：任意朝向落地的比例")
    ap.add_argument("--mass-scale", type=float, default=1.0, help="整机质量倍率（所有刚体质量和惯量同乘）")
    ap.add_argument("--headsig", action="store_true", help="统计 头偏航角加速度 与 机身偏航角加速度 的相关（策略看到的量），用来和真机日志比方向")
    ap.add_argument("--clamp", action="store_true", help="起身测试：像真机运行端一样把目标角度夹在关节限位内（仿真默认不夹，靠超限目标多出力）")
    ap.add_argument("--sig", action="store_true", help="打印可与真机日志对比的特征量")
    ap.add_argument("--zero-action", action="store_true", help="不跑模型，只保持站姿（动作恒 0）")
    a = ap.parse_args()
    cases = json.load(open(a.cases, encoding="utf-8"))
    k, dev = a.k, a.device
    N = len(cases) * len(CMDS) * k
    torch.manual_seed(0)

    import velstand_bench as vb
    orig = vb.make_microduck_velstand_env_cfg

    def patched(**kw):
        cfg = orig(**kw)
        if not a.keep_dr:
            cfg.events.pop("encoder_bias", None)
            for name in ("base_ang_vel", "projected_gravity"):
                t = cfg.observations["actor"].terms[name]
                if t.params and "max_angle_deg" in t.params:
                    t.params["max_angle_deg"] = 0.0
            cfg.observations["actor"].enable_corruption = False
        return cfg

    vb.make_microduck_velstand_env_cfg = patched
    env = build_env(N, dev, 0)
    if a.mass_scale != 1.0:
        mm = env.sim.model
        before = float(mm.body_mass[0].sum())
        mm.body_mass[:] = mm.body_mass * a.mass_scale
        mm.body_inertia[:] = mm.body_inertia * a.mass_scale
        print(f"质量倍率 {a.mass_scale}: {before:.3f} -> {float(mm.body_mass[0].sum()):.3f} kg", flush=True)
    bench = Bench(env)
    pol = OnnxMLP(a.onnx, dev)

    cid = torch.arange(N, device=dev) // (len(CMDS) * k)
    mid = (torch.arange(N, device=dev) // k) % len(CMDS)
    twist = torch.tensor([c for _, c in CMDS], dtype=torch.float, device=dev)[mid]
    body = torch.zeros(N, 6, device=dev)
    R = torch.stack([rot(*c.get("imu", (0, 0, 0))) for c in cases]).to(dev)[cid]          # N,3,3
    gb = torch.tensor([c.get("gyro_bias", (0, 0, 0)) for c in cases], dtype=torch.float, device=dev)[cid]
    delta = torch.zeros(len(cases), layout.N_JOINTS, device=dev)
    for i, c in enumerate(cases):
        for name, deg in c.get("joints", {}).items():
            delta[i, layout.JOINT_NAMES.index(name)] = math.radians(deg)
    sign = torch.ones(len(cases), layout.N_JOINTS, device=dev)
    for i, c in enumerate(cases):
        for name in c.get("flip", []):          # 方向标反：真实(相对站姿) = −策略以为的
            sign[i, layout.JOINT_NAMES.index(name)] = -1.0
    delta, sign = delta[cid], sign[cid]
    O = layout.OBS

    def see(obs, last_pol):
        o = obs.clone()
        o[:, O["ang_vel"][0]:O["ang_vel"][1]] = torch.einsum("nij,nj->ni", R, obs[:, 0:3]) + gb
        o[:, O["gravity"][0]:O["gravity"][1]] = torch.einsum("nij,nj->ni", R, obs[:, 3:6])
        o[:, O["joint_pos"][0]:O["joint_pos"][1]] = (o[:, O["joint_pos"][0]:O["joint_pos"][1]] - delta) * sign
        o[:, O["joint_vel"][0]:O["joint_vel"][1]] *= sign
        o[:, O["last_action"][0]:O["last_action"][1]] = last_pol
        return o

    env.reset()
    if a.rise:
        from mjlab_microduck.tasks import mdp as m
        FAM = [("face-down", 1.0, 0.0), ("face-up", 0.0, 0.0), ("side", 0.0, 1.0)]
        fam = (torch.arange(N, device=dev) // k) % len(CMDS)
        twist[:] = 0.0
        for fi, (_, fd, side) in enumerate(FAM):
            ids = (fam == fi).nonzero().flatten()
            m.maybe_set_random_prone_orientation(env, ids, prone_prob=1.0, face_down_prob=fd, side_prob=side,
                                                 prone_z_min=0.05, prone_z_max=0.09, joint_random_prob=a.joint_rand, joint_range_frac=0.9, so3_prob=a.so3)
            env.sim.data.qvel[ids] = 0.0
        bench.set_commands(twist, body)
        obs = bench.refresh_obs()["actor"]
        last = torch.zeros(N, layout.N_JOINTS, device=dev)
        alpha = torch.full((layout.N_JOINTS,), a.alpha_leg, device=dev)
        for n_ in ("neck_pitch", "head_pitch", "head_yaw", "head_roll"):
            alpha[layout.JOINT_NAMES.index(n_)] = a.alpha_head
        filt = None
        t_up = torch.full((N,), float("nan"), device=dev)          # 第一次连续站稳 0.5 秒的时刻
        run = torch.zeros(N, device=dev)
        for step in range(int(12.0 / bench.dt)):
            act = pol(see(obs, last))
            last = act.clone()                                       # 喂回模型的是原始输出
            filt = act if filt is None else alpha * act + (1 - alpha) * filt
            if a.clamp:                                              # 目标 = 站姿 + 动作，夹到关节范围再换回动作
                if step == 0:
                    rob = bench.robot
                    sj = [rob.joint_names.index(n_) for n_ in layout.JOINT_NAMES]
                    home_q = rob.data.default_joint_pos[0, sj]
                    lim = rob.data.joint_pos_limits[0, sj] if hasattr(rob.data, "joint_pos_limits") else rob.data.soft_joint_pos_limits[0, sj]
                    print("限位(度) 髋滚转", [round(float(v) * 57.3) for v in lim[layout.JOINT_NAMES.index("left_hip_roll")]], flush=True)
                tgt = (home_q + filt * sign + delta).clamp(lim[:, 0], lim[:, 1])
                filt_send = tgt - home_q
            else:
                filt_send = filt * sign + delta
            obs = env.step(filt_send)[0]["actor"]
            bench.set_commands(twist, body)
            s_ = bench.state()
            ok = (s_["tilt"] < 30) & (s_["z"] > 0.08)
            run = torch.where(ok, run + bench.dt, torch.zeros_like(run))
            t_up = torch.where(torch.isnan(t_up) & (run >= 0.5), torch.full_like(t_up, (step + 1) * bench.dt - 0.5), t_up)
        s_ = bench.state()
        up = (s_["tilt"] < 30) & (s_["z"] > 0.08)
        print(f"滤波 腿 {a.alpha_leg} 头 {a.alpha_head}；每格：12 秒后站着 % / 3.5 秒内站起 % / 起身用时中位数 秒")
        print(f"{'case':34s} " + " ".join(f"{f[0]:>20s}" for f in FAM))
        for i, c in enumerate(cases):
            cells = []
            for fi in range(len(FAM)):
                mk = (cid == i) & (fam == fi)
                tt = t_up[mk]
                med = tt[~torch.isnan(tt)].median().item() if (~torch.isnan(tt)).any() else float("nan")
                cells.append(f"{100 * up[mk].float().mean().item():5.0f} /{100 * (tt <= 3.5).float().mean().item():4.0f} /{med:5.1f}")
            print(f"{c['name']:34s} " + " ".join(f"{x:>20s}" for x in cells), flush=True)
        return
    bench.set_commands(twist, body)
    obs = bench.refresh_obs()["actor"]
    last = torch.zeros(N, layout.N_JOINTS, device=dev)
    T, t0 = int(a.seconds / bench.dt), int(3.0 / bench.dt)
    keys = ("wz", "vx", "vy", "roll", "pitch")
    acc = {q: torch.zeros(N, device=dev) for q in keys}
    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    JL, JR = layout.JOINT_NAMES.index("left_hip_yaw"), layout.JOINT_NAMES.index("right_hip_yaw")
    st = torch.zeros(N, 12, device=dev)   # 策略看到的量：Σwz Σvl Σvr Σwz² Σvl² Σvr² Σwz·vl Σwz·vr Σact_l Σact_r Σpos_l Σpos_r
    HY = layout.JOINT_NAMES.index("head_yaw")
    hs = []
    for step in range(T):
        seen = see(obs, last)
        act = pol(seen)
        if a.headsig:
            hs.append(torch.stack([seen[:, O["joint_vel"][0] + HY], seen[:, O["ang_vel"][0] + 2]], -1).cpu())
        if step >= t0:
            wz_o = seen[:, O["ang_vel"][0] + 2]
            vl, vr = seen[:, O["joint_vel"][0] + JL], seen[:, O["joint_vel"][0] + JR]
            st += torch.stack([wz_o, vl, vr, wz_o**2, vl**2, vr**2, wz_o * vl, wz_o * vr, act[:, JL], act[:, JR],
                               seen[:, O["joint_pos"][0] + JL], seen[:, O["joint_pos"][0] + JR]], -1)
        if a.zero_action:
            act = torch.zeros_like(act)
        last = act.clone()
        obs = env.step(act * sign + delta)[0]["actor"]
        bench.set_commands(twist, body)
        s = bench.state()
        s["vy"] = bench.robot.data.root_link_lin_vel_b[:, 1]
        fell |= s["tilt"] > 60
        if step >= t0:
            for q in keys:
                acc[q] += s[q]
    if a.headsig:
        import numpy as np
        H = torch.stack(hs).numpy()                                  # T,N,2
        hacc = np.gradient(H, bench.dt, axis=0)
        for i, c in enumerate(cases):
            mk = (cid == i).cpu().numpy()
            for lab, cm in (("全部指令", mk), ("零指令", mk & (twist.abs().sum(1) == 0).cpu().numpy())):
                x, y = hacc[t0:, cm, 0].ravel(), hacc[t0:, cm, 1].ravel()
                big = np.abs(x) > 15
                if big.sum() > 30:
                    print(f"头偏航-机身偏航 角加速度  {c['name']:24s} {lab}: 相关 {np.corrcoef(x[big], y[big])[0, 1]:+.2f} 斜率 {np.polyfit(x[big], y[big], 1)[0]:+.3f} 样本 {int(big.sum())}", flush=True)
                else:
                    print(f"头偏航-机身偏航 角加速度  {c['name']:24s} {lab}: 快转样本太少（{int(big.sum())}）", flush=True)
    n = T - t0
    rows = []
    print(f"{'case':34s} " + " ".join(f"{c:>26s}" for c, _ in CMDS))
    print(f"{'':34s} " + " ".join(f"{'vx    wz   fell%':>26s}" for _ in CMDS))
    for i, c in enumerate(cases):
        cells, rec = [], {"case": c["name"]}
        for j, (cn, _) in enumerate(CMDS):
            g = (cid == i) & (mid == j)
            ok = g & ~fell
            m = {q: (acc[q][ok] / n).mean().item() if ok.any() else float("nan") for q in keys}
            m["fell"] = 100 * fell[g].float().mean().item()
            rec[cn] = {q: round(v, 3) for q, v in m.items()}
            cells.append((f"r{m['roll']:+.1f} p{m['pitch']:+.1f} {m['fell']:3.0f}" if a.zero_action else f"{m['vx']:+.2f} {m['wz']:+.2f} {m['fell']:3.0f}").rjust(26))
        if a.sig:
            sig = []
            for j, (cn, _) in enumerate(CMDS):
                ok = (cid == i) & (mid == j) & ~fell
                if not ok.any():
                    sig.append(f"{cn}: -")
                    continue
                q = (st[ok] / n).mean(0)
                cr = lambda sxy, sx, sy, sxx, syy: ((sxy - sx * sy) / ((sxx - sx * sx).clamp(min=1e-9) * (syy - sy * sy).clamp(min=1e-9)).sqrt()).item()
                sig.append(f"{cn}: corr(wz,vL)={cr(q[6], q[0], q[1], q[3], q[4]):+.2f} corr(wz,vR)={cr(q[7], q[0], q[2], q[3], q[5]):+.2f} act L{q[8]:+.3f} R{q[9]:+.3f} pos L{q[10]:+.3f} R{q[11]:+.3f}")
            rec["sig"] = sig
        rows.append(rec)
        print(f"{c['name']:34s} " + " ".join(cells), flush=True)
        for line in rec.get("sig", []):
            print("      " + line)
    if a.out:
        json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
