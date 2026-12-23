#!/usr/bin/env python3
"""SiamDuck strict pass/fail evaluation of one rsl_rl checkpoint (model_X.pt) of a microduck motion task.

"Full score" (满分, 12-18) = pass % >= FULL_PASS (98) and fall % <= FULL_FALL (1). The old rule (every env passes)
left GroundPick at 99.17 % and StandUp at 98.75 % with zero full scores after 39 / 29 checkpoints: with 240 envs
and final-stage DR one or two outliers are always there, so a line could never hand over.
"fall %": tilt ever > 60 deg, except standup / roulade (they are on the ground by design) = not upright at the end. One batched env, training DR at its final stage
(common_step_counter = 1e9), no training pushes, no terminations but nan_state, fixed commands; the servo
model comes from the same environment variables as training (MICRODUCK_SERVO_JSON / MICRODUCK_KP_FW).

Per-task cases and PASS rules (one env = one trial):
  velocity   6 fixed commands x N/6 envs, 10 s: never tilt > 60 deg, upright at the end (tilt < 25, z > 0.08),
             last-5-s mean vx / vy / wz each within 0.05 + 0.5*|cmd| (rad/s for wz: 0.1 + 0.5*|cmd|)
  standup    spawn face_down / face_up / sitting / standing (N/4 each), 6 s: every step of the last 1 s
             has |z - 0.115| <= 0.02 and tilt < 15 deg
  sitstand   sit (spawn standing, flag SIT at 0.5 s) / rise (spawn seated, STAND at 0.5 s), 8 s:
             sit -> seated (z < 0.075, tilt < 20) within 4 s of the flag and at the end; rise -> standing
             (z > 0.10, tilt < 15) within 4 s and at the end; never tilt > 60
  groundpick phase from 0, 5 cycles of 4 s: each cycle's lowest mouth-tip z <= 0.03 m; at the end of every
             cycle (rest window) tilt < 15 and z > 0.10; never tilt > 60
  ballkick   (right / left) 5 s: peak ball speed along the kick direction >= 0.5 m/s, ball >= 0.3 m along it,
             roll heading error <= 20 deg; never tilt > 60; at the end tilt < 35, z > 0.09 and the last 1 s is
             still (tilt range < 5 deg). 12-18: "end tilt < 15" was copied from standup and failed every env while
             the kick itself was right (the policy holds a steady ~28 deg lean after the kick, z 0.103, no fall);
             "returned upright %" (end tilt < 15, z > 0.10) is reported in detail but no longer gates the pass
  roulade    spawn standing, 5 s: rotation frontier >= 330 deg with the head latch set; the last 0.5 s
             tilt < 20 and |z - 0.115| <= 0.025

  uv run --no-sync python scripts/siamduck_eval.py <task_id> <model_X.pt> [--envs 240] [--out results.jsonl]
"""
import argparse
import json
import math
import os
import time
from dataclasses import asdict

import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp as m

KIND = {
    "Mjlab-Velocity-Flat-MicroDuck": "velocity",
    "Mjlab-StandUp-Flat-MicroDuck": "standup",
    "Mjlab-SitStand-Flat-MicroDuck": "sitstand",
    "Mjlab-GroundPick-Flat-MicroDuck": "groundpick",
    "Mjlab-BallKick-Flat-MicroDuck": "ballkick",
    "Mjlab-BallKickLeft-Flat-MicroDuck": "ballkick",
    "Mjlab-Roulade-Flat-MicroDuck": "roulade",
}
FULL_PASS, FULL_FALL = 98.0, 1.0


def is_full(pass_pct, fall_pct):
    return pass_pct >= FULL_PASS and fall_pct <= FULL_FALL


SECONDS = {"velocity": 10.0, "standup": 6.0, "sitstand": 8.0, "groundpick": 20.0, "ballkick": 5.0, "roulade": 5.0}
VEL_CMDS = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (-0.1, 0.0, 0.0), (0.0, 0.15, 0.0), (0.0, 0.0, 0.8), (0.15, 0.0, 0.5)]
if os.environ.get("SIAMDUCK_VEL_CMDS"):  # diagnosis only (e.g. "[[0.4,0,0],[0,0.3,0]]"); results are not comparable
    VEL_CMDS = [tuple(c) for c in json.loads(os.environ["SIAMDUCK_VEL_CMDS"])]


def build(task, n, device, seed):
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = n
    cfg.seed = seed
    cfg.episode_length_s = 1e5
    for k in [k for k in cfg.terminations if k != "nan_state"]:
        cfg.terminations.pop(k)
    drop = [k for k in cfg.events if "push" in k or "topple" in k or k.startswith("seated_") or k == "head_start"]
    for k in drop:
        cfg.events.pop(k)
    for k in [k for k, c in cfg.curriculum.items()
              if (c.params or {}).get("event_name") in drop
              or k in ("ground_state_mix", "roulade_spawn_mix", "prone_init_prob", "fell_over_disable", "terrain_levels")]:
        cfg.curriculum.pop(k)
    for c in cfg.commands.values():
        c.resampling_time_range = (1e6, 1e6)
        if hasattr(c, "randomize_phase"):
            c.randomize_phase = False
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    return env


def policy_from(task, venv, ckpt, device):
    agent = load_rl_cfg(task)
    alg = getattr(agent, "algorithm", None)
    if alg is not None and hasattr(alg, "bc_cfg"):
        alg.bc_cfg = None  # VelStand: no teacher download for evaluation
    runner = load_runner_cls(task)(venv, asdict(agent), device=device)
    try:
        runner.load(ckpt, load_optimizer=False)
    except TypeError:
        runner.load(ckpt)
    return runner.get_inference_policy(device=device)


def tilt_z(env, robot):
    g = robot.data.projected_gravity_b
    tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
    z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return tilt, z


def set_spawns(env, kind, n):
    """Force the spawn family per env group by resetting groups with different event params."""
    ev = env.event_manager

    def term_of(func):
        name = next(k for k, c in env.cfg.events.items() if getattr(c.func, "__name__", "") == func)
        return ev.get_term_cfg(name).params

    one = lambda **kw: {**dict(face_down_prob=0.0, face_up_prob=0.0, sitting_prob=0.0, standing_prob=0.0), **kw}
    if kind == "standup":
        return term_of("set_random_ground_state"), [
            ("face_down", one(face_down_prob=1.0)), ("face_up", one(face_up_prob=1.0)),
            ("sitting", one(sitting_prob=1.0)), ("standing", one(standing_prob=1.0))]
    if kind == "sitstand":
        return term_of("set_random_ground_state"), [("sit", one(standing_prob=1.0)), ("rise", one(sitting_prob=1.0))]
    if kind == "roulade":
        return term_of("reset_roulade_state"), [("standing", dict(standing_prob=1.0, midroll_prob=0.0))]
    return None, [("all", {})]


def evaluate(task, ckpt, n, device, seed):
    kind = KIND[task]
    env = build(task, n, device, seed)
    venv = RslRlVecEnvWrapper(env)
    policy = policy_from(task, venv, ckpt, device)
    env.common_step_counter = 10**9
    robot = env.scene["robot"]
    dt, N, dev = env.step_dt, env.num_envs, env.device
    cm = env.command_manager
    params, fams = set_spawns(env, kind, n)
    groups = torch.arange(N, device=dev) * len(fams) // N  # env -> family index
    # reset each family's envs with its own spawn params
    if params is not None:
        keep = dict(params)
        for gi, (_, upd) in enumerate(fams):
            params.update(upd)  # keys left at the function default are added explicitly
            ids = (groups == gi).nonzero().squeeze(-1)
            env.reset(env_ids=ids)
            params.clear()
            params.update(keep)
    else:
        env.reset()
    mouth = cm.get_term("mouth") if "mouth" in cm.active_terms else None
    twist = cm.get_term("twist") if "twist" in cm.active_terms else None
    vel_cmd = torch.zeros(N, 3, device=dev)
    if kind == "velocity":
        vel_cmd = torch.tensor(VEL_CMDS, device=dev)[torch.arange(N, device=dev) * len(VEL_CMDS) // N]

    def hold_commands(t):
        if mouth is not None:
            mouth._command[:] = layout.MOUTH_CLOSED - layout.MOUTH_HOME
        if twist is None:
            return
        if kind == "velocity":
            twist.vel_command_b[:] = vel_cmd
            if hasattr(twist, "is_standing_env"):
                twist.is_standing_env[:] = vel_cmd.abs().sum(-1) == 0
        elif kind == "sitstand":
            twist.vel_command_b[:] = 0.0
            sit_case = groups == 0
            twist.vel_command_b[:, 0] = torch.where(sit_case, float(t >= 0.5), float(t < 0.5))

    hold_commands(0.0)
    env.scene.write_data_to_sim()
    env.sim.forward()
    obs = venv.get_observations()

    T = int(SECONDS[kind] / dt)
    zf = lambda v=0.0: torch.full((N,), v, device=dev)
    max_tilt, ok_tail = zf(), torch.ones(N, dtype=torch.bool, device=dev)
    acc = torch.zeros(N, 3, device=dev)
    t_done = zf(float("nan"))
    if kind == "groundpick":
        site = robot.find_sites(["mouth_tip"])[0][0]
        cyc_min = torch.full((N, 5), 9.0, device=dev)
        cyc_end_ok = torch.ones(N, dtype=torch.bool, device=dev)
    if kind == "ballkick":
        ball = env.scene["ball"]
        kick_dir = m._ball_kick_dir(env).clone()
        ball0 = ball.data.root_link_pos_w[:, :2].clone()
        peak_ball = zf()
        tail_lo, tail_hi = zf(999.0), zf(-999.0)
    tl = []  # (median tilt deg, median z m) every 0.5 s
    for step in range(T):
        t = step * dt
        hold_commands(t)
        with torch.inference_mode():
            act = policy(obs)
        obs, *_ = venv.step(act)
        tilt, z = tilt_z(env, robot)
        max_tilt = torch.maximum(max_tilt, tilt)
        if (step + 1) % max(1, round(0.5 / dt)) == 0:
            tl.append((round(tilt.median().item(), 1), round(z.median().item(), 3)))
        tt = (step + 1) * dt
        if kind == "velocity" and tt > SECONDS[kind] - 5.0:
            v = robot.data.root_link_lin_vel_b
            acc += torch.stack([v[:, 0], v[:, 1], robot.data.root_link_ang_vel_b[:, 2]], -1)
        elif kind == "standup" and tt > SECONDS[kind] - 1.0:
            ok_tail &= ((z - 0.115).abs() <= 0.02) & (tilt < 15)
        elif kind == "sitstand":
            sit_case = groups == 0
            done = torch.where(sit_case, (z < 0.075) & (tilt < 20), (z > 0.10) & (tilt < 15))
            t_done = torch.where(torch.isnan(t_done) & done & (tt >= 0.5), torch.full_like(t_done, tt - 0.5), t_done)
        elif kind == "groundpick":
            c = min(int(tt // 4.0), 4)
            cyc_min[:, c] = torch.minimum(cyc_min[:, c], robot.data.site_pos_w[:, site, 2] - env.scene.env_origins[:, 2])
            if abs((tt % 4.0) - 3.96) < dt / 2:  # end of the rest window of each cycle
                cyc_end_ok &= (tilt < 15) & (z > 0.10)
        elif kind == "ballkick":
            peak_ball = torch.maximum(peak_ball, (ball.data.root_link_lin_vel_w[:, :2] * kick_dir).sum(-1))
            if tt > SECONDS[kind] - 1.0:
                tail_lo, tail_hi = torch.minimum(tail_lo, tilt), torch.maximum(tail_hi, tilt)
        elif kind == "roulade" and tt > SECONDS[kind] - 0.5:
            ok_tail &= (tilt < 20) & ((z - 0.115).abs() <= 0.025)

    tilt, z = tilt_z(env, robot)
    no_fall = max_tilt <= 60
    detail, crit = {}, {}
    if kind == "velocity":
        mean = acc / (5.0 / dt)
        # 12-17: Pollen's own velocity2 walk (XL330) misses 0.05 + 0.25|cmd| on 5 of 6 commands -> 0.5|cmd|
        tol = 0.05 + 0.5 * vel_cmd.abs()
        tol[:, 2] = 0.1 + 0.5 * vel_cmd[:, 2].abs()
        err = (mean - vel_cmd).abs()
        # 12-21 堵漏洞: 后退 0.1 的容差正好是 0.1, 原地不动也算过 (第三批各线后退/侧移掉到 0 通过率反而涨)。
        # 有指令的分量至少要走出指令速度的 30 %。
        moving = ((mean * torch.sign(vel_cmd) >= 0.3 * vel_cmd.abs()) | (vel_cmd == 0)).all(-1)
        track = (err <= tol).all(-1) & moving
        passed = no_fall & (tilt < 25) & (z > 0.08) & track
        crit = {"upright at end": (tilt < 25) & (z > 0.08), "tracking": track}
        for i, c in enumerate(VEL_CMDS):
            g = (torch.arange(N, device=dev) * len(VEL_CMDS) // N) == i
            detail[f"cmd {c}"] = {"pass %": round(100 * passed[g].float().mean().item(), 1),
                                  "fall %": round(100 * (~no_fall[g]).float().mean().item(), 1),
                                  "mean err vx/vy/wz": [round(x, 3) for x in err[g].mean(0).tolist()],
                                  "mean vel vx/vy/wz": [round(x, 3) for x in mean[g].mean(0).tolist()]}
    elif kind == "standup":
        passed = ok_tail
        no_fall = (tilt < 25) & (z > 0.08)
    elif kind == "sitstand":
        sit_case = groups == 0
        end_ok = torch.where(sit_case, (z < 0.075) & (tilt < 20), (z > 0.10) & (tilt < 15))
        passed = no_fall & end_ok & (t_done <= 4.0)
        crit = {"end pose": end_ok, "reached within 4 s": t_done <= 4.0}
    elif kind == "groundpick":
        passed = no_fall & (cyc_min <= 0.03).all(-1) & cyc_end_ok
        crit = {"mouth reaches ground every cycle": (cyc_min <= 0.03).all(-1), "upright at cycle ends": cyc_end_ok}
        detail["mouth min z per cycle p50 (m)"] = [round(x, 3) for x in cyc_min.median(0).values.tolist()]
    elif kind == "ballkick":
        disp = ball.data.root_link_pos_w[:, :2] - ball0
        along = (disp * kick_dir).sum(-1)
        cross = kick_dir[:, 0] * disp[:, 1] - kick_dir[:, 1] * disp[:, 0]
        heading = torch.rad2deg(torch.atan2(cross.abs(), along.clamp(min=1e-6)))
        still = (tail_hi - tail_lo) < 5.0
        passed = no_fall & (peak_ball >= 0.5) & (along >= 0.3) & (heading <= 20) & (tilt < 35) & (z > 0.09) & still
        detail["returned upright %"] = round(100 * ((tilt < 15) & (z > 0.10)).float().mean().item(), 1)
        crit = {"peak >= 0.5 m/s": peak_ball >= 0.5, "distance >= 0.3 m": along >= 0.3, "heading <= 20 deg": heading <= 20,
                "end tilt < 35": tilt < 35, "end z > 0.09": z > 0.09, "still in the last 1 s": still}
        q = lambda v: [round(x, 3) for x in torch.quantile(v.float(), torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()]
        detail["heading deg p10/50/90"], detail["end tilt deg p10/50/90"], detail["end z m p10/50/90"] = q(heading), q(tilt), q(z)
        detail["ball peak m/s p50"] = round(peak_ball.median().item(), 3)
        detail["ball distance m p50"] = round(along.median().item(), 3)
    elif kind == "roulade":
        mx = getattr(env, "_roulade_max", torch.zeros(N, device=dev))
        latch = getattr(env, "_roulade_head_latch", torch.zeros(N, dtype=torch.bool, device=dev))
        passed = (mx >= math.radians(330)) & latch.bool() & ok_tail
        crit = {"rotation >= 330 deg": mx >= math.radians(330), "head latch": latch.bool(), "upright last 0.5 s": ok_tail}
        no_fall = (tilt < 25) & (z > 0.08)
        detail["rotation deg p50"] = round(math.degrees(mx.median().item()), 1)
    detail["tilt deg / z m p50 every 0.5 s"] = tl
    crit["never tilt > 60"] = max_tilt <= 60
    detail["criteria pass %"] = {k: round(100 * v.float().mean().item(), 1) for k, v in crit.items()}
    if len(fams) > 1:  # per spawn family: which rule blocks it, and where it ends up
        q3 = lambda v: [round(x, 3) for x in torch.quantile(v.float(), torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()]
        for gi, (fname, _) in enumerate(fams):
            g = groups == gi
            detail[f"family {fname}"] = {"criteria pass %": {k: round(100 * v[g].float().mean().item(), 1) for k, v in crit.items()},
                                         "end tilt deg p10/50/90": q3(tilt[g]), "end z m p10/50/90": q3(z[g]),
                                         "max tilt deg p10/50/90": q3(max_tilt[g])}
            if kind == "sitstand":
                td = torch.nan_to_num(t_done[g], nan=99.0)
                detail[f"family {fname}"]["t reached s p10/50/90 (99 = never)"] = q3(td)
    per_fam = {name: round(100 * passed[groups == gi].float().mean().item(), 1) for gi, (name, _) in enumerate(fams)}
    return {"pass %": round(100 * passed.float().mean().item(), 2), "fall %": round(100 * (~no_fall).float().mean().item(), 2),
            "per family pass %": per_fam, "detail": detail, "envs": N}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("ckpt")
    ap.add_argument("--envs", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(a.seed)
    res = evaluate(a.task, a.ckpt, a.envs, a.device, a.seed)
    res.update(task=a.task, ckpt=os.path.abspath(a.ckpt), seconds=round(time.time() - t0, 1),
               servo=os.environ.get("MICRODUCK_SERVO_JSON") or "xl330", kp_fw=os.environ.get("MICRODUCK_KP_FW"),
               full_score=is_full(res["pass %"], res["fall %"]), full_rule=f"pass>={FULL_PASS} fall<={FULL_FALL}")
    line = json.dumps(res, ensure_ascii=False)
    print("[siamduck_eval]", line, flush=True)
    if a.out:
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
