#!/usr/bin/env python3
"""SiamDuck 上力、回站姿、单关节小幅试动、卸力。只用标准库。

上力顺序照 kissqy 固件（hd1910.rs::arm + feetech.rs::set_torque）：
  全部卸力 -> 临时增益设成模型训练值（内存区，卸力时恢复）-> 重新读位置 -> 目标写成当前位置并回读
  -> 上力并回读 -> 任何一步失败就卸力、恢复增益。
目标读数一律按“当前读数 + 角度差”算，并且整段关节限位换算成读数后必须落在 0~4095 内
（kissqy：不让单圈关节跨过 0/4095）；不满足的关节要先在页面上“设中位”。

上力后有一个 50 Hz 线程：有轨迹就按余弦曲线慢慢走，每 0.2 s 巡查一遍舵机，
掉线 / 过热 / 欠压 / 长时间顶着大力 / 跟不上目标 -> 立刻全部卸力并记下原因。
每次操作都写日志 logs/motion_<日期>.jsonl。
"""
import os
import json
import math
import threading
import time
from pathlib import Path

import duck_bus as db
import duck_policy as dp

TICK = 0.02                  # 50 Hz
MAX_SPEED_DPS = 30.0         # 回站姿时最快的关节速度
MIN_RAMP_S = 2.0
JOG_MAX_DEG = 10.0           # 单关节试动一次最多走这么多
TEMP_MAX_C = 70
VOLT_MIN, VOLT_MAX = 6.4, 8.6     # 上力前的门槛
VOLT_TRIP, VOLT_TRIP_S = 5.5, 0.5  # 运行中：低于它并持续这么久才卸力（12-22 迈步瞬间掉到 6.3 V，单次读数就卸力是误杀）
LOAD_STALL, STALL_S = 850, 2.0       # 负载（千分比）连续这么久顶在这以上 = 堵住了
TRACK_ERR_DEG, TRACK_S = 25.0, 1.0   # 实际位置离目标这么远且持续这么久 = 跟不上/被卡住
MISS_MAX = 3
CNT_PER_DEG = db.COUNTS / 360.0
CMD_TIMEOUT_S = 0.6          # 页面这么久没再发速度指令 -> 速度归零（原地站着）
DIAG_DELAYS_S = (0.3, 0.6, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 15, 30)   # 成批掉线后在这些时刻各探一次总线
DOWN_MAX_S = 20.0                    # 倒地后模型自己起身，这么久还没站起来才卸力
TARGET_ALPHA = {30: 0.5, 31: 0.5, 32: 0.5, 33: 0.5}   # kissqy 这个行走模型的运行端目标滤波：头颈 0.5，腿 0.7（deployment-execution.json）
LEG_ALPHA = 0.7
# kissqy 的技能模型（都是 61 -> 14、基准姿态和行走相同、动作缩放 1.0、增益 5、目标不滤波；见 robotd/src/control.rs 和各模型 manifest）
SKILL_S = {"kick_left": 0.5, "roulade": 1.0}   # 一次性技能的运行窗口（秒）：指令全零，到时间交回行走模型
PICK_PERIOD_S, PICK_END = 4.0, 0.7             # 低头捡东西：相位 0 -> 0.7（2.8 秒），指令 = (cos 2πφ, sin 2πφ, 0)
RISE_S = 1.0                                   # 站起来：起坐模型带“站”标志跑这么久再交回行走模型
HEAD_MAX = (1.1, 1.1, 1.4, 0.31)               # 头部指令量程 rad：颈俯仰、头俯仰、头偏航、头滚转（相对站姿）
ROULADE_MIN_V = 7.4                           # 前滚翻前静止电压下限：12-23 静止 7.2 V 时翻到一半主板掉电死机（带载压降 1.1~1.5 V）；kissqy 训练电压 7.4~8.0 V
MOUTH_OPEN_DEG = 25.0                          # 嘴（ID 34）张开角度；限位 -5~30°
SKILL_CN = {"sit": "坐下", "stand": "站起来", "ground_pick": "低头捡东西", "kick_left": "左脚踢", "roulade": "前滚翻"}
FALL_GZ, FALL_TICKS = -0.5, 5        # 重力 z 分量连续这么多拍大于它（倾斜超过 60°）= 倒了
SENSE_MISS_MAX = 5           # 连续这么多拍同步读不全 -> 卸力
UPRIGHT_GZ = -0.9            # 启动行走时机身要基本直立（倾斜 < 26°）


class MotionError(Exception):
    pass


class Motion:
    def __init__(self, bus: db.Bus, calib: db.Calib, log_dir: Path, clock=time.time, sleep=time.sleep):
        self.bus, self.calib, self.log_dir = bus, calib, Path(log_dir)
        self.clock, self.sleep = clock, sleep
        self.lock = threading.RLock()
        self.state, self.msg, self.fault = "relaxed", "已卸力", ""
        self.ids, self.gain_p, self.saved_gains = [], None, {}
        self.base = {}                 # ID -> (上力时的读数, 上力时的角度, 方向)
        self.goal_deg = {}             # ID -> 当前下发的目标角度
        self.traj = None               # (开始时间, 时长, {ID: (起, 止)})
        self.thread, self.stop_flag = None, threading.Event()
        self.last = {}                 # ID -> 最近一次巡查读到的状态
        self.policy_path = None        # kissqy 行走模型 onnx
        self.net, self.mount = None, dp.MOUNT_DEFAULT
        self.nets = {}                 # 技能模型：名字 -> onnx（用到才加载）
        self.wz_trim = 0.0             # 走偏补偿 rad/s：有速度指令时加到转向指令上（临时手段，根治要靠零位精标）
        try:                                   # 这台机器 IMU 板的安装朝向（板 -> 机身，w x y z）；没有文件就按 kissqy 官方装法
            self.mount = tuple(float(v) for v in json.loads((self.log_dir.parent / "imu_mount.json").read_text(encoding="utf-8"))["mount_wxyz"])
        except (OSError, ValueError, KeyError):
            pass
        self.imu = dp.Imu(self.mount)
        self.pol = None                # 行走时的运行状态
        self.sample = {}               # ID -> 最近一次同步读到的舵机数据（行走时页面读这个，不再占总线）
        self.imu_now = None            # (角速度, 重力方向)

    # ---- 日志 ----
    def _log(self, event, **kw):
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / time.strftime("motion_%Y%m%d.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "event": event, **kw}, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # ---- 上力前检查 ----
    def plan(self, ids=None) -> list:
        """每个关节：现在的角度、站姿目标、限位换算成读数的范围，以及不能上力的原因（没有就是空）。"""
        data, rows = self.calib.load(), []
        for i, name, cn in db.JOINTS:
            if ids is not None and i not in ids:
                continue
            s, e = self.bus.servo(i), data.get(i)
            row = {"id": i, "cn": cn, "why": "", "need_mid": False, "stand_deg": db.STAND_DEG[i]}
            if s is None:
                row["why"] = "不在线"
            elif e is None or "zero" not in e or not e.get("dir_ok"):
                row["why"] = "没标定完（零位和方向都要）"
            else:
                ang, d = db.angle_deg(s["raw"], e), e["dir"]
                lo, hi = db.LIMIT_DEG[i]
                ends = sorted(s["raw"] + d * (a - ang) * CNT_PER_DEG for a in (lo, hi))
                row.update(raw=s["raw"], angle_deg=ang, dir=d, raw_lo=round(ends[0]), raw_hi=round(ends[1]),
                           volt=s["volt"], temp=s["temp"], torque=s["torque"])
                if ends[0] < 0 or ends[1] > db.COUNTS - 1:
                    room = 178.0 - max(abs(lo), abs(hi))
                    row["need_mid"] = True
                    row["mid_ok"] = abs(ang) <= room
                    row["why"] = (f"活动范围换成读数是 {round(ends[0])}~{round(ends[1])}，超出 0~4095，要先设中位"
                                  + ("" if row["mid_ok"] else f"（设之前把它掰到 ±{room:.0f}° 以内，现在 {ang:.0f}°）"))
                elif not lo - 3 <= ang <= hi + 3:
                    row["why"] = f"现在 {ang:.1f}°，在限位 {lo}~{hi}° 之外，先用手掰回来或重新标定"
                elif not VOLT_MIN <= s["volt"] <= VOLT_MAX:
                    row["why"] = f"电压 {s['volt']} V 不在 {VOLT_MIN}~{VOLT_MAX} V"
                elif s["temp"] >= TEMP_MAX_C:
                    row["why"] = f"温度 {s['temp']}℃ 太高"
            rows.append(row)
        return rows

    # ---- 设中位（写舵机 EEPROM，只由人在页面上点）----
    def midpoint(self, i: int) -> dict:
        with self.lock:
            if self.state != "relaxed":
                raise MotionError("先卸力再设中位")
            row = self.plan([i])[0]
            if "angle_deg" not in row:
                raise MotionError(f"ID {i}：{row['why']}")
            lo, hi = db.LIMIT_DEG[i]
            if abs(row["angle_deg"]) > 178.0 - max(abs(lo), abs(hi)):
                raise MotionError(f"ID {i}：{row['why']}")
            r = self.bus.set_midpoint(i)
            # 偏移只是把读数整体平移：现在读 2048 的地方就是刚才算出的角度，标定直接跟着改，不用重标
            self.calib.set_zero(i, 2048, row["angle_deg"])
            self._log("midpoint", id=i, angle_deg=row["angle_deg"], **{k: v for k, v in r.items() if k != "id"})
            return {**r, "angle_deg": row["angle_deg"]}

    # ---- 上力 ----
    def power_on(self, ids, gain_p: int) -> dict:
        with self.lock:
            if self.state != "relaxed":
                raise MotionError("已经上力了，先卸力")
            ids = [i for i in db.IDS if i in set(ids)]
            if not ids:
                raise MotionError("没有选关节")
            bad = [f"{r['id']} {r['cn']}：{r['why']}" for r in self.plan(ids) if r["why"]]
            if bad:
                raise MotionError("不能上力：" + "；".join(bad))
            if self.bus.torque_off():                                   # 全部确认卸力后才动增益
                raise MotionError("有舵机卸力没应答，不上力")
            self.saved_gains = self.bus.set_gains(gain_p, ids)
            try:
                data, raw = self.calib.load(), {}
                for i in ids:                                            # 设完增益后重新读，不用之前的旧读数
                    s = self.bus.servo(i)
                    if s is None or not 0 <= s["raw"] <= db.COUNTS - 1:
                        raise MotionError(f"ID {i} 读数 {None if s is None else s['raw']} 不能用")
                    raw[i] = s["raw"]
                self.bus.write_goals(raw)
                for i in ids:
                    if self.bus.read_word(i, db.REG_GOAL) != raw[i]:
                        raise MotionError(f"ID {i} 目标没写成当前位置，不上力")
                failed = self.bus.torque_on(ids)
                if failed:
                    raise MotionError(f"上力没确认：{failed}")
            except Exception:
                self.bus.torque_off()
                self.bus.restore_gains(self.saved_gains)
                self.saved_gains = {}
                raise
            self.ids, self.gain_p = ids, int(gain_p)
            self.base = {i: (raw[i], db.angle_deg(raw[i], data[i]), data[i]["dir"]) for i in ids}
            self.goal_deg = {i: self.base[i][1] for i in ids}
            self.traj, self.fault, self.last = None, "", {}
            self.state, self.msg = "holding", f"已上力 {len(ids)} 个关节，保持当前位置（增益 P={gain_p}）"
            self._log("power_on", ids=ids, gain_p=gain_p, raw=raw)
            self.stop_flag.clear()
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            return self.status()

    def _raw(self, i: int, deg: float) -> int:
        raw0, ang0, d = self.base[i]
        lo, hi = db.LIMIT_DEG[i]
        return int(round(raw0 + d * (min(hi, max(lo, deg)) - ang0) * CNT_PER_DEG))

    def _start_traj(self, targets: dict, what: str):
        lo_hi = {i: (self.goal_deg[i], min(db.LIMIT_DEG[i][1], max(db.LIMIT_DEG[i][0], t))) for i, t in targets.items()}
        far = max(abs(b - a) for a, b in lo_hi.values())
        dur = max(MIN_RAMP_S if len(lo_hi) > 1 else 0.6, far / MAX_SPEED_DPS)
        self.traj = (self.clock(), dur, lo_hi)
        self.state, self.msg = "moving", f"{what}（{dur:.1f} 秒）"
        self._log("traj", what=what, seconds=round(dur, 2), targets={i: round(v[1], 2) for i, v in lo_hi.items()})

    def go_stand(self) -> dict:
        with self.lock:
            if self.state != "holding":
                raise MotionError("要先上力并停稳才能回站姿" if self.state != "moving" else "正在动，等它停")
            self._start_traj({i: db.STAND_DEG[i] for i in self.ids}, "慢慢回站姿")
            return self.status()

    def jog(self, i: int, delta_deg: float) -> dict:
        with self.lock:
            if self.state != "holding":
                raise MotionError("要先上力并停稳才能试动")
            if i not in self.ids:
                raise MotionError(f"ID {i} 没上力")
            if abs(delta_deg) > JOG_MAX_DEG:
                raise MotionError(f"一次最多试 ±{JOG_MAX_DEG:.0f}°")
            self._start_traj({i: self.goal_deg[i] + float(delta_deg)}, f"关节 {i} 试动 {delta_deg:+.0f}°")
            return self.status()

    # ---- 行走模型 ----
    def _net(self):
        if self.net is None:
            if not self.policy_path or not Path(self.policy_path).is_file():
                raise MotionError(f"行走模型文件不在：{self.policy_path}")
            self.net = dp.Onnx(self.policy_path)
        return self.net

    def _skill_net(self, name: str):
        """技能模型和行走模型放在同一个目录：kissqy_<名字>.onnx。"""
        if name not in self.nets:
            path = Path(self.policy_path).parent / f"kissqy_{name}.onnx" if self.policy_path else None
            if path is None or not path.is_file():
                raise MotionError(f"板上没有这个技能的模型：{path}")
            self.nets[name] = dp.Onnx(path)
        return self.nets[name]

    def sense(self, data=None):
        """一次同步读拿到 IMU + 15 个舵机。返回 (角速度, 重力, 14 个关节角 rad, 14 个关节速度 rad/s, 缺的 ID)。"""
        data = data or self.calib.load()
        rx = self.bus.sync_read(dp.SYNC_ADDR, dp.SYNC_LEN, [db.IMU_ID] + db.IDS)
        missing = [i for i in [db.IMU_ID] + db.IDS if i not in rx]
        if db.IMU_ID in rx and rx[db.IMU_ID][13] & 0x07 == 0:
            self.imu_now = self.imu.decode(rx[db.IMU_ID][:12])
        for i in db.IDS:
            if i in rx:
                self.sample[i] = dp.servo_sample(rx[i])
        pos, vel = [], []
        for i in dp.ORDER:
            sm, e = self.sample.get(i), data.get(i)
            if sm is None or e is None or "zero" not in e:
                raise MotionError(f"ID {i} 没有读数或没标定")
            pos.append(math.radians(db.angle_deg(sm["raw"], e)))
            vel.append(e["dir"] * sm["speed"] * dp.SPEED_RAD)
        if self.imu_now is None:
            raise MotionError("IMU 没有数据")
        return self.imu_now[0], self.imu_now[1], pos, vel, missing

    def policy_probe(self) -> dict:
        """不动舵机：读几次传感器、拼观测、跑一次模型，看重力方向和模型输出是否合理。"""
        with self.lock:
            if self.state in ("policy", "moving"):
                raise MotionError("正在动，停下来再自检")
            net, t0 = self._net(), time.perf_counter()
            for _ in range(4):
                gyro, grav, pos, vel, missing = self.sense()
                self.sleep(0.01)
            t1 = time.perf_counter()
            act = net(dp.build_obs(gyro, grav, pos, vel, [0.0] * dp.ACT_LEN))
            t2 = time.perf_counter()
            tg = dp.targets_deg(act)
            return {"gravity": [round(v, 3) for v in grav], "gyro_rad_s": [round(v, 3) for v in gyro],
                    "tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, -grav[2])))), 1), "imu_ready": self.imu.ready,
                    "mount_wxyz": [round(v, 4) for v in self.mount],
                    "missing": missing, "sense_ms": round((t1 - t0) * 250 - 10, 2), "infer_ms": round((t2 - t1) * 1000, 2),
                    "pos_minus_stand_deg": {i: round(math.degrees(p - h), 1) for i, p, h in zip(dp.ORDER, pos, dp.HOME_RAD)},
                    "first_target_minus_stand_deg": {i: round(tg[i] - db.STAND_DEG[i], 1) for i in dp.ORDER}}

    def imu_level(self) -> dict:
        """IMU 调平标定：鸭子上力保持站姿、两脚平踩在水平地面上不动时点。读 1 秒 IMU 取平均，按关节角算出机身此刻应有的
        俯仰/侧倾，两者之差就是 IMU 板的安装偏角，叠加进 mount 存到 imu_mount.json（开机自动读）。不动舵机。
        12-23 根因：这台 IMU 板装歪约 2.7° 侧倾，策略一直以为机身向一边歪 -> 往右走偏、左转转不动。"""
        with self.lock:
            if self.state != "holding":
                raise MotionError("先上力回到站姿、两脚平踩在水平地面上、手不要扶，再点 IMU 调平")
            gs, ps = [], []
            for _ in range(50):
                _, grav, pos, _, missing = self.sense()
                if missing:
                    raise MotionError(f"有设备没应答：{missing}")
                gs.append(grav)
                ps.append(pos)
                self.sleep(0.02)
            g = [sum(v[k] for v in gs) / len(gs) for k in range(3)]
            wob = max(max(v[k] for v in gs) - min(v[k] for v in gs) for k in range(3))
            if wob > 0.02:
                raise MotionError(f"读数在晃（重力分量变化 {wob:.3f}），等它站稳、不要碰，再点一次")
            pos = [sum(v[k] for v in ps) / len(ps) for k in range(dp.ACT_LEN)]
            (pl, rl), (pr, rr) = dp.body_tilt_from_legs(pos)
            if abs(math.degrees(pl - pr)) > 6 or abs(math.degrees(rl - rr)) > 4:
                raise MotionError(f"左右腿算出的机身姿态差太多（俯仰 {math.degrees(pl):.1f}°/{math.degrees(pr):.1f}°，侧倾 {math.degrees(rl):.1f}°/{math.degrees(rr):.1f}°），先检查腿的零位标定和脚是否踩平")
            mount, ang, (mp, mr) = dp.level_mount(self.mount, g, (pl + pr) / 2, (rl + rr) / 2)
            if ang > 10:
                raise MotionError(f"要修正 {ang:.1f}°，超过 10°：这不是装歪，是安装朝向或站姿不对，先检查")
            rec = {"mount_wxyz": [round(v, 6) for v in mount], "corrected_deg": round(ang, 2), "before_mount_wxyz": [round(v, 6) for v in self.mount],
                   "measured_pitch_roll_deg": [round(mp, 2), round(mr, 2)],
                   "expected_pitch_roll_deg": [round(math.degrees((pl + pr) / 2), 2), round(math.degrees((rl + rr) / 2), 2)],
                   "legs_pitch_deg": [round(math.degrees(pl), 2), round(math.degrees(pr), 2)], "samples": len(gs), "t": time.time()}
            path = self.log_dir.parent / "imu_mount.json"
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            self.mount, self.imu, self.imu_now = mount, dp.Imu(mount), None
            self._log("imu_level", **rec)
            return rec

    def start_policy(self) -> dict:
        with self.lock:
            if self.state != "holding":
                raise MotionError("要先上力并回到站姿、停稳，才能启动行走")
            if set(self.ids) != set(db.IDS):
                raise MotionError("行走要 15 个关节全部上力")
            if self.gain_p != db.MODEL_GAIN_P["kissqy"]:
                raise MotionError(f"这个行走模型按增益 {db.MODEL_GAIN_P['kissqy']} 训练，现在是 {self.gain_p}；卸力后用 kissqy 模型重新上力")
            off = [i for i in db.IDS if abs(self.goal_deg[i] - db.STAND_DEG[i]) > 3.0]
            if off:
                raise MotionError(f"先点“回站姿”：关节 {off} 不在站姿")
            net = self._net()
            for _ in range(4):
                gyro, grav, pos, vel, missing = self.sense()
                self.sleep(0.01)
            if missing:
                raise MotionError(f"同步读缺 {missing}")
            if not self.imu.ready:
                raise MotionError("IMU 还没有稳定输出，等 1 秒再试")
            if grav[2] > UPRIGHT_GZ:
                raise MotionError(f"机身没有站直（重力方向 {[round(v, 2) for v in grav]}，站直应接近 [0, 0, -1]）；若鸭子确实站直，是 IMU 安装朝向不对")
            self.pol = {"net": net, "last": [0.0] * dp.ACT_LEN, "cmd": (0.0, 0.0, 0.0), "cmd_t": 0.0, "prev_vel": vel, "data": self.calib.load(),
                        "skill": None, "pick": None, "sit": "up", "rise": 0.0, "head": (0.0, 0.0, 0.0, 0.0), "label": "walk",
                        "miss": 0, "fall": 0, "stall": {}, "lowv": {}, "vmin": 99.0, "tg": None, "down_t": None, "falls": 0, "rows": [], "n": 0, "slow": 0, "t0": self.clock(), "dt_max": 0.0}
            self._start_row_writer(self.pol)
            self.state, self.msg = "policy", "行走模型运行中（速度指令 0 = 原地站着）"
            self._log("policy_start", model=str(self.policy_path))
            return self.status()

    def set_cmd(self, vx: float, vy: float, wz: float) -> dict:
        if self.state != "policy" or self.pol is None:
            raise MotionError("行走模型没在运行")
        c = tuple(max(-m, min(m, float(v))) for v, m in zip((vx, vy, wz), dp.CMD_MAX))
        self.pol["cmd"], self.pol["cmd_t"] = c, self.clock()
        return {"cmd": c}

    def set_trim(self, wz: float) -> dict:
        self.wz_trim = max(-0.6, min(0.6, float(wz)))
        self._log("wz_trim", wz=self.wz_trim)
        return {"wz_trim": self.wz_trim}

    def set_head(self, neck_pitch: float, head_pitch: float, head_yaw: float, head_roll: float) -> dict:
        """头部姿态指令（相对站姿，rad）。行走和坐着时都生效；一次性技能运行时模型要求头部指令为零。"""
        if self.state != "policy" or self.pol is None:
            raise MotionError("行走模型没在运行")
        h = tuple(max(-m, min(m, float(v))) for v, m in zip((neck_pitch, head_pitch, head_yaw, head_roll), HEAD_MAX))
        self.pol["head"] = h
        return {"head": h}

    def skill(self, name: str) -> dict:
        """坐下 / 站起来 / 低头捡东西 / 左脚踢 / 前滚翻。都在行走模型运行时触发，做完自动交回行走模型（坐下除外：一直坐着、保持上力）。"""
        with self.lock:
            pol = self.pol
            if self.state != "policy" or pol is None:
                raise MotionError("先点“启动行走”，技能要在行走模型运行时触发")
            if name not in SKILL_CN:
                raise MotionError(f"没有这个技能：{name}")
            if pol["skill"] or pol["pick"] is not None or pol["sit"] == "rising":
                raise MotionError("上一个动作还没做完")
            if pol["down_t"] is not None:
                raise MotionError("鸭子倒着，等它自己起身")
            if name == "roulade" and pol.get("vbat") is not None and pol["vbat"] < ROULADE_MIN_V:
                raise MotionError(f"电池只有 {pol['vbat']:.1f} V（前滚翻要 {ROULADE_MIN_V} V 以上）：翻滚时电压再掉 1 V 多，主板会掉电死机，先换充满的电池")
            if name == "sit":
                if pol["sit"] != "up":
                    raise MotionError("已经坐着了")
                self._skill_net("sitstand")
                pol["sit"] = "sitting"
            elif name == "stand":
                if pol["sit"] != "sitting":
                    raise MotionError("现在没有坐着")
                pol["sit"], pol["rise"] = "rising", RISE_S
            else:
                if pol["sit"] != "up":
                    raise MotionError("坐着的时候先点“站起来”")
                self._skill_net(name)
                if name == "ground_pick":
                    pol["pick"] = 0.0
                else:
                    pol["skill"] = {"name": name, "remaining": SKILL_S[name]}
            self._log("skill", name=name)
            self.msg = f"技能：{SKILL_CN[name]}"
            return self.status()

    def mouth(self, open_: bool) -> dict:
        """嘴（ID 34）张开 / 合上。嘴不归行走模型管，上着力时随时可以动；合上就是咬住。"""
        with self.lock:
            if self.state not in ("holding", "policy") or 34 not in self.ids:
                raise MotionError("嘴的舵机没上力（先上力）")
            deg = MOUTH_OPEN_DEG if open_ else 0.0
            self.goal_deg[34] = deg
            self.bus.write_goals({34: self._raw(34, deg)})
            self._log("mouth", open=bool(open_))
            return {"mouth_deg": deg}

    def mouth_talk(self, deg: float) -> bool:
        """说话时嘴跟着声音张合（duck_voice 每 0.1 秒调一次）。嘴没上力返回 False，不报错、不写日志。"""
        with self.lock:
            if self.state not in ("holding", "policy") or 34 not in self.ids:
                return False
            deg = max(0.0, min(MOUTH_OPEN_DEG, float(deg)))
            self.goal_deg[34] = deg
            self.bus.write_goals({34: self._raw(34, deg)})
            return True

    def stop_policy(self) -> dict:
        with self.lock:
            if self.state != "policy":
                raise MotionError("行走模型没在运行")
            if self.pol and (self.pol["sit"] != "up" or self.pol["skill"] or self.pol["pick"] is not None):
                raise MotionError("坐着或正在做动作：先点“站起来”、等动作做完再停止（要直接放下就点卸力）")
            self._flush_policy("人工停止")
            self._start_traj({i: db.STAND_DEG[i] for i in self.ids}, "停止行走，回站姿")
            return self.status()

    def _flush_policy(self, why: str):
        pol, self.pol = self.pol, None
        if not pol:
            return
        dur = self.clock() - pol["t0"]
        self._log("policy_stop", why=why, seconds=round(dur, 1), ticks=pol["n"], slow_ticks=pol["slow"], volt_min=pol["vmin"], falls=pol["falls"], dt_max_ms=round(pol["dt_max"] * 1000, 1))
        pol["done"] = True                                               # 写盘线程把剩下的写完就退出
        if not pol.get("writer"):
            self._start_row_writer(pol)

    def _start_row_writer(self, pol):
        """逐拍日志边跑边写盘（每秒追加一次并 fsync），板子中途掉电/重启也只丢最后 1 秒。
        12-23：前滚翻那轮板子重启，停止时才写盘的日志整份丢了。"""
        path = self.log_dir / time.strftime("policy_%Y%m%d_%H%M%S.jsonl")
        pol["log_path"], pol["saved"] = str(path), 0

        def run():                                                       # 后台写盘，不拖控制线程
            while True:
                done, rows = pol.get("done"), pol["rows"]
                n = len(rows)
                if n > pol["saved"]:
                    try:
                        self.log_dir.mkdir(parents=True, exist_ok=True)
                        with open(path, "a", encoding="utf-8") as f:
                            for r in rows[pol["saved"]:n]:
                                f.write(json.dumps(r) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
                    except OSError:
                        pass
                    pol["saved"] = n
                if done:
                    return
                time.sleep(1.0)
        pol["writer"] = threading.Thread(target=run, daemon=True)
        pol["writer"].start()

    def _policy_tick(self, now) -> str:
        pol = self.pol
        try:
            gyro, grav, pos, vel, missing = self.sense(pol["data"])
        except MotionError as e:
            return str(e)
        pol["miss"] = pol["miss"] + 1 if missing else 0
        if pol["miss"] >= SENSE_MISS_MAX:
            return f"同步读连续 {SENSE_MISS_MAX} 拍缺 {missing}"
        # 技能窗口先到期再选模型（和 kissqy 运行端同一顺序）：一次性技能 > 捡东西 > 坐/起 > 行走
        if pol["skill"] and pol["skill"]["remaining"] <= 0:
            pol["skill"] = None
        if pol["pick"] is not None and pol["pick"] >= PICK_END:
            pol["pick"] = None
        if pol["sit"] == "rising" and pol["rise"] <= 0:
            pol["sit"] = "up"
        busy = bool(pol["skill"]) or pol["pick"] is not None or pol["sit"] != "up"
        if busy:                                                          # 做技能时机身本来就会大幅倾斜（前滚翻、坐下），不算摔倒
            pol["fall"] = 0
        elif pol["label"] != "walk":
            self.msg = "行走模型运行中（速度指令 0 = 原地站着）"
        pol["fall"] = pol["fall"] + 1 if grav[2] > FALL_GZ and not busy else 0
        down = pol["fall"] >= FALL_TICKS                                  # 这个模型是“行走＋倒地”联合训练的：倒了不卸力，速度指令清零让它自己起身
        if down and pol["down_t"] is None:
            pol["down_t"], pol["falls"] = now, pol["falls"] + 1
            self.msg = f"倒了，模型正在自己起身（第 {pol['falls']} 次；{DOWN_MAX_S:.0f} 秒起不来自动卸力）"
            self._log("policy_fall", n=pol["falls"], gravity=[round(v, 2) for v in grav])
        elif pol["down_t"] is not None and grav[2] < UPRIGHT_GZ:
            self._log("policy_recovered", n=pol["falls"], seconds=round(now - pol["down_t"], 1))
            pol["down_t"], self.msg = None, f"行走模型运行中（已自己起身 {pol['falls']} 次）"
        if pol["down_t"] is not None and now - pol["down_t"] >= DOWN_MAX_S:
            return f"倒了 {DOWN_MAX_S:.0f} 秒没能自己站起来（重力方向 {[round(v, 2) for v in grav]}）"
        cmd = pol["cmd"] if now - pol["cmd_t"] <= CMD_TIMEOUT_S and pol["down_t"] is None else (0.0, 0.0, 0.0)
        if any(cmd) and self.wz_trim:                                      # 只在走/转的时候补偿，站着不加
            cmd = (cmd[0], cmd[1], max(-dp.CMD_MAX[2], min(dp.CMD_MAX[2], cmd[2] + self.wz_trim)))
        net, head, label = pol["net"], pol["head"], "walk"
        if pol["skill"]:                                                  # 踢球 / 前滚翻：指令、头部全零
            label = pol["skill"]["name"]
            net, cmd, head = self._skill_net(label), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
            pol["skill"]["remaining"] -= TICK
        elif pol["pick"] is not None:                                     # 捡东西：速度指令位放相位
            a = 2 * math.pi * pol["pick"]
            net, cmd, head, label = self._skill_net("ground_pick"), (math.cos(a), math.sin(a), 0.0), (0.0, 0.0, 0.0, 0.0), "ground_pick"
            pol["pick"] += TICK / PICK_PERIOD_S
        elif pol["sit"] == "sitting":                                     # 姿态标志放在 vx 位：1 = 坐，0 = 站；头部指令照常生效
            net, cmd, label = self._skill_net("sitstand"), (1.0, 0.0, 0.0), "sit"
        elif pol["sit"] == "rising":
            net, cmd, label = self._skill_net("sitstand"), (0.0, 0.0, 0.0), "rise"
            pol["rise"] -= TICK
        pol["label"] = label
        act = net(dp.build_obs(gyro, grav, pos, pol["prev_vel"], pol["last"], cmd, head))     # 速度用上一拍的（训练里有一拍延迟）
        pol["prev_vel"], pol["last"] = vel, act
        # 电压补偿（12-23 补上，kissqy 运行端默认开）：观测里的“上一步动作”仍是模型原始输出，只放大下发的目标
        vs = sorted(self.sample[i]["volt"] for i in db.IDS if i in self.sample)
        if vs:
            pol["vbat"] = vs[len(vs) // 2] if pol.get("vbat") is None else 0.9 * pol["vbat"] + 0.1 * vs[len(vs) // 2]
        pol["vscale"] = dp.volt_scale(pol.get("vbat"))
        tg = dp.targets_deg([v * pol["vscale"] for v in act])
        if pol["tg"] and label == "walk":                                 # 目标低通只用于行走模型（只滤发给舵机的目标，喂回模型的上一步动作不滤）；技能模型不滤
            for i in tg:
                a = TARGET_ALPHA.get(i, LEG_ALPHA)
                tg[i] = a * tg[i] + (1 - a) * pol["tg"][i]
        pol["tg"] = tg
        self.goal_deg.update(tg)
        self.bus.write_goals({i: self._raw(i, tg[i]) for i in tg})
        for i in db.IDS:
            sm = self.sample[i]
            if sm["temp"] >= TEMP_MAX_C:
                return f"ID {i} 温度 {sm['temp']}℃"
            if sm["volt"] >= VOLT_TRIP:
                pol["lowv"].pop(i, None)
            elif now - pol["lowv"].setdefault(i, now) >= VOLT_TRIP_S:
                return f"ID {i} 电压 {sm['volt']} V 持续 {VOLT_TRIP_S} 秒过低，电池该充电了"
            pol["vmin"] = min(pol["vmin"], sm["volt"])
            if abs(sm["load"]) < LOAD_STALL:
                pol["stall"].pop(i, None)
            elif now - pol["stall"].setdefault(i, now) >= STALL_S:
                return f"ID {i} 负载 {sm['load']} 顶了 {STALL_S} 秒"
        pol["n"] += 1
        if len(pol["rows"]) < 50 * 900:
            pol["rows"].append({"t": round(now - pol["t0"], 3), "gyro": [round(v, 3) for v in gyro], "grav": [round(v, 3) for v in grav],
                                "pos": [round(v, 3) for v in pos], "vel": [round(v, 2) for v in vel], "act": [round(v, 3) for v in act],
                                "cmd": cmd, "load": [self.sample[i]["load"] for i in dp.ORDER], "volt": min(self.sample[i]["volt"] for i in db.IDS), "miss": missing, "down": pol["down_t"] is not None, "net": label, "vscale": round(pol["vscale"], 3)})
        return ""

    def report(self) -> dict:
        """行走时给页面用的关节表：数据来自控制线程刚读到的那一拍，不另外占总线。"""
        data, rows = self.calib.load(), []
        for i, name, cn in db.JOINTS:
            sm, e = self.sample.get(i), data.get(i) or {}
            row = {"id": i, "name": name, "cn": cn, "online": sm is not None, "zero": e.get("zero"), "dir": e.get("dir", 1),
                   "ref_deg": e.get("ref_deg"), "stand_deg": db.STAND_DEG[i], "dir_ok": bool(e.get("dir_ok", False))}
            if sm:
                row.update(sm, torque=1, angle_deg=db.angle_deg(sm["raw"], e))
            rows.append(row)
        g = self.imu_now
        imu = None if g is None else {"gyro_dps": [round(math.degrees(v), 2) for v in g[0]], "gravity": [round(v, 3) for v in g[1]],
                                      "tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, -g[1][2])))), 1)}
        return {"joints": rows, "imu": imu, "calibrated": len(rows), "dir_checked": len(rows), "complete": True, "total": len(rows), "t": time.time()}

    # ---- 卸力 ----
    def relax(self, why="人工卸力") -> dict:
        self.stop_flag.set()
        with self.lock:
            failed = self.bus.torque_off()
            left = self.bus.restore_gains(self.saved_gains) if self.saved_gains else []
            self.saved_gains = {i: self.saved_gains[i] for i in left}
            was = self.state
            self._flush_policy(why)
            self.state, self.traj, self.ids = "relaxed", None, []
            self.msg = "已卸力" + (f"；没应答 {failed}" if failed else "") + (f"；增益没恢复 {left}（断电重上即回出厂值）" if left else "")
            if was != "relaxed" or failed:
                self._log("relax", why=why, no_reply=failed, gains_not_restored=left)
            if failed and was != "relaxed" and not getattr(self, "diag_busy", False):
                self.diag_busy = True
                threading.Thread(target=self._bus_diag, args=(list(failed),), daemon=True).start()
            return {"no_reply": failed, **self.status()}

    def _bus_diag(self, lost):
        """舵机成批掉线时的取证（只读）：隔一会儿探一次，记下线上有没有杂波、谁回来了、还活着的舵机读到的电压。"""
        try:
            t0 = self.clock()
            for delay in DIAG_DELAYS_S:
                while self.clock() - t0 < delay:
                    self.sleep(0.05)
                if self.state != "relaxed":
                    return
                row = {"after_s": delay, "idle_rx": "", "raw": {}, "back": [], "still_lost": [], "alive": {}}
                with self.bus.lock:
                    row["idle_rx"] = self.bus.port.xfer(b"", 64, 0.05).hex()[:64]          # 不发任何东西，线上应该是静的
                    for i in lost[:3] + [200]:                                             # 原始应答：分清“完全没声”和“有声但是乱的”
                        row["raw"][i] = self.bus.port.xfer(db.frame(i, 0x01), 6, 0.03).hex()[:48]
                for i in lost + [200]:
                    (row["back"] if self.bus.ping(i) else row["still_lost"]).append(i)
                back = [i for i in row["back"] if i != 200]
                if back:                                                               # 先读再卸力：力矩开关还是 1、增益还是行走值 = 舵机没重启只是听不见；都回了出厂值 = 舵机自己重启过
                    row["regs"] = {}
                    for i in back:
                        tq, pd = self.bus.read(i, db.REG_TORQUE, 1), self.bus.read(i, 50, 2)
                        row["regs"][i] = {"torque": None if not tq else tq[1][0], "p": None if not pd else pd[1][0], "d": None if not pd else pd[1][1]}
                if back:                                                               # 掉线时没收到卸力指令的，回来后补发，不留一个还上着力的舵机
                    row["torque_off_failed"] = self.bus.torque_off(back)
                for i in db.IDS:
                    if i not in lost:
                        sv = self.bus.servo(i)
                        if sv:
                            row["alive"][i] = {"volt": sv["volt"], "temp": sv["temp"], "status": sv["status"], "err": sv["err"]}
                self._log("bus_diag", lost=lost, **row)
                if not row["still_lost"]:
                    return
        finally:
            self.diag_busy = False

    def _trip(self, why: str):
        self.fault = why
        self._log("fault", why=why, last=self.last)
        self.relax("保护：" + why)
        self.msg = "保护卸力：" + why

    # ---- 50 Hz 线程 ----
    def _run(self):
        miss, stall_t, track_t, n = {}, {}, {}, 0
        while not self.stop_flag.is_set():
            t0 = self.clock()
            try:
                with self.lock:
                    if self.stop_flag.is_set() or self.state == "relaxed":
                        return
                    if self.state == "policy":
                        why = self._policy_tick(t0)
                        if why:
                            self._trip(why)
                            return
                        dt = self.clock() - t0
                        self.pol["dt_max"] = max(self.pol["dt_max"], dt)
                        self.pol["slow"] += dt > TICK
                    elif self.traj:
                        ts, dur, lo_hi = self.traj
                        k = min(1.0, (t0 - ts) / dur)
                        k2 = 0.5 - 0.5 * math.cos(math.pi * k)
                        for i, (a, b) in lo_hi.items():
                            self.goal_deg[i] = a + (b - a) * k2
                        self.bus.write_goals({i: self._raw(i, self.goal_deg[i]) for i in lo_hi})
                        if k >= 1.0:
                            self.traj, self.state, self.msg = None, "holding", "到位，保持中"
                    n += 1
                    if n % 10 == 0 and self.state != "policy":
                        why = self._check(t0, miss, stall_t, track_t)
                        if why:
                            self._trip(why)
                            return
            except Exception as e:                                       # 线程里出任何错都先卸力
                self._trip(f"控制线程出错 {type(e).__name__}: {e}")
                return
            self.sleep(max(0.0, TICK - (self.clock() - t0)))

    def _check(self, now, miss, stall_t, track_t) -> str:
        for i in self.ids:
            s = self.bus.servo(i)
            if s is None:
                miss[i] = miss.get(i, 0) + 1
                if miss[i] >= MISS_MAX:
                    return f"ID {i} 连续 {MISS_MAX} 次没应答"
                continue
            miss[i] = 0
            raw0, ang0, d = self.base[i]
            ang = ang0 + d * (s["raw"] - raw0) / CNT_PER_DEG
            err = ang - self.goal_deg[i]
            self.last[i] = {"angle_deg": round(ang, 1), "err_deg": round(err, 1), "load": s["load"], "temp": s["temp"], "volt": s["volt"]}
            if s["temp"] >= TEMP_MAX_C:
                return f"ID {i} 温度 {s['temp']}℃"
            if s["torque"] == 0:
                return f"ID {i} 自己掉力了（舵机内部保护，状态 {s['status']}）"
            volt_t = self.__dict__.setdefault("_volt_t", {})
            for cond, t, limit, text in ((s["volt"] < VOLT_TRIP, volt_t, VOLT_TRIP_S, f"电压 {s['volt']} V 持续过低"),
                                         (abs(s["load"]) >= LOAD_STALL, stall_t, STALL_S, f"负载 {s['load']} 顶了 {STALL_S} 秒"),
                                         (abs(err) >= TRACK_ERR_DEG, track_t, TRACK_S, f"离目标 {err:.0f}° 超过 {TRACK_S} 秒")):
                if not cond:
                    t.pop(i, None)
                elif now - t.setdefault(i, now) >= limit:
                    return f"ID {i} {text}"
        return ""

    def status(self) -> dict:
        pol = self.pol
        return {"state": self.state, "msg": self.msg, "fault": self.fault, "ids": list(self.ids), "gain_p": self.gain_p,
                "policy": None if not pol else {"cmd": pol["cmd"] if self.clock() - pol["cmd_t"] <= CMD_TIMEOUT_S else (0.0, 0.0, 0.0), "ticks": pol["n"],
                                                 "net": pol["label"], "sit": pol["sit"], "head": pol["head"],
                                                 "busy": bool(pol["skill"]) or pol["pick"] is not None or pol["sit"] == "rising",
                                                 "slow_ticks": pol["slow"], "dt_max_ms": round(pol["dt_max"] * 1000, 1), "volt_min": pol["vmin"],
                                                 "gravity": None if self.imu_now is None else [round(v, 2) for v in self.imu_now[1]]},
                "cmd_max": dp.CMD_MAX, "wz_trim": self.wz_trim, "head_max": HEAD_MAX, "skills": SKILL_CN,
                "goal_deg": {i: round(v, 1) for i, v in self.goal_deg.items()} if self.state != "relaxed" else {},
                "last": dict(self.last) if self.state != "relaxed" else {}}
