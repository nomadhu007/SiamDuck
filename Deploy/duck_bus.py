#!/usr/bin/env python3
"""SiamDuck 舵机总线（飞特 SCS 协议，/dev/ttyS2，1 Mbps）+ 关节零位标定。只用标准库。

12-22 实测：15 个 HD-1910-C001 舵机（ID 10~14 右腿、20~24 左腿、30~34 头颈）和 kissqy IMU 板（ID 200）
都讲飞特帧 `FF FF ID LEN INST/ERR 参数… 校验`，校验 = ~(ID+LEN+…) & 0xFF。

本模块是总线的底层读写和标定文件；什么时候上力、往哪走由 duck_motion.py 决定。
写 EEPROM 的只有 set_midpoint（把当前位置设为 2048，改偏移寄存器 31），只能由人在页面上点。

标定数据：每个关节 {"zero": 零位时的原始读数, "dir": +1/-1}；
关节角（度）= dir × (原始读数 − zero) × 360 / 4096，折到 ±180。
"""
import json
import math
import os
import struct
import threading
import time
from pathlib import Path

COUNTS = 4096
REG_TORQUE, REG_STATE, REG_IMU = 40, 56, 124
REG_GAIN = 50                # 内存区临时增益：50 = P，51 = D（EEPROM 里的是 21/22，不写）
MODEL_GAIN_P = {"kissqy": 5, "siamduck": 8}   # 各模型训练时的舵机内部 P（kissqy 合同 kp_fw 5；我们自己训练用 8）
IMU_ID = 200
GYRO_DPS = 0.0175            # 17.5 mdps / LSB
# (ID, 仿真模型里的关节名, 中文名)，顺序 = 策略的关节顺序以模型元数据为准，这里只用于显示
JOINTS = [
    (10, "right_hip_yaw", "右髋偏航"), (11, "right_hip_roll", "右髋滚转"), (12, "right_hip_pitch", "右髋俯仰"),
    (13, "right_knee", "右膝"), (14, "right_ankle", "右踝"),
    (20, "left_hip_yaw", "左髋偏航"), (21, "left_hip_roll", "左髋滚转"), (22, "left_hip_pitch", "左髋俯仰"),
    (23, "left_knee", "左膝"), (24, "left_ankle", "左踝"),
    (30, "neck_pitch", "颈俯仰"), (31, "head_pitch", "头俯仰"), (32, "head_yaw", "头偏航"),
    (33, "head_roll", "头滚转"), (34, "mouth", "嘴"),
]
IDS = [j[0] for j in JOINTS]
# 训练的默认站姿（仿真 STAND 关键帧 = 导出模型元数据 default_joint_pos，单位度）。标定架卡住的就是这个姿态。
STAND_RAD = {"left_hip_yaw": 0.0, "left_hip_roll": -0.0873, "left_hip_pitch": -0.4579, "left_knee": -0.0049, "left_ankle": 0.4530,
             "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0, "mouth": 0.0,
             "right_hip_yaw": 0.0, "right_hip_roll": 0.0873, "right_hip_pitch": 0.4579, "right_knee": 0.0049, "right_ankle": -0.4530}
STAND_DEG = {i: round(math.degrees(STAND_RAD[n]), 3) for i, n, _ in JOINTS}
LEG_IDS = [i for i in IDS if i < 30]
# 关节限位（度，仿真模型 jnt_range）。目标一律夹在这里面；舵机读数换算后也必须整段落在 0~4095 内。
LIMIT_DEG = {10: (-30, 25), 11: (-22, 22), 12: (-90, 90), 13: (-90, 90), 14: (-90, 90),
             20: (-25, 30), 21: (-22, 22), 22: (-90, 90), 23: (-90, 90), 24: (-90, 90),
             30: (-90, 60), 31: (-90, 90), 32: (-170, 170), 33: (-25, 25), 34: (-5, 30)}
REG_GOAL, REG_OFFSET, REG_LOCK, REG_MODEL = 42, 31, 55, 0


def frame(dev_id: int, inst: int, params: bytes = b"") -> bytes:
    body = bytes([dev_id, len(params) + 2, inst]) + params
    return b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])


def parse_reply(rx: bytes, dev_id: int, n: int):
    """返回 (错误位, 数据) 或 None。rx 可以带着半双工回声，取最后一个合法帧。"""
    head = bytes([0xFF, 0xFF, dev_id, n + 2])
    i = rx.rfind(head)
    if i < 0 or len(rx) < i + 6 + n:
        return None
    f = rx[i:i + 6 + n]
    if (~sum(f[2:5 + n])) & 0xFF != f[5 + n]:
        return None
    return f[4], f[5:5 + n]


def signed_word(pos: int) -> int:
    """位置 -> 飞特的“符号位 + 数值”16 位字（不是补码）。"""
    if not -32767 <= pos <= 32767:
        raise ValueError(f"位置 {pos} 超出 ±32767")
    return abs(pos) | (0x8000 if pos < 0 else 0)


def signed_pos(raw: int) -> int:
    """飞特位置：最高位是符号位。"""
    return -(raw & 0x7FFF) if raw & 0x8000 else raw


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class SerialPort:
    """/dev/ttyS2 的最小封装（termios）。"""

    def __init__(self, dev="/dev/ttyS2"):
        import termios
        self._t = termios
        self.fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        a = termios.tcgetattr(self.fd)
        a[0] = a[1] = a[3] = 0
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = termios.B1000000
        termios.tcsetattr(self.fd, termios.TCSANOW, a)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self.echo = True             # 半双工回声：先假定有，第一次收到不带回声的应答就改掉

    def xfer(self, tx: bytes, want: int, wait: float = 0.02) -> bytes:
        import select
        self._t.tcflush(self.fd, self._t.TCIFLUSH)
        os.write(self.fd, tx)
        rx, t = b"", time.time()
        while time.time() - t < wait and len(rx) < want + (len(tx) if self.echo else 0):
            if select.select([self.fd], [], [], 0.001)[0]:
                rx += os.read(self.fd, 512)
        if self.echo and rx and not rx.startswith(tx):        # 这个串口收不到自己发的字节：以后不再等回声
            self.echo = False
        return rx

    def close(self):
        os.close(self.fd)


class Bus:
    def __init__(self, port):
        self.port = port
        self.lock = threading.Lock()

    def _x(self, tx: bytes, want: int, wait: float = 0.02) -> bytes:
        """发一帧、收应答，并去掉半双工回声（ping 帧和它的应答格式相同，不去掉回声会把自己的回声当成应答）。"""
        rx = self.port.xfer(tx, want, wait)
        return rx[len(tx):] if rx.startswith(tx) else rx

    def ping(self, i: int) -> bool:
        with self.lock:
            return parse_reply(self._x(frame(i, 0x01), 6), i, 0) is not None

    def read(self, i: int, addr: int, n: int, tries: int = 3):
        with self.lock:
            for _ in range(tries):
                r = parse_reply(self._x(frame(i, 0x02, bytes([addr, n])), 6 + n, 0.03), i, n)
                if r is not None:
                    return r
        return None

    def torque_off(self, ids=IDS) -> list:
        """逐个写 40 号寄存器 = 0 并等应答；返回没有应答的 ID。"""
        failed = []
        with self.lock:
            for i in ids:
                if parse_reply(self._x(frame(i, 0x03, bytes([REG_TORQUE, 0])), 6), i, 0) is None:
                    failed.append(i)
        return failed

    def write(self, i: int, addr: int, data: bytes) -> bool:
        with self.lock:
            return parse_reply(self._x(frame(i, 0x03, bytes([addr]) + bytes(data)), 6), i, 0) is not None

    def sync_write(self, addr: int, rows: dict):
        """同步写（0x83，广播，舵机不应答）：rows = {ID: 数据}，每个数据等长。"""
        n = {len(d) for d in rows.values()}
        if len(n) != 1:
            raise ValueError("同步写每个舵机的数据必须等长")
        body = bytes([addr, n.pop()]) + b"".join(bytes([i]) + bytes(d) for i, d in rows.items())
        with self.lock:
            self._x(frame(0xFE, 0x83, body), 0, 0.004)

    def sync_read(self, addr: int, n: int, ids) -> dict:
        """同步读（0x82）：一帧请求，各设备按顺序各回一帧。返回 {ID: 数据}，没回的不在里面。"""
        ids = list(ids)
        with self.lock:
            rx = self._x(frame(0xFE, 0x82, bytes([addr, n] + ids)), len(ids) * (6 + n), 0.006 + 0.0012 * len(ids))
        out = {}
        for i in ids:
            r = parse_reply(rx, i, n)
            if r is not None:
                out[i] = r[1]
        return out

    def write_goals(self, goals: dict):
        """目标位置（地址 42 起 6 字节：位置 + 时间 0 + 速度 0，和 kissqy 固件一致；不写加速度 41）。只接受 0~4095。"""
        for i, g in goals.items():
            if not 0 <= int(g) <= COUNTS - 1:
                raise ValueError(f"ID {i} 目标 {g} 超出 0~4095，不发")
        self.sync_write(REG_GOAL, {i: struct.pack("<H", signed_word(int(g))) + b"\0\0\0\0" for i, g in goals.items()})

    def read_word(self, i: int, addr: int):
        r = self.read(i, addr, 2)
        return None if r is None else r[1][0] | r[1][1] << 8

    def torque_on(self, ids) -> list:
        """逐个上力并回读；返回没确认的 ID。调用前目标必须已经写成当前位置。"""
        failed = []
        for i in ids:
            self.write(i, REG_TORQUE, b"\x01")
            t = self.read(i, REG_TORQUE, 1)
            if t is None or t[1][0] != 1:
                failed.append(i)
        return failed

    def set_midpoint(self, i: int) -> dict:
        """把舵机当前位置设为 2048（飞特 0x0B 指令，舵机自己改 EEPROM 偏移 31）。照 kissqy 固件的流程：
        核对型号 -> 必须卸力 -> 解锁 55 -> 发一次 0x0B -> 读回位置 = 2048 且偏移变了 -> 回锁并复核。"""
        ident = self.read(i, REG_MODEL, 8)
        if ident is None:
            raise IOError(f"ID {i} 没有应答")
        d = ident[1]
        if d[0] != 3 or d[3] != 10 or d[5] != i or not 43 <= d[1] <= 59:
            raise IOError(f"ID {i} 不是已核对过的 HD-1910 固件（{list(d[:6])}），不设中位")
        t = self.read(i, REG_TORQUE, 1)
        if t is None or t[1][0] != 0:
            raise IOError(f"ID {i} 还在上力，先卸力")
        before, old = self.read_word(i, REG_STATE), self.read_word(i, REG_OFFSET)
        if before is None or old is None:
            raise IOError(f"ID {i} 读位置/偏移失败")
        if before == 2048:
            return {"id": i, "before": 2048, "offset": old, "changed": False}

        def lock(v):
            self.write(i, REG_LOCK, bytes([v]))
            r = self.read(i, REG_LOCK, 1)
            if r is None or r[1][0] != v:
                raise IOError(f"ID {i} EEPROM 锁读回不一致")

        lock(0)
        try:
            with self.lock:
                self._x(frame(i, 0x0B), 6, 0.03)             # 只发一次，应答丢了也不重发
            end, new = time.time() + 0.3, None
            while time.time() < end:
                pos, off = self.read_word(i, REG_STATE), self.read_word(i, REG_OFFSET)
                if pos == 2048 and off is not None and off != old:
                    new = off
                    break
                time.sleep(0.005)
        finally:
            lock(1)
        if new is None or self.read_word(i, REG_STATE) != 2048:
            raise IOError(f"ID {i} 中位没有确认（位置 {self.read_word(i, REG_STATE)}，偏移 {self.read_word(i, REG_OFFSET)}）")
        return {"id": i, "before": signed_pos(before), "offset": new, "changed": True}

    def set_gains(self, p: int, ids=IDS) -> dict:
        """上力前把舵机内存里的临时增益设成模型训练时的值（地址 50 = P，51 = D 置 0），不动 EEPROM（21/22）。

        出厂是 P 32 / D 40，比训练用的硬 4~6 倍，不改的话策略一迈步关节就冲过头（彩虹1号 12-16 的摔倒根因）。
        只在全部舵机卸力时才改；每个写完回读，任何一步失败就把已改的恢复并报错。
        返回 {ID: (原 P, 原 D)}，卸力后交给 restore_gains。
        """
        if not 1 <= int(p) <= 32:
            raise ValueError(f"增益 P={p} 超出 1~32")
        saved = {}
        try:
            for i in ids:
                t, g = self.read(i, REG_TORQUE, 1), self.read(i, REG_GAIN, 2)
                if t is None or g is None:
                    raise IOError(f"ID {i} 没有应答")
                if t[1][0] != 0:
                    raise IOError(f"ID {i} 还在上力，先卸力再改增益")
                saved[i] = (g[1][0], g[1][1])
                self.write(i, REG_GAIN, bytes([int(p), 0]))
                back = self.read(i, REG_GAIN, 2)
                if back is None or tuple(back[1]) != (int(p), 0):
                    raise IOError(f"ID {i} 增益回读不对：{None if back is None else list(back[1])}")
        except Exception:
            self.restore_gains(saved)
            raise
        return saved

    def restore_gains(self, saved: dict) -> list:
        """把 set_gains 改过的增益写回原值；返回没恢复成功的 ID。"""
        failed = []
        for i, (p, d) in saved.items():
            self.write(i, REG_GAIN, bytes([p, d]))
            back = self.read(i, REG_GAIN, 2)
            if back is None or tuple(back[1]) != (p, d):
                failed.append(i)
        return failed

    def servo(self, i: int):
        r = self.read(i, REG_STATE, 10)
        t = self.read(i, REG_TORQUE, 1)
        if r is None:
            return None
        err, d = r
        load = d[4] | d[5] << 8
        return {"raw": signed_pos(d[0] | d[1] << 8), "load": (load & 0x3FF) * (-1 if load & 0x400 else 1),
                "volt": d[6] / 10, "temp": d[7], "status": d[9], "err": err, "torque": None if t is None else t[1][0]}

    def imu(self):
        r = self.read(IMU_ID, REG_IMU, 12)
        if r is None:
            return None
        d = r[1]
        gyro = [round(v * GYRO_DPS, 3) for v in struct.unpack("<3h", d[:6])]
        x, y, z = struct.unpack("<3e", d[6:])
        w = math.sqrt(max(0.0, 1.0 - x * x - y * y - z * z))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))
        return {"gyro_dps": gyro, "quat_xyzw": [round(v, 4) for v in (x, y, z, w)], "tilt_deg": round(tilt, 2), "block": bytes(d).hex()}


class Calib:
    """calib.json：{"<id>": {"ref_raw": 读数, "ref_deg": 当时的已知角度, "dir": 1|-1, "t": 时间}}，原子写。

    零位读数 zero = ref_raw − dir × ref_deg × 4096 / 360，读出时现算：先记姿态还是先定方向，顺序无所谓。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def load(self) -> dict:
        try:
            data = {int(k): v for k, v in json.loads(self.path.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError):
            return {}
        for e in data.values():
            e.setdefault("dir", 1)
            if "ref_raw" in e:
                e["zero"] = int(round(e["ref_raw"] - e["dir"] * e.get("ref_deg", 0.0) * COUNTS / 360.0))
        return data

    def _save(self, data: dict):
        tmp = self.path.with_suffix(".tmp")
        keep = {str(k): {f: v[f] for f in ("ref_raw", "ref_deg", "dir", "dir_ok", "t") if f in v} for k, v in sorted(data.items())}
        tmp.write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def set_zero(self, i: int, raw: int, angle_deg: float = 0.0):
        """关节此刻在 angle_deg（已知角度）处、读数 raw -> 反推零位读数。"""
        if i not in IDS:
            raise ValueError(f"未知关节 ID {i}")
        if not -180.0 <= float(angle_deg) <= 180.0:
            raise ValueError("已知角度要在 ±180° 内")
        with self.lock:
            data = self.load()
            old = data.get(i, {})
            data[i] = {"ref_raw": int(raw), "ref_deg": float(angle_deg), "dir": old.get("dir", 1), "dir_ok": bool(old.get("dir_ok", False)), "t": int(time.time())}
            self._save(data)
            return self.load()[i]

    def set_dir(self, i: int, d: int):
        if i not in IDS or d not in (1, -1):
            raise ValueError("关节 ID 或方向不对（方向只能是 1 / -1）")
        with self.lock:
            data = self.load()
            data[i] = {**data.get(i, {}), "dir": d, "dir_ok": True}      # 设方向（哪怕设成原值）= 人已经照图核对过
            self._save(data)
            return self.load()[i]


def angle_deg(raw: int, entry: dict):
    if entry is None or "zero" not in entry:
        return None
    return round(wrap_deg(entry.get("dir", 1) * (raw - entry["zero"]) * 360.0 / COUNTS), 2)


# 2 节锂电池静置电压 → 电量（每节 4.20 V 满、3.30 V 空）。舵机读数分辨率 0.1 V，发力时会被拉低，所以取一段时间里的最高值。
BATT_CURVE = ((8.40, 100), (8.12, 90), (7.96, 80), (7.84, 70), (7.74, 60), (7.64, 50), (7.58, 40), (7.54, 30), (7.48, 20), (7.36, 10), (6.90, 5), (6.60, 0))
BATT_LOW_V, BATT_EMPTY_V, BATT_WINDOW_S = 7.5, 7.2, 10.0


class Battery:
    """用舵机回报的电压估电池电量。update() 传入这一拍各舵机的电压，返回 {volt, now, pct, level, text}。"""

    def __init__(self, clock=time.time):
        self.clock, self.hist = clock, []

    def update(self, volts):
        volts, now = sorted(v for v in volts if v), self.clock()
        if volts:
            self.hist.append((now, volts[len(volts) // 2]))              # 各舵机取中位数，不受个别线损大的影响
        self.hist = [h for h in self.hist if now - h[0] <= BATT_WINDOW_S]
        if not self.hist:
            return None
        v = max(h[1] for h in self.hist)                                 # 近 10 秒最高 ≈ 不发力时的电压
        pct = 0
        for (v1, p1), (v0, p0) in zip(BATT_CURVE, BATT_CURVE[1:]):
            if v >= v1:
                pct = p1
                break
            if v >= v0:
                pct = round(p0 + (p1 - p0) * (v - v0) / (v1 - v0))
                break
        else:
            pct = 100 if v >= BATT_CURVE[0][0] else 0
        level = "empty" if v < BATT_EMPTY_V else "low" if v < BATT_LOW_V else "ok"
        text = {"empty": "该换电池了", "low": "电量偏低", "ok": ""}[level]
        return {"volt": round(v, 1), "now": self.hist[-1][1], "pct": pct, "level": level, "text": text}


def joints_report(bus: Bus, calib: Calib) -> dict:
    data, rows = calib.load(), []
    for i, name, cn in JOINTS:
        s = bus.servo(i)
        e = data.get(i)
        row = {"id": i, "name": name, "cn": cn, "online": s is not None, "zero": (e or {}).get("zero"), "dir": (e or {}).get("dir", 1),
               "ref_deg": (e or {}).get("ref_deg"), "stand_deg": STAND_DEG[i], "dir_ok": bool((e or {}).get("dir_ok", False))}
        if s:
            row.update(s)
            row["angle_deg"] = angle_deg(s["raw"], e)
        rows.append(row)
    done = sum(1 for r in rows if r["zero"] is not None)
    # 在站姿（非 0°）标定时，方向弄反会让零位差 2×站姿角，而显示的角度照样等于站姿角 -> 方向必须逐个核对
    return {"joints": rows, "imu": bus.imu(), "calibrated": done, "dir_checked": sum(1 for r in rows if r["dir_ok"]),
            "complete": all(r["zero"] is not None and r["dir_ok"] for r in rows), "total": len(rows), "t": time.time()}
