#!/usr/bin/env python3
"""kissqy 行走模型（61 维观测 -> 14 个关节动作）的观测拼装。只参考其公开的接口合同，纯函数，不碰总线。

观测（和 kissqy 固件 obs.rs 的布局表逐项对应）：
  0..3   机身角速度 rad/s（机身坐标：x 前、y 左、z 上）
  3..6   重力方向单位向量（机身坐标，站直 = [0, 0, -1]）
  6..20  关节角 − 站姿角（14 个，不含嘴）
  20..34 关节角速度 rad/s
  34..48 上一步的策略输出
  48..51 速度指令 vx, vy, wz
  51..55 头部指令（颈俯仰、头俯仰、头偏航、头滚转）
  55..61 身体姿态指令 x, y, z, roll, pitch, yaw（x、y、yaw 训练时没用，恒 0）
动作：关节目标 = 站姿角 + 1.0 × 输出，不滤波，50 Hz。
关节顺序 = duck_bus.JOINTS 里按 左腿 5、头颈 4、右腿 5（嘴不参与）。
"""
import math
import struct

import duck_bus as db

OBS_LEN, ACT_LEN = 61, 14
ORDER = [20, 21, 22, 23, 24, 30, 31, 32, 33, 10, 11, 12, 13, 14]       # 策略的关节顺序（ID）
HOME_RAD = [math.radians(db.STAND_DEG[i]) for i in ORDER]
CMD_MAX = (0.4, 0.3, 1.0)                                               # vx m/s、vy m/s、wz rad/s（训练量程）
GYRO_RAD = 0.0175 * math.pi / 180.0                                     # 17.5 mdps / LSB
SPEED_RAD = 50.0 * 2 * math.pi / db.COUNTS                              # 舵机速度寄存器：每个计数 50 步/秒
MOUNT_DEFAULT = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)              # IMU 板 -> 机身：绕 Y 轴 +90°（kissqy 官方安装）
SYNC_ADDR, SYNC_LEN = 56, 15                                            # 舵机和 IMU 板都从 56 起读 15 字节


def _mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def _rot(q, v, inverse=False):
    """q·v·q⁻¹（inverse=True 时是 q⁻¹·v·q：世界向量换到机身坐标）。q = (w, x, y, z)。"""
    w, x, y, z = q
    if inverse:
        x, y, z = -x, -y, -z
    t = (2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0]))
    return (v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0])


def _median3(h, now):
    return tuple(sorted((h[0][k], h[1][k], now[k]))[1] for k in range(3))


NOMINAL_V = 7.4                                                         # kissqy robotd 的 nominal_voltage


def volt_scale(vbat):
    """电压补偿（kissqy robotd 默认开）：舵机的实际力度跟着电池电压走，电压低就把动作按 7.4 / 电压 放大，电压夹在 6.0~9.5 V。"""
    return NOMINAL_V / min(9.5, max(6.0, vbat)) if vbat and vbat > 0 else 1.0


def level_mount(mount, g_meas, pitch_exp, roll_exp):
    """IMU 调平：机身已知实际俯仰/侧倾（弧度，按两脚平踩地从关节角算出）时量到重力 g_meas（按当前 mount 换算的），
    返回 (新 mount, 修正角度°, 量到的 (俯仰°, 侧倾°))。修正 = 把量到的重力方向转到应有方向的最小转动，叠加在原 mount 上。
    约定：重力 = (sin 俯仰, sin 侧倾, -1) 方向；俯仰正 = 低头前倾，侧倾正 = 重力偏向机身左侧（+y）。"""
    n = math.sqrt(sum(c * c for c in g_meas))
    a = tuple(c / n for c in g_meas)
    b = (math.tan(pitch_exp), math.tan(roll_exp), -1.0)
    n = math.sqrt(sum(c * c for c in b))
    b = tuple(c / n for c in b)
    ax = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    s, c = math.sqrt(sum(v * v for v in ax)), sum(x * y for x, y in zip(a, b))
    ang = math.atan2(s, c)
    trim = (1.0, 0.0, 0.0, 0.0) if s < 1e-9 else (math.cos(ang / 2),) + tuple(v / s * math.sin(ang / 2) for v in ax)
    q = _mul(trim, tuple(mount))
    n = math.sqrt(sum(v * v for v in q))
    return (tuple(v / n for v in q), math.degrees(ang),
            (math.degrees(math.atan2(a[0], -a[2])), math.degrees(math.atan2(a[1], -a[2]))))


def body_tilt_from_legs(pos_rad):
    """两脚平踩地时机身应有的 (俯仰, 侧倾) 弧度：左腿、右腿各算一份（14 个关节角按 ORDER）。
    站姿角下脚底和机身平行（模型核对过），所以只看各关节相对站姿的偏差；髋俯仰/膝/踝每偏 1° 机身俯仰变 1°，髋滚转每偏 1° 侧倾变 1°。"""
    d = [p - h for p, h in zip(pos_rad, HOME_RAD)]
    return (-d[2] + d[3] - d[4], d[1]), (d[11] - d[12] + d[13], d[10])


class Imu:
    """IMU 板 12 字节数据块 -> 机身坐标下的角速度和重力方向；不滤波，当拍原样输出。"""

    def __init__(self, mount=MOUNT_DEFAULT):
        self.mount = tuple(mount)
        self.q = (1.0, 0.0, 0.0, 0.0)
        self.samples = 0
        self.gh = [(0.0, 0.0, 0.0)] * 2
        self.vh = [(0.0, 0.0, -1.0)] * 2

    def decode(self, block: bytes):
        gyro = _rot(self.mount, tuple(v * GYRO_RAD for v in struct.unpack("<3h", block[:6])))
        if block[6:12] != b"\0" * 6:
            x, y, z = struct.unpack("<3e", block[6:12])
            n2 = x * x + y * y + z * z
            if math.isfinite(n2) and n2 <= 1.02:
                w, mi = math.sqrt(max(0.0, 1.0 - n2)), (self.mount[0], -self.mount[1], -self.mount[2], -self.mount[3])
                q = _mul((w, x, y, z), mi)
                n = math.sqrt(sum(c * c for c in q))
                if n > 0.5:
                    self.q, self.samples = tuple(c / n for c in q), self.samples + 1
        g = _rot(self.q, (0.0, 0.0, -1.0), inverse=True)
        n = math.sqrt(sum(c * c for c in g))
        g = tuple(c / n for c in g) if n > 0.1 else (0.0, 0.0, -1.0)
        # 12-23：原来这里对角速度和重力都做三点中值，等于给姿态反馈多加一拍（20 ms）延迟、把快速变化削平；kissqy 运行端没有这一步，已去掉。
        self.gh, self.vh = [self.gh[1], gyro], [self.vh[1], g]
        return gyro, g

    @property
    def ready(self):
        return self.samples >= 3          # 收到过 3 帧有效四元数（板子开机后一直在算，不用等它收敛）


def servo_sample(d: bytes) -> dict:
    """舵机 56 起 15 字节：位置、速度（都是符号位 + 数值）、负载、电压、温度。"""
    pos, spd, load = struct.unpack("<3H", d[:6])
    return {"raw": db.signed_pos(pos), "speed": db.signed_pos(spd),
            "load": (load & 0x3FF) * (-1 if load & 0x400 else 1), "volt": d[6] / 10, "temp": d[7], "status": d[9]}


def build_obs(gyro, gravity, pos_rad, vel_rad, last_action, cmd=(0.0, 0.0, 0.0), head=(0.0, 0.0, 0.0, 0.0), body=(0.0, 0.0, 0.0)):
    """pos_rad / vel_rad / last_action 都是 14 个、按 ORDER；body = (z, roll, pitch)。返回 61 个 float。"""
    if not (len(pos_rad) == len(vel_rad) == len(last_action) == ACT_LEN):
        raise ValueError("关节量必须是 14 个")
    obs = (list(gyro) + list(gravity) + [p - h for p, h in zip(pos_rad, HOME_RAD)] + list(vel_rad) + list(last_action)
           + list(cmd) + list(head) + [0.0, 0.0, body[0], body[1], body[2], 0.0])
    assert len(obs) == OBS_LEN
    return obs


def targets_deg(action) -> dict:
    """策略输出 -> {ID: 目标角度（度）}，夹在关节限位内。"""
    out = {}
    for i, a, h in zip(ORDER, action, HOME_RAD):
        lo, hi = db.LIMIT_DEG[i]
        out[i] = min(hi, max(lo, math.degrees(h + float(a))))
    return out


class Onnx:
    """onnxruntime 单线程推理，输入 [1, 61]，输出 [1, 14]。"""

    def __init__(self, path):
        import numpy as np
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.np, self.sess = np, ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        i, o = self.sess.get_inputs()[0], self.sess.get_outputs()[0]
        if i.shape[-1] != OBS_LEN or o.shape[-1] != ACT_LEN:
            raise ValueError(f"模型是 {i.shape} -> {o.shape}，不是 {OBS_LEN} -> {ACT_LEN}")
        self.name = i.name
        self([0.0] * OBS_LEN)                                           # 预热，第一次推理慢

    def __call__(self, obs):
        a = self.sess.run(None, {self.name: self.np.asarray([obs], dtype=self.np.float32)})[0][0]
        if not self.np.isfinite(a).all():
            raise ValueError("策略输出不是有限数")
        return [float(v) for v in a]
