#!/usr/bin/env python3
"""SiamDuck 板上管理页面（Radxa Zero 3W）。

    ~/siamduck/venv/bin/python ~/siamduck/duck_web.py [--port 8080]

只用标准库 + numpy + onnxruntime。页面: http://siamduck.local:8080/
接口:
    GET  /healthz            服务活着 + 启动时间
    GET  /api/status         系统状态（温度/负载/内存/磁盘/WiFi/GPU/NPU/硬件接入）
    GET  /api/models         models/ 下的 onnx 及元数据、manifest 里的评测成绩、当前选用
    POST /api/bench          {"model": 文件名, "n": 300}  板上推理测速
    POST /api/active         {"slot": "walk", "model": 文件名}  选用模型（写 active.json）
    GET  /api/joints         15 个关节的实时读数/电压/温度/标定角度 + IMU（只读）
    POST /api/bus/torque_off 全部舵机卸力并恢复出厂增益（= /api/motion/relax）
    GET  /api/motion         上力状态 + 每个关节能不能上力的检查结果
    POST /api/motion/power_on {"ids": "all"|"legs"|"head"|10, "model": "kissqy"|"siamduck"}  设增益、目标=当前位置、上力（不动）
    POST /api/motion/stand   慢慢回训练站姿（要先上力）
    POST /api/motion/jog     {"id": 10, "delta_deg": 5}  单关节小幅试动（最多 ±10°）
    POST /api/motion/relax   卸力
    POST /api/policy/probe   不动舵机：读传感器 + 跑一次行走模型，核对重力方向（IMU 安装）和模型输出
    POST /api/policy/start   启动行走模型（要 15 个关节用 kissqy 增益上力并在站姿）
    POST /api/policy/cmd     {"vx": 0.1, "vy": 0, "wz": 0}  速度指令；0.6 秒内不再发就归零
    POST /api/policy/skill   {"name": "sit"|"stand"|"ground_pick"|"kick_left"|"roulade"}  技能（行走模型运行时触发；坐下后保持上力）
    POST /api/policy/trim    {"wz": 0.3}  走偏补偿 rad/s（正 = 往左补），只在有速度指令时生效
    POST /api/policy/head    {"neck_pitch": 0, "head_pitch": 0, "head_yaw": 0.5, "head_roll": 0}  头部姿态指令 rad（相对站姿）
    POST /api/motion/mouth   {"open": true}  嘴张开 / 合上（上着力就能用）
    POST /api/policy/stop    停止行走，回站姿保持
    POST /api/servo/midpoint {"id": 10 | "need"}  把舵机当前位置设为 2048（写舵机 EEPROM 偏移），标定自动跟着平移
    POST /api/calib/zero     {"id": 10 | "all" | "legs" | "head", "angle_deg": 0}  把关节当前位置记为“已知角度”（默认 0° = 零位）；
                             {"id": "legs", "pose": "stand"} = 鸭子骑在标定架上，记为训练默认站姿的角度
    POST /api/calib/dir      {"id": 10, "dir": 1 | -1}  关节正方向
    GET  /api/camera/snap    拍一张照片（PNG，960×540；?raw=1 不做亮度/白平衡修正）
    GET  /img/<名字>.png     标定参考图
本页不发任何让舵机上力或运动的指令；标定结果只写文件 calib.json，不写舵机 EEPROM。
"""
import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import duck_bus
import duck_motion
import duck_voice

import threading

_CAM_LOCK = threading.Lock()

ROOT = Path(os.environ.get("SIAMDUCK_HOME", Path(__file__).resolve().parent))
MODELS = ROOT / "models"
ACTIVE = ROOT / "active.json"
STARTED = time.time()
CALIB = duck_bus.Calib(ROOT / "calib.json")
IMG = Path(__file__).resolve().parent / "img"
_BUS = None           # 第一次用到才开串口；单测里换成假总线
CONTROL_HZ = 50  # 策略训练频率，单步推理预算 = 1000 / 50 = 20 ms


def _read(path, default=""):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def _run(cmd, timeout=4):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_temp():
    temp = _read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(temp) / 1000, 1) if temp.isdigit() else None


def system_status():
    mem = {}
    for line in _read("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        if v.strip():
            mem[k] = int(v.split()[0]) // 1024
    du = shutil.disk_usage("/")
    wifi = _run(["nmcli", "-t", "-f", "ACTIVE,SSID,SIGNAL", "dev", "wifi"])
    ssid, signal = "", None
    for line in wifi.splitlines():
        p = line.split(":")
        if p[0] in ("yes", "是") and len(p) >= 3:
            ssid, signal = p[1], int(p[2] or 0)
    ip = ""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
    except OSError:
        pass
    mods = _read("/proc/modules")
    gpu_loaded = any(m in mods for m in ("panfrost", "bifrost_kbase"))
    npu_node = _read("/proc/device-tree/npu@fde40000/status").strip("\x00") or "无节点"
    npu_ver = _read("/sys/kernel/debug/rknpu/version")
    return {
        "hostname": socket.gethostname(),
        "ip": ip,
        "uptime_s": int(float(_read("/proc/uptime", "0").split()[0])),
        "load": _read("/proc/loadavg").split()[:3],
        "temp_c": cpu_temp(),
        "mem_total_mb": mem.get("MemTotal"),
        "mem_avail_mb": mem.get("MemAvailable"),
        "disk_total_gb": round(du.total / 1e9, 1),
        "disk_free_gb": round(du.free / 1e9, 1),
        "wifi_ssid": ssid,
        "wifi_signal": signal,
        "kernel": platform.release(),
        "gpu_driver_loaded": gpu_loaded,
        "npu_dt_status": npu_node,
        "npu_driver_version": npu_ver,
        "hardware": hardware_status(),
        "service_started": int(STARTED),
    }


def _manifest():
    try:
        return json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _active():
    try:
        return json.loads(ACTIVE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _session(name):
    import onnxruntime as ort

    path = (MODELS / name).resolve()
    if path.parent != MODELS.resolve() or path.suffix != ".onnx" or not path.is_file():
        raise ValueError(f"没有这个模型: {name}")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1  # 板上跑控制循环时只给策略一个核
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


def list_models():
    man, act = _manifest(), _active()
    out = []
    for f in sorted(MODELS.glob("*.onnx")):
        item = {"file": f.name, "size_kb": f.stat().st_size // 1024, **man.get(f.name, {})}
        try:
            sess = _session(f.name)
            meta = sess.get_modelmeta().custom_metadata_map
            i, o = sess.get_inputs()[0], sess.get_outputs()[0]
            item.update(
                obs_dim=i.shape[-1],
                act_dim=o.shape[-1],
                task_id=meta.get("task_id", ""),
                checkpoint=meta.get("checkpoint", ""),
                layout=meta.get("layout", ""),
                commands=meta.get("command_names", ""),
                joints=len(meta.get("joint_names", "").split(",")) if meta.get("joint_names") else None,
            )
        except Exception as e:  # 坏文件要在页面上看得见
            item["error"] = f"{type(e).__name__}: {e}"
        item["active_slots"] = [s for s, m in act.items() if m == f.name]
        out.append(item)
    return {"models": out, "active": act, "control_hz": CONTROL_HZ}


def bench(name, n=300):
    import numpy as np

    n = max(20, min(int(n), 2000))
    sess = _session(name)
    i = sess.get_inputs()[0]
    obs = np.zeros([d if isinstance(d, int) else 1 for d in i.shape], dtype=np.float32)
    for _ in range(10):
        sess.run(None, {i.name: obs})
    ts, finite, amax = [], True, 0.0
    rng = np.random.default_rng(0)
    for _ in range(n):
        obs = rng.normal(0, 0.3, obs.shape).astype(np.float32)
        t0 = time.perf_counter()
        act = sess.run(None, {i.name: obs})[0]
        ts.append((time.perf_counter() - t0) * 1000)
        finite = finite and bool(np.isfinite(act).all())
        amax = max(amax, float(np.abs(act).max()))
    ts.sort()
    budget = 1000 / CONTROL_HZ
    return {
        "model": name,
        "n": n,
        "mean_ms": round(sum(ts) / n, 3),
        "p50_ms": round(ts[n // 2], 3),
        "p99_ms": round(ts[min(n - 1, int(n * 0.99))], 3),
        "max_ms": round(ts[-1], 3),
        "budget_ms": budget,
        "ok": finite and ts[min(n - 1, int(n * 0.99))] < budget * 0.25,
        "output_finite": finite,
        "output_abs_max": round(amax, 3),
        "temp_c": cpu_temp(),
    }


def set_active(slot, name):
    if slot not in ("walk", "groundpick", "standup"):
        raise ValueError(f"未知用途: {slot}")
    _session(name)  # 文件必须能加载
    act = _active()
    act[slot] = name
    tmp = ACTIVE.with_suffix(".tmp")
    tmp.write_text(json.dumps(act, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, ACTIVE)
    return act


def bus():
    global _BUS
    if _BUS is None:
        _BUS = duck_bus.Bus(duck_bus.SerialPort(os.environ.get("SIAMDUCK_BUS", "/dev/ttyS2")))
    return _BUS


_MOTION = None


def motion():
    global _MOTION
    if _MOTION is None:
        _MOTION = duck_motion.Motion(bus(), CALIB, ROOT / "logs")
        _MOTION.policy_path = ROOT / "policies" / "kissqy_walk.onnx"
    return _MOTION


def _ids(v):
    return (duck_bus.IDS if v == "all" else duck_bus.LEG_IDS if v == "legs"
            else [i for i in duck_bus.IDS if i >= 30] if v == "head" else [int(v)])


BATTERY = duck_bus.Battery()


def motion_status():
    m = motion()
    st = m.status()
    st["plan"] = m.plan() if st["state"] == "relaxed" else []
    st["ready"] = bool(st["plan"]) and not any(r["why"] for r in st["plan"])
    st["gains"] = duck_bus.MODEL_GAIN_P
    return st


def midpoint(req):
    m = motion()
    if req["id"] != "need":
        return {"done": [m.midpoint(int(req["id"]))], "skipped": []}
    done, skipped = [], []
    for r in m.plan():
        if not r["need_mid"]:
            continue
        if r.get("mid_ok"):
            done.append(m.midpoint(r["id"]))
        else:
            skipped.append({"id": r["id"], "why": r["why"]})
    return {"done": done, "skipped": skipped}


_HW = {"t": 0.0, "v": None}


def hardware_status(max_age=5.0):
    """实时探测：总线上逐个 ping 15 个舵机和 IMU，看摄像头设备在不在。结果缓存 5 秒（状态页每 3 秒轮询一次）。"""
    if _HW["v"] is not None and (time.time() - _HW["t"] < max_age or (_MOTION is not None and _MOTION.state == "policy")):
        return _HW["v"]                      # 行走时不去逐个 ping，免得抢总线
    cam = os.environ.get("SIAMDUCK_CAM", "/dev/video0")
    v = {"camera": "已接入（IMX219）" if os.path.exists(cam) else "未接入", "ok": False}
    try:
        b = bus()
        on = [i for i in duck_bus.IDS if b.ping(i) or b.ping(i)]
        miss = [i for i in duck_bus.IDS if i not in on]
        v["servo_bus"] = f"已接入，{len(on)} / {len(duck_bus.IDS)} 个舵机在线" + (f"，缺 ID {miss}" if miss else "")
        m = b.imu()
        v["imu"] = f"已接入，倾角 {m['tilt_deg']}°" if m else "未接入（ID 200 没应答）"
        v["ok"] = not miss and m is not None
    except OSError as e:
        v["servo_bus"] = v["imu"] = f"串口打不开：{e.strerror or e}"
    _HW.update(t=time.time(), v=v)
    return v


def calib_zero(req):
    b = bus()
    ids = _ids(req["id"])
    if motion().state != "relaxed":
        raise ValueError("上力时不能改标定，先卸力")
    if req.get("pose") not in (None, "stand"):
        raise ValueError("pose 只能是 stand")
    out, missing = {}, []
    for i in ids:
        if i not in duck_bus.IDS:
            raise ValueError(f"未知关节 ID {i}")
        s = b.servo(i)
        if s is None:
            missing.append(i)
            continue
        out[i] = CALIB.set_zero(i, s["raw"], duck_bus.STAND_DEG[i] if req.get("pose") == "stand" else float(req.get("angle_deg", 0.0)))
    return {"saved": out, "offline": missing}


PAGE = (Path(__file__).resolve().parent / "duck_web.html")


class Handler(BaseHTTPRequestHandler):
    server_version = "SiamDuckWeb/1"

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # 只记非 2xx，避免页面轮询刷日志
        if len(args) > 1 and not str(args[1]).startswith("2"):
            super().log_message(fmt, *args)

    def do_GET(self):
        try:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/healthz":
                self._send(200, {"ok": True, "started": int(STARTED), "pid": os.getpid()})
            elif path == "/api/status":
                self._send(200, system_status())
            elif path == "/api/models":
                self._send(200, list_models())
            elif path == "/api/camera/snap":
                import cam_grab
                if not _CAM_LOCK.acquire(timeout=10):
                    raise TimeoutError("摄像头正忙")
                try:
                    png = cam_grab.snapshot(os.environ.get("SIAMDUCK_CAM", "/dev/video0"), auto="raw=1" not in self.path)
                finally:
                    _CAM_LOCK.release()
                self._send(200, png, "image/png")
            elif path == "/api/motion":
                self._send(200, motion_status())
            elif path == "/api/voice":
                self._send(200, voice().status())
            elif path == "/api/joints":
                if motion().state == "policy":
                    rep = motion().report()
                else:
                    rep = duck_bus.joints_report(bus(), CALIB)
                    if rep["imu"]:                       # 倾角按这台机器的 IMU 安装朝向换算成机身的
                        import duck_policy
                        import math
                        dec = duck_policy.Imu(motion().mount)
                        blk = bytes.fromhex(rep["imu"].pop("block"))
                        for _ in range(3):
                            _, g = dec.decode(blk)
                        rep["imu"].update(gravity=[round(v, 3) for v in g], tilt_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, -g[2])))), 1))
                rep["battery"] = BATTERY.update(r.get("volt") for r in rep["joints"])
                self._send(200, rep)
            elif path.startswith("/img/") and path[5:].replace("_", "").replace(".png", "").isalnum() and (IMG / path[5:]).is_file():
                self._send(200, (IMG / path[5:]).read_bytes(), "image/png")
            else:
                self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/bench":
                self._send(200, bench(req["model"], req.get("n", 300)))
            elif self.path == "/api/active":
                self._send(200, {"active": set_active(req["slot"], req["model"])})
            elif self.path == "/api/bus/torque_off":
                self._send(200, motion().relax())
            elif self.path == "/api/motion/relax":
                self._send(200, motion().relax())
            elif self.path == "/api/motion/power_on":
                self._send(200, motion().power_on(_ids(req.get("ids", "all")), duck_bus.MODEL_GAIN_P[req.get("model", "kissqy")]))
            elif self.path == "/api/motion/stand":
                self._send(200, motion().go_stand())
            elif self.path == "/api/motion/jog":
                self._send(200, motion().jog(int(req["id"]), float(req["delta_deg"])))
            elif self.path == "/api/policy/probe":
                self._send(200, motion().policy_probe())
            elif self.path == "/api/policy/start":
                self._send(200, motion().start_policy())
            elif self.path == "/api/policy/cmd":
                self._send(200, motion().set_cmd(req.get("vx", 0), req.get("vy", 0), req.get("wz", 0)))
            elif self.path == "/api/policy/skill":
                self._send(200, motion().skill(str(req.get("name", ""))))
            elif self.path == "/api/policy/trim":
                self._send(200, motion().set_trim(req.get("wz", 0)))
            elif self.path == "/api/policy/head":
                self._send(200, motion().set_head(req.get("neck_pitch", 0), req.get("head_pitch", 0), req.get("head_yaw", 0), req.get("head_roll", 0)))
            elif self.path == "/api/motion/mouth":
                self._send(200, motion().mouth(bool(req.get("open"))))
            elif self.path == "/api/voice/say":
                self._send(200, voice().say(req.get("text", "")))
            elif self.path == "/api/voice/quack":
                self._send(200, voice().quack(req.get("n", 2)))
            elif self.path == "/api/policy/stop":
                self._send(200, motion().stop_policy())
            elif self.path == "/api/servo/midpoint":
                self._send(200, midpoint(req))
            elif self.path == "/api/calib/imu_level":
                self._send(200, motion().imu_level())
            elif self.path == "/api/calib/zero":
                self._send(200, calib_zero(req))
            elif self.path == "/api/calib/dir":
                self._send(200, {"saved": CALIB.set_dir(int(req["id"]), int(req["dir"]))})
            else:
                self._send(404, {"error": "not found"})
        except (KeyError, ValueError) as e:
            self._send(400, {"error": f"{type(e).__name__}: {e}"})
        except duck_voice.VoiceError as e:
            self._send(409, {"error": str(e)})
        except duck_motion.MotionError as e:
            self._send(409, {"error": str(e)})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


_VOICE = None


def voice():
    global _VOICE
    if _VOICE is None:
        _VOICE = duck_voice.Voice(set_mouth=lambda deg: motion().mouth_talk(deg))
    return _VOICE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)

    def bye(*_):                         # 服务被停/重启时，上着力就先卸力并恢复增益
        if _MOTION is not None and _MOTION.state != "relaxed":
            _MOTION.relax("服务退出")
        raise SystemExit(0)
    import signal
    signal.signal(signal.SIGTERM, bye)
    print(f"SiamDuck web on http://{a.host}:{a.port}/  home={ROOT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
