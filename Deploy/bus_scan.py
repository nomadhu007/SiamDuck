#!/usr/bin/env python3
"""扫舵机总线（/dev/ttyS2，1 Mbps，飞特 SCS 协议）：列出全部在线 ID，只读各舵机状态和 IMU 板。不写任何寄存器。

    sudo python3 bus_scan.py [--dev /dev/ttyS2] [--json]

12-22 实测：kissqy 的 IMU 板（ID 200）和 HD-1910 舵机都答飞特格式的 ping（FF FF ID LEN ERR ... CS），不答 Dynamixel 2.0。
舵机寄存器按飞特 STS 表读：3 型号(2)、56 位置(2)、60 负载(2)、62 电压(0.1 V)、63 温度、65 状态位。
"""
import argparse
import json
import os
import select
import termios
import time

EXPECT = {10: "右髋偏航", 11: "右髋滚转", 12: "右髋俯仰", 13: "右膝", 14: "右踝", 20: "左髋偏航", 21: "左髋滚转", 22: "左髋俯仰",
          23: "左膝", 24: "左踝", 30: "颈俯仰", 31: "头俯仰", 32: "头偏航", 33: "头滚转", 34: "嘴", 200: "IMU 板"}


def open_port(dev):
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[0] = a[1] = a[3] = 0
    a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    a[4] = a[5] = termios.B1000000
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def frame(i, inst, params=b""):
    body = bytes([i, len(params) + 2, inst]) + params
    return b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])


def xfer(fd, tx, want, wait=0.02):
    termios.tcflush(fd, termios.TCIFLUSH)
    os.write(fd, tx)
    rx, t = b"", time.time()
    while time.time() - t < wait and len(rx) < want + len(tx):
        if select.select([fd], [], [], 0.003)[0]:
            rx += os.read(fd, 256)
    if rx.startswith(tx):
        rx = rx[len(tx):]
    return rx


def ping(fd, i):
    rx = xfer(fd, frame(i, 0x01), 6)
    return len(rx) >= 6 and rx[:3] == bytes([0xFF, 0xFF, i])


def read(fd, i, addr, n):
    for _ in range(3):
        rx = xfer(fd, frame(i, 0x02, bytes([addr, n])), 6 + n, 0.03)
        if len(rx) >= 6 + n and rx[:3] == bytes([0xFF, 0xFF, i]) and rx[3] == n + 2 and (~sum(rx[2:5 + n])) & 0xFF == rx[5 + n]:
            return rx[4], rx[5:5 + n]
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="/dev/ttyS2")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    fd = open_port(a.dev)
    out = {"online": [], "servos": {}, "imu": {}}
    try:
        out["online"] = [i for i in range(254) if ping(fd, i) or ping(fd, i)]
        for i in out["online"]:
            if i == 200:
                for addr, n in ((0, 16), (40, 24), (56, 16), (124, 12)):
                    err, d = read(fd, i, addr, n)
                    out["imu"][f"reg{addr}+{n}"] = d.hex() if d is not None else None
                continue
            s = {}
            _, m = read(fd, i, 3, 2)
            err, d = read(fd, i, 56, 10)
            if d is not None:
                pos, load = d[0] | d[1] << 8, d[4] | d[5] << 8
                s = {"pos": pos, "load": (load & 0x3FF) * (-1 if load & 0x400 else 1), "volt": d[6] / 10, "temp": d[7], "status": d[9], "err": err}
            s["model"] = m.hex() if m is not None else None
            out["servos"][i] = s
    finally:
        os.close(fd)
    out["missing"] = [i for i in EXPECT if i not in out["online"]]
    out["unexpected"] = [i for i in out["online"] if i not in EXPECT]
    if a.json:
        print(json.dumps(out, ensure_ascii=False))
        return
    print("在线 ID：", out["online"])
    for i, s in out["servos"].items():
        print(f"  {i:>3} {EXPECT.get(i, '（不在清单）'):<6} 型号 {s.get('model')} 位置 {s.get('pos')} 负载 {s.get('load')} 电压 {s.get('volt')} V 温度 {s.get('temp')}℃ 状态位 {s.get('status')} 错误位 {s.get('err')}")
    print("IMU 板 200：", out["imu"] or "不在线")
    print("缺：", [f"{i} {EXPECT[i]}" for i in out["missing"]] or "无", "｜清单外：", out["unexpected"] or "无")


if __name__ == "__main__":
    main()
