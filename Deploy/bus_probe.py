#!/usr/bin/env python3
"""在舵机总线（/dev/ttyS2，TTL 半双工）上找 IMU 板（Dynamixel 协议 2.0，ID 200）。只用标准库。

    sudo python3 bus_probe.py [--dev /dev/ttyS2]

对每个波特率发：ping 200、广播 ping、读 200 的寄存器 124 共 12 字节，打印收到的原始字节（半双工会先收到自己发的回声）。
"""
import argparse
import os
import select
import termios
import time

BAUDS = {1000000: termios.B1000000, 2000000: termios.B2000000, 500000: termios.B500000, 115200: termios.B115200, 57600: termios.B57600}


def crc16(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x8005) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def pkt(dev_id: int, inst: int, params: bytes = b"") -> bytes:
    n = len(params) + 3
    body = bytes([0xFF, 0xFF, 0xFD, 0x00, dev_id, n & 0xFF, n >> 8, inst]) + params
    c = crc16(body)
    return body + bytes([c & 0xFF, c >> 8])


def open_port(dev: str, baud: int) -> int:
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[0] = a[1] = a[3] = 0
    a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    a[4] = a[5] = BAUDS[baud]
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def xfer(fd: int, tx: bytes, wait: float = 0.08) -> bytes:
    termios.tcflush(fd, termios.TCIFLUSH)
    os.write(fd, tx)
    rx, t = b"", time.time()
    while time.time() - t < wait:
        if select.select([fd], [], [], 0.01)[0]:
            rx += os.read(fd, 256)
    return rx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="/dev/ttyS2")
    a = ap.parse_args()
    assert pkt(1, 1).hex() == "fffffd00010300011" "94e", pkt(1, 1).hex()        # 官方手册里的 ping ID 1 例子
    for baud in BAUDS:
        fd = open_port(a.dev, baud)
        try:
            for name, tx in (("ping 200", pkt(200, 1)), ("ping 广播", pkt(0xFE, 1)), ("读 200@124×12", pkt(200, 2, bytes([124, 0, 12, 0])))):
                rx = xfer(fd, tx)
                echo = rx.startswith(tx)
                rest = rx[len(tx):] if echo else rx
                print(f"{baud:>8} {name:<14} 发 {len(tx)} 收 {len(rx)} 回声 {'有' if echo else '无'} 应答 {rest.hex() or '(无)'}")
        finally:
            os.close(fd)


if __name__ == "__main__":
    main()
