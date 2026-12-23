#!/usr/bin/env python3
"""从 rkisp 主通路（/dev/video0，多平面 NV12）抓一帧，只用标准库 + numpy，不依赖 v4l2-ctl / OpenCV。

    python cam_grab.py [--dev /dev/video0] [--size 1920x1080] [--skip 20] [--out /tmp/cam.ppm]

输出 PPM（RGB）。板上没有 3A（rkaiq）服务时曝光/白平衡是传感器默认值，画面可能偏暗偏绿，只用来确认出图。
"""
import argparse
import ctypes
try:
    import fcntl          # 只有板上（Linux）有；Windows 上跑单测时只用到编码函数
except ImportError:
    fcntl = None
import mmap
import os
import select
import struct

import numpy as np

MPLANE, MMAP = 9, 1


def _ioc(d, nr, size):
    return (d << 30) | (size << 16) | (ord("V") << 8) | nr


S_FMT, REQBUFS, QUERYBUF = _ioc(3, 5, 208), _ioc(3, 8, 20), _ioc(3, 9, 88)
QBUF, DQBUF, STREAMON, STREAMOFF = _ioc(3, 15, 88), _ioc(3, 17, 88), _ioc(1, 18, 4), _ioc(1, 19, 4)


class Plane(ctypes.Structure):
    _fields_ = [("bytesused", ctypes.c_uint32), ("length", ctypes.c_uint32), ("m", ctypes.c_uint64),
                ("data_offset", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 11)]


class Buffer(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("type", ctypes.c_uint32), ("bytesused", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("field", ctypes.c_uint32), ("_pad", ctypes.c_uint32),
                ("timestamp", ctypes.c_uint64 * 2), ("timecode", ctypes.c_uint32 * 4),
                ("sequence", ctypes.c_uint32), ("memory", ctypes.c_uint32), ("planes", ctypes.POINTER(Plane)),
                ("length", ctypes.c_uint32), ("reserved2", ctypes.c_uint32), ("request_fd", ctypes.c_uint32),
                ("_pad2", ctypes.c_uint32)]


assert ctypes.sizeof(Plane) == 64 and ctypes.sizeof(Buffer) == 88


def _buf(i):
    planes = (Plane * 1)()
    b = Buffer(index=i, type=MPLANE, memory=MMAP, length=1)
    b.planes = ctypes.cast(planes, ctypes.POINTER(Plane))
    return b, planes


def grab(dev, w, h, skip):
    fd = os.open(dev, os.O_RDWR)
    try:
        fmt = bytearray(208)
        struct.pack_into("<I", fmt, 0, MPLANE)
        struct.pack_into("<IIII", fmt, 8, w, h, struct.unpack("<I", b"NV12")[0], 1)   # field = NONE
        fmt[8 + 20 + 8 * 20] = 1                                                      # num_planes
        fcntl.ioctl(fd, S_FMT, fmt)
        w, h = struct.unpack_from("<II", fmt, 8)
        stride = struct.unpack_from("<I", fmt, 8 + 20 + 4)[0] or w
        req = bytearray(struct.pack("<IIIII", 4, MPLANE, MMAP, 0, 0))
        fcntl.ioctl(fd, REQBUFS, req)
        maps = []
        for i in range(struct.unpack_from("<I", req, 0)[0]):
            b, pl = _buf(i)
            fcntl.ioctl(fd, QUERYBUF, b)
            maps.append(mmap.mmap(fd, pl[0].length, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=pl[0].m & 0xFFFFFFFF))
            fcntl.ioctl(fd, QBUF, b)
        fcntl.ioctl(fd, STREAMON, struct.pack("<i", MPLANE))
        data = None
        try:
            for _ in range(skip + 1):
                if not select.select([fd], [], [], 5.0)[0]:
                    raise TimeoutError("5 秒内没有出帧")
                b, pl = _buf(0)
                fcntl.ioctl(fd, DQBUF, b)
                data = bytes(maps[b.index][: stride * h * 3 // 2])
                fcntl.ioctl(fd, QBUF, b)
        finally:
            fcntl.ioctl(fd, STREAMOFF, struct.pack("<i", MPLANE))
        return w, h, stride, data
    finally:
        os.close(fd)


def nv12_to_rgb(w, h, stride, data):
    a = np.frombuffer(data, np.uint8)
    y = a[: stride * h].reshape(h, stride)[:, :w].astype(np.float32)
    uv = a[stride * h: stride * h * 3 // 2].reshape(h // 2, stride // 2, 2)[:, : w // 2].astype(np.float32) - 128.0
    u, v = (np.repeat(np.repeat(uv[..., k], 2, 0), 2, 1) for k in (0, 1))
    rgb = np.stack([y + 1.402 * v, y - 0.344 * u - 0.714 * v, y + 1.772 * u], -1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def enhance(rgb):
    """板上没有自动曝光/白平衡服务：按灰度世界法配平三个通道，再把 99.5% 分位拉到满幅。只用于给人看。"""
    f = rgb.astype(np.float32)
    mean = f.reshape(-1, 3).mean(0) + 1e-3
    f *= mean.mean() / mean
    hi = max(float(np.percentile(f, 99.5)), 1.0)
    return np.clip(f * (255.0 / hi), 0, 255).astype(np.uint8)


def png_bytes(rgb):
    """RGB 数组 -> PNG 字节（标准库 zlib，不依赖 PIL）。"""
    import zlib
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b"")


def snapshot(dev="/dev/video0", size=(1920, 1080), skip=8, half=True, auto=True):
    w, h, stride, data = grab(dev, size[0], size[1], skip)
    rgb = nv12_to_rgb(w, h, stride, data)
    if half:
        rgb = rgb[::2, ::2]
    return png_bytes(enhance(rgb) if auto else np.ascontiguousarray(rgb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="/dev/video0")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--skip", type=int, default=20)
    ap.add_argument("--out", default="/tmp/cam.ppm")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    w, h, stride, data = grab(a.dev, w, h, a.skip)
    rgb = nv12_to_rgb(w, h, stride, data)
    with open(a.out, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h) + rgb.tobytes())
    print(f"{w}x{h} stride {stride} 平均亮度 {rgb.mean():.1f} 各通道 {rgb.reshape(-1, 3).mean(0).round(1).tolist()} -> {a.out}")


if __name__ == "__main__":
    main()
