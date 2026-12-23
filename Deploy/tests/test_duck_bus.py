"""duck_bus 的输入输出单测：假总线按飞特协议应答，不碰真串口。"""
import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import duck_bus as db  # noqa: E402


class FakePort:
    """15 个舵机 + IMU；带半双工回声；记录全部写指令。"""

    def __init__(self, echo=True, offline=()):
        self.pos = {i: 2048 for i in db.IDS}
        self.torque = {i: 1 for i in db.IDS}
        self.writes, self.echo, self.offline = [], echo, set(offline)
        self.gain = {i: [32, 40] for i in db.IDS}
        self.gain_stuck = set()
        self.goal = {i: 0 for i in db.IDS}
        self.offset = {i: 0 for i in db.IDS}
        self.lock55 = {i: 1 for i in db.IDS}
        self.follow = True               # 上力的舵机位置跟着目标走
        self.temp = {i: 31 for i in db.IDS}
        self.speed = {}
        self.imu = struct.pack("<3h", -32, 3, 21) + struct.pack("<3e", 0.0, 0.0, 0.0)

    def xfer(self, tx, want, wait=0.02):
        if not tx:                                   # 只听不发：线上是静的
            return b""
        i, n, inst = tx[2], tx[3], tx[4]
        assert tx[:2] == b"\xff\xff" and (~sum(tx[2:-1])) & 0xFF == tx[-1], "发出的帧校验不对"
        pre = tx if self.echo else b""
        if i == 0xFE and inst == 0x82:                                   # 同步读：各设备依次各回一帧
            addr, ln, out = tx[5], tx[6], pre
            for sid in tx[7:-1]:
                if sid in self.offline:
                    continue
                if sid == db.IMU_ID:
                    data = (self.imu + bytes([7, 0, 0]))[:ln]
                else:
                    data = (struct.pack("<HH", db.signed_word(self.pos[sid]), db.signed_word(self.speed.get(sid, 0)))
                            + bytes([0, 0, 75, self.temp[sid], 0, 0, 0, 0, 0, 0, 0]))[:ln]
                body = bytes([sid, len(data) + 2, 0]) + data
                out += b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])
            return out
        if i == 0xFE and inst == 0x83:                                   # 同步写：没有应答
            addr, ln, body = tx[5], tx[6], tx[7:-1]
            for k in range(0, len(body), ln + 1):
                sid, d = body[k], body[k + 1:k + 1 + ln]
                self.writes.append((sid, addr, d))
                if addr == db.REG_GOAL and sid not in self.offline:
                    self.goal[sid] = d[0] | d[1] << 8
                    if self.follow and self.torque[sid]:
                        self.pos[sid] = self.goal[sid]
            return pre
        if i in self.offline or (i not in self.pos and i != db.IMU_ID):
            return pre
        data = b""
        if inst == 0x02:
            addr, ln = tx[5], tx[6]
            if i == db.IMU_ID:
                if addr != db.REG_IMU:
                    return pre
                data = self.imu[:ln]
            elif addr == db.REG_STATE:
                data = (struct.pack("<H", db.signed_word(self.pos[i])) + bytes([0, 0, 0, 0, 75, self.temp[i], 0, 0]))[:ln]
            elif addr == db.REG_GOAL:
                data = struct.pack("<H", self.goal[i])[:ln]
            elif addr == db.REG_OFFSET:
                data = struct.pack("<H", self.offset[i])[:ln]
            elif addr == db.REG_LOCK:
                data = bytes([self.lock55[i]])
            elif addr == db.REG_MODEL:
                data = bytes([3, 46, 0, 10, 31, i, 0, 253])[:ln]
            elif addr == db.REG_TORQUE:
                data = bytes([self.torque[i]])
            elif addr == db.REG_GAIN:
                data = bytes(self.gain[i][:ln])
        elif inst == 0x03:
            self.writes.append((i, tx[5], tx[6:-1]))
            if tx[5] == db.REG_TORQUE:
                self.torque[i] = tx[6]
            if tx[5] == db.REG_GAIN and i not in self.gain_stuck:
                self.gain[i] = list(tx[6:8])
            if tx[5] == db.REG_LOCK:
                self.lock55[i] = tx[6]
        elif inst == 0x0B:                                               # 设中位：只有解锁时才生效
            self.writes.append((i, "mid", b""))
            if self.lock55[i] == 0:
                self.offset[i] = (self.offset[i] + self.pos[i] - 2048) & 0xFFFF
                self.pos[i] = 2048
        body = bytes([i, len(data) + 2, 0]) + data
        return pre + b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])


def test_frame_checksum_matches_feetech_manual():
    assert db.frame(1, 0x01).hex() == "ffff010201fb"                    # 手册里的 ping ID 1
    assert db.parse_reply(bytes.fromhex("ffffc8020035"), 200, 0) == (0, b"")   # 12-22 真机 IMU 的 ping 应答
    assert db.parse_reply(bytes.fromhex("ffffc8020034"), 200, 0) is None       # 校验错


def test_real_imu_block_decodes():
    port = FakePort()
    port.imu = bytes.fromhex("e0ff0300150099a3e428983b")                # 12-22 真机读到的 12 字节
    m = db.Bus(port).imu()
    assert m["gyro_dps"] == pytest.approx([-0.56, 0.0525, 0.3675], abs=1e-3)
    assert m["quat_xyzw"][2] == pytest.approx(0.9492, abs=1e-3) and m["tilt_deg"] == pytest.approx(4.7, abs=0.1)


def test_signed_position_and_wrap():
    assert db.signed_pos(33872) == -1104 and db.signed_pos(4907) == 4907
    assert db.wrap_deg(190) == -170 and db.wrap_deg(-180) == -180


@pytest.mark.parametrize("echo", [True, False])
def test_report_zero_dir_roundtrip(tmp_path, echo):
    port = FakePort(echo=echo, offline=[34])
    bus, cal = db.Bus(port), db.Calib(tmp_path / "calib.json")
    r = db.joints_report(bus, cal)
    assert r["total"] == 15 and r["calibrated"] == 0 and r["joints"][0]["angle_deg"] is None
    assert [j["id"] for j in r["joints"] if not j["online"]] == [34]
    assert r["joints"][0]["volt"] == 7.5 and r["joints"][0]["temp"] == 31 and r["joints"][0]["torque"] == 1
    cal.set_zero(10, 2048)
    port.pos[10] = 2048 + 1024                                           # 转了 90°
    assert db.joints_report(bus, cal)["joints"][0]["angle_deg"] == 90.0
    cal.set_dir(10, -1)
    assert db.joints_report(bus, cal)["joints"][0]["angle_deg"] == -90.0
    cal.set_zero(10, port.pos[10], angle_deg=30)                         # 已知角度 30°、方向 -1
    assert db.joints_report(bus, cal)["joints"][0]["angle_deg"] == pytest.approx(30.0, abs=0.1)
    assert json.loads((tmp_path / "calib.json").read_text(encoding="utf-8"))["10"]["dir"] == -1
    # 在站姿记下、之后才把方向改对：角度仍然等于站姿值（零位随方向重算），再转 10° 读数应 ±10°
    cal.set_zero(22, port.pos[22], angle_deg=db.STAND_DEG[22])
    assert db.joints_report(bus, cal)["joints"][7]["angle_deg"] == pytest.approx(db.STAND_DEG[22], abs=0.1)
    cal.set_dir(22, -1)
    r = db.joints_report(bus, cal)["joints"][7]
    assert r["id"] == 22 and r["angle_deg"] == pytest.approx(db.STAND_DEG[22], abs=0.1) and r["stand_deg"] == pytest.approx(-26.236, abs=0.01)
    port.pos[22] -= round(10 * 4096 / 360)
    assert db.joints_report(bus, cal)["joints"][7]["angle_deg"] == pytest.approx(db.STAND_DEG[22] + 10, abs=0.1)

    with pytest.raises(ValueError):
        cal.set_zero(99, 0)
    with pytest.raises(ValueError):
        cal.set_dir(10, 0)


def test_stand_pose_matches_exported_model_metadata():
    """标定用的站姿角度必须等于导出的行走模型里的 default_joint_pos（训练的默认姿态）。"""
    onnx = pytest.importorskip("onnx")
    f = Path(__file__).resolve().parents[1] / "models" / "walk_p1aw6pw2ax25lr_it82500.onnx"
    if not f.is_file():
        pytest.skip("没有导出文件")
    md = {p.key: p.value for p in onnx.load(str(f)).metadata_props}
    names, vals = md["joint_names"].split(","), [float(v) for v in md["default_joint_pos"].split(",")]
    assert set(names) == set(db.STAND_RAD)
    for n, v in zip(names, vals):
        assert db.STAND_RAD[n] == pytest.approx(v, abs=6e-4), n


def test_torque_off_is_the_only_write():
    port = FakePort(offline=[13])
    assert db.Bus(port).torque_off() == [13]
    assert all(addr == db.REG_TORQUE and data == b"\x00" for _, addr, data in port.writes) and len(port.writes) == 14
    assert all(v == 0 for i, v in port.torque.items() if i != 13)


def test_camera_png_encoder_roundtrip():
    import io

    import numpy as np
    from PIL import Image

    import cam_grab
    rgb = (np.arange(40 * 30 * 3) % 251).astype(np.uint8).reshape(30, 40, 3)
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(cam_grab.png_bytes(rgb)))), rgb)
    dark = np.full((30, 40, 3), (10, 30, 12), np.uint8)
    e = cam_grab.enhance(dark)
    assert e.mean() > 200 and abs(int(e[0, 0, 0]) - int(e[0, 0, 1])) <= 2          # 拉亮且去掉偏绿


def test_direction_must_be_confirmed_and_flip_moves_zero(tmp_path):
    """在站姿（非 0°）标定：角度显示等于站姿角，和方向无关 -> 必须有“方向已核对”标记；反向后零位挪 2×角度。"""
    cal = db.Calib(tmp_path / "c.json")
    e = cal.set_zero(12, 2708, 26.236)
    assert not e.get("dir_ok") and abs(db.angle_deg(2708, e) - 26.236) < 0.1
    z1 = e["zero"]
    e = cal.set_dir(12, -1)
    assert e["dir_ok"] and abs(db.angle_deg(2708, e) - 26.236) < 0.1
    assert abs(abs(e["zero"] - z1) - 2 * 26.236 * 4096 / 360) <= 1
    assert cal.set_zero(12, 2700, 26.236)["dir_ok"]            # 重新记姿态不丢“已核对”
    assert cal.set_dir(13, 1)["dir_ok"]                         # 确认原方向也算核对


def test_gains_set_only_when_relaxed_and_restore():
    port = FakePort()
    bus = db.Bus(port)
    with pytest.raises(IOError):                       # 还在上力：拒绝，且一个都没改
        bus.set_gains(5)
    assert all(g == [32, 40] for g in port.gain.values())
    assert bus.torque_off() == []
    saved = bus.set_gains(db.MODEL_GAIN_P["kissqy"])
    assert all(g == [5, 0] for g in port.gain.values()) and saved[10] == (32, 40)
    assert all(addr in (db.REG_TORQUE, db.REG_GAIN) for _, addr, _ in port.writes)   # 不碰 EEPROM
    assert bus.restore_gains(saved) == [] and all(g == [32, 40] for g in port.gain.values())


def test_gains_rollback_when_one_servo_refuses():
    port = FakePort()
    port.torque = {i: 0 for i in db.IDS}
    port.gain_stuck = {22}                              # 22 号写不进去
    with pytest.raises(IOError, match="22"):
        db.Bus(port).set_gains(5)
    assert all(g == [32, 40] for g in port.gain.values())   # 前面改过的全部恢复
    with pytest.raises(ValueError):
        db.Bus(port).set_gains(40)


def test_battery_estimate_uses_recent_peak_and_flags_low():
    now = [0.0]
    b = db.Battery(clock=lambda: now[0])
    assert b.update([]) is None
    r = b.update([8.4] * 15)
    assert (r["pct"], r["level"]) == (100, "ok")
    now[0] = 1.0
    r = b.update([6.3] + [7.1] * 14)                # 迈步瞬间掉压：显示仍取近 10 秒最高
    assert r["volt"] == 8.4 and r["now"] == 7.1
    now[0] = 20.0
    r = b.update([7.1] * 14 + [None])               # 12-22 真机静止电压
    assert r["volt"] == 7.1 and r["level"] == "empty" and 5 <= r["pct"] < 10 and "换电池" in r["text"]
    now[0] = 40.0
    assert b.update([7.4] * 15)["level"] == "low"
    now[0] = 60.0
    assert b.update([6.0] * 15)["pct"] == 0
