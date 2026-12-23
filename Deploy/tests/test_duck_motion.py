"""duck_motion 的单测：假总线上走完 设中位 -> 上力 -> 回站姿 -> 试动 -> 卸力，以及各种拒绝和保护。"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import duck_bus as db  # noqa: E402
import duck_motion as dm  # noqa: E402
from test_duck_bus import FakePort  # noqa: E402


def rig(tmp_path, monkeypatch, pos=None, dirs=None):
    monkeypatch.setattr(dm, "MIN_RAMP_S", 0.2)
    monkeypatch.setattr(dm, "MAX_SPEED_DPS", 400.0)
    port = FakePort()
    port.torque = {i: 0 for i in db.IDS}
    port.pos.update(pos or {})
    calib = db.Calib(tmp_path / "calib.json")
    for i in db.IDS:
        calib.set_zero(i, port.pos[i], 0.0)
        calib.set_dir(i, (dirs or {}).get(i, -1))
    return port, calib, dm.Motion(db.Bus(port), calib, tmp_path / "logs")


def wait(m, state, t=3.0):
    end = time.time() + t
    while m.state != state and time.time() < end:
        time.sleep(0.01)
    assert m.state == state, m.msg


def test_full_sequence_power_on_stand_jog_relax(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch, dirs={20: 1, 30: 1})
    assert not any(r["why"] for r in m.plan())
    m.power_on(db.IDS, 5)
    assert all(g == [5, 0] for g in port.gain.values()) and all(port.torque.values())
    assert all(port.goal[i] == 2048 == port.pos[i] for i in db.IDS)          # 上力不动：目标 = 当前位置
    m.go_stand()
    wait(m, "holding")
    data = calib.load()
    for i in db.IDS:
        assert db.angle_deg(port.pos[i], data[i]) == pytest.approx(db.STAND_DEG[i], abs=0.1), i
    assert port.pos[12] < 2048 and port.pos[22] > 2048 and port.pos[20] == 2048   # 方向 -1 的关节往反方向走
    with pytest.raises(dm.MotionError):
        m.jog(13, 15)                                                     # 一次最多 ±10°
    before = db.angle_deg(port.pos[13], data[13])
    m.jog(13, 5)
    wait(m, "holding")
    assert db.angle_deg(port.pos[13], data[13]) == pytest.approx(before + 5, abs=0.1)
    out = m.relax()
    assert out["no_reply"] == [] and not any(port.torque.values())
    assert all(g == [32, 40] for g in port.gain.values())                 # 增益恢复出厂值
    assert not any(a in (21, 22, db.REG_OFFSET) for _, a, _ in port.writes)  # 全程没写 EEPROM
    assert list((tmp_path / "logs").glob("motion_*.jsonl"))


def test_refuses_until_midpoint_and_midpoint_keeps_calibration(tmp_path, monkeypatch):
    # 11 号零位读数 4268（真机实测）：±22° 换成读数会超过 4095
    port, calib, m = rig(tmp_path, monkeypatch, pos={11: 4268, 22: -1499, 12: 3354})
    port.pos[12] = 3354 + 300                                             # 12 号现在在 -26°（方向 -1）
    need = {r["id"] for r in m.plan() if r["need_mid"]}
    assert need == {11, 22, 12}
    with pytest.raises(dm.MotionError, match="设中位"):
        m.power_on(db.IDS, 5)
    assert not any(port.torque.values()) and all(g == [32, 40] for g in port.gain.values())
    ang = db.angle_deg(port.pos[12], calib.load()[12])
    for i in sorted(need):
        r = m.midpoint(i)
        assert r["changed"] and port.pos[i] == 2048 and port.lock55[i] == 1   # 回锁
    assert db.angle_deg(port.pos[12], calib.load()[12]) == pytest.approx(ang, abs=0.05)   # 角度没变，不用重标
    assert calib.load()[12]["dir_ok"] and not any(r["why"] for r in m.plan())
    m.power_on(db.IDS, 5)
    m.relax()


def test_midpoint_needs_joint_near_zero_when_range_is_wide(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch, pos={32: 3037})
    port.pos[32] = 3037 - 400                                             # 头偏航现在 +35°，±170° 的行程放不下
    with pytest.raises(dm.MotionError, match="掰到"):
        m.midpoint(32)
    assert port.offset[32] == 0 and ("mid" not in [a for _, a, _ in port.writes])


def test_uncalibrated_or_offline_refused(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch)
    port.offline = {23}
    with pytest.raises(dm.MotionError, match="23"):
        m.power_on(db.IDS, 5)
    port.offline = set()
    (tmp_path / "calib.json").write_text("{}", encoding="utf-8")
    with pytest.raises(dm.MotionError, match="没标定完"):
        m.power_on(db.LEG_IDS, 5)
    assert not any(port.torque.values())


def test_watchdog_relaxes_on_overheat_and_dropout(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch)
    m.power_on(db.LEG_IDS, 8)
    port.temp[14] = 80
    wait(m, "relaxed")
    assert "14" in m.fault and "温度" in m.fault and not any(port.torque.values())
    assert all(g == [32, 40] for g in port.gain.values())
    port.temp[14] = 31
    m.power_on(db.LEG_IDS, 8)
    port.offline = {21}
    wait(m, "relaxed")
    assert "21" in m.fault and all(port.torque[i] == 0 for i in db.IDS if i != 21)


def test_power_on_rolls_back_when_goal_not_confirmed(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch)
    real = port.xfer

    def xfer(tx, want, wait=0.02):
        if tx[2] == 0xFE:                                                 # 同步写丢了
            return tx
        return real(tx, want, wait)
    port.xfer = xfer
    port.goal = {i: 100 for i in db.IDS}                                  # 舵机里留着旧目标
    with pytest.raises(dm.MotionError, match="目标没写成当前位置"):
        m.power_on(db.IDS, 5)
    assert not any(port.torque.values()) and all(g == [32, 40] for g in port.gain.values())


def test_brief_voltage_dip_does_not_relax_but_sustained_low_does(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch)
    volt = {"v": 75}
    real = port.xfer

    def xfer(tx, want, wait=0.02):                                        # 改掉状态块里的电压字节
        rx = bytearray(real(tx, want, wait))
        if tx[4] == 0x02 and tx[5] == db.REG_STATE and len(rx) >= len(tx) + 16:
            k = len(tx) + 5 + 6
            rx[k] = volt["v"]
            rx[-1] = (~sum(rx[len(tx) + 2:-1])) & 0xFF
        return bytes(rx)
    port.xfer = xfer
    m.power_on(db.LEG_IDS, 5)
    volt["v"] = 63                                                        # 6.3 V：12-22 真机迈步瞬间的读数，不该卸力
    time.sleep(1.0)
    assert m.state == "holding"
    volt["v"] = 52                                                        # 5.2 V 持续
    wait(m, "relaxed")
    assert "电压" in m.fault


def test_bus_diag_is_logged_when_servos_drop_out_together(tmp_path, monkeypatch):
    monkeypatch.setattr(dm, "DIAG_DELAYS_S", (0.05, 0.2))
    port, calib, m = rig(tmp_path, monkeypatch)
    m.power_on(db.LEG_IDS, 5)
    port.offline = set(db.LEG_IDS)
    wait(m, "relaxed")
    time.sleep(0.15)
    port.offline = set()                                                  # 第二次探测时已经回来了
    time.sleep(0.6)
    import json
    rows = [json.loads(x) for f in (tmp_path / "logs").glob("motion_*.jsonl") for x in f.read_text(encoding="utf-8").splitlines()]
    diag = [r for r in rows if r["event"] == "bus_diag"]
    assert len(diag) == 2 and set(diag[0]["still_lost"]) >= set(db.LEG_IDS) and diag[0]["alive"]
    assert diag[1]["still_lost"] == [] and set(diag[1]["back"]) >= set(db.LEG_IDS)
    assert not any(port.torque.values())
