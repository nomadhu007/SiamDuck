"""行走模型接入的单测：观测布局、IMU 安装换算、同步读、控制循环的启动条件和保护。"""
import math
import struct
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import duck_bus as db  # noqa: E402
import duck_motion as dm  # noqa: E402
import duck_policy as dp  # noqa: E402
from test_duck_bus import FakePort  # noqa: E402
from test_duck_motion import rig, wait  # noqa: E402

KISSQY = Path(__file__).resolve().parents[3] / "Microduck-kissqy" / "microduck-hd1910" / "firmware" / "policies" / "walk"


def imu_block(q_wxyz, gyro=(0, 0, 0)):
    """机身姿态四元数（机身->世界）-> IMU 板发出来的 12 字节（板子按官方安装：机身 = 绕 Y +90° 后的板子）。"""
    qs = dp._mul(q_wxyz, dp.MOUNT_DEFAULT)                 # 固件里 q_body = q_sensor ⊗ mount⁻¹
    if qs[0] < 0:
        qs = tuple(-c for c in qs)
    return struct.pack("<3h", *gyro) + struct.pack("<3e", *qs[1:])


def test_order_and_home_match_kissqy_contract():
    import json
    if not (KISSQY / "deployment-contract.json").is_file():
        pytest.skip("需要旁边放着 Microduck-kissqy 仓库才能对照它的接口文件")
    c = json.loads((KISSQY / "deployment-contract.json").read_text(encoding="utf-8"))
    names = {i: n for i, n, _ in db.JOINTS}
    assert [names[i] for i in dp.ORDER] == c["runtime_joint_order"]
    assert dp.HOME_RAD == pytest.approx(c["runtime_home_rad"], abs=2e-4)
    assert c["input_dim"] == dp.OBS_LEN and c["output_dim"] == dp.ACT_LEN and c["trained_action_scale"] == 1.0 and c["control_hz"] == 50


def test_obs_layout_every_block_in_its_slot():
    obs = dp.build_obs((1, 2, 3), (4, 5, 6), [h + 0.1 * k for k, h in enumerate(dp.HOME_RAD)], [10 + k for k in range(14)],
                       [20 + k for k in range(14)], (0.1, 0.2, 0.3), (0.4, 0.5, 0.6, 0.7), (0.8, 0.9, 1.0))
    assert len(obs) == 61 and obs[0:6] == [1, 2, 3, 4, 5, 6]
    assert obs[6:20] == pytest.approx([0.1 * k for k in range(14)])           # 关节角是相对站姿的
    assert obs[20:34] == [10 + k for k in range(14)] and obs[34:48] == [20 + k for k in range(14)]
    assert obs[48:55] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    assert obs[55:61] == [0.0, 0.0, 0.8, 0.9, 1.0, 0.0]                       # 身体 x、y、yaw 恒 0；顺序 z、roll、pitch


def test_imu_mount_upright_and_pitch_forward():
    imu = dp.Imu()
    for _ in range(3):
        gyro, g = imu.decode(imu_block((1, 0, 0, 0)))
    assert g == pytest.approx((0, 0, -1), abs=2e-3)                           # 站直
    a = math.radians(30)
    imu = dp.Imu()
    for _ in range(3):
        gyro, g = imu.decode(imu_block((math.cos(a / 2), 0, math.sin(a / 2), 0)))   # 绕 y（左）轴 +30° = 低头前倾
    assert g == pytest.approx((math.sin(a), 0, -math.cos(a)), abs=3e-3)       # 前倾时重力在机身 x（前）方向有正分量
    imu = dp.Imu()
    for _ in range(3):
        gyro, g = imu.decode(imu_block((1, 0, 0, 0), gyro=(0, 0, 1000)))      # 板子 z 轴的角速度 -> 机身 x 轴
    assert gyro == pytest.approx((1000 * dp.GYRO_RAD, 0, 0), abs=1e-6)
    assert imu.samples == 3 and imu.ready and not dp.Imu().ready


def test_real_kissqy_model_runs_and_is_calm_at_stand():
    pytest.importorskip("onnxruntime")
    if not (KISSQY / "policy.onnx").is_file():
        pytest.skip("本机没有 kissqy 仓库")
    net = dp.Onnx(KISSQY / "policy.onnx")
    act = net(dp.build_obs((0, 0, 0), (0, 0, -1), dp.HOME_RAD, [0] * 14, [0] * 14))
    assert len(act) == 14 and max(abs(a) for a in act) < 0.6                  # 站姿、零速：动作应该很小
    tg = dp.targets_deg(act)
    assert all(db.LIMIT_DEG[i][0] <= tg[i] <= db.LIMIT_DEG[i][1] for i in dp.ORDER)


def stand_rig(tmp_path, monkeypatch, action):
    port, calib, m = rig(tmp_path, monkeypatch, dirs={20: 1, 30: 1})
    port.imu = imu_block((1, 0, 0, 0))
    m.net = lambda obs: (m.seen.append(obs) or list(action))
    m.seen = []
    m.imu.samples = 30
    m.power_on(db.IDS, 5)
    m.go_stand()
    wait(m, "holding")
    return port, calib, m


def test_policy_loop_reads_writes_and_stops(tmp_path, monkeypatch):
    act = [0.0] * 14
    act[3] = 0.2                                                               # 左膝 +0.2 rad
    port, calib, m = stand_rig(tmp_path, monkeypatch, act)
    port.speed = {23: 4}                                                       # 左膝速度寄存器 4 计数，方向 -1
    with pytest.raises(dm.MotionError):
        m.set_cmd(0.1, 0, 0)                                                   # 没启动时不收指令
    m.start_policy()
    assert m.set_cmd(9, 0, -9)["cmd"] == (0.4, 0.0, -1.0)                      # 指令夹在训练量程内
    time.sleep(0.4)
    assert m.state == "policy" and m.status()["policy"]["ticks"] > 5
    obs = m.seen[-1]
    assert obs[3:6] == pytest.approx([0, 0, -1], abs=3e-3) and obs[48:51] == [0.4, 0.0, -1.0]
    assert obs[6 + 3] == pytest.approx(0.2, abs=0.01)                          # 假舵机已经跟到目标：左膝离站姿 +0.2
    assert obs[20 + 3] == pytest.approx(-4 * dp.SPEED_RAD)                     # 速度带方向
    assert obs[34:48] == act                                                   # 上一步动作回灌
    data = calib.load()
    assert db.angle_deg(port.pos[23], data[23]) == pytest.approx(db.STAND_DEG[23] + math.degrees(0.2 * dp.volt_scale(7.5)), abs=0.1)   # 假舵机 7.5 V：电压补偿 7.4/7.5
    assert db.angle_deg(port.pos[34], data[34]) == pytest.approx(0, abs=0.1)   # 嘴不归策略管
    time.sleep(dm.CMD_TIMEOUT_S + 0.1)
    assert m.seen[-1][48:51] == [0.0, 0.0, 0.0]                                # 页面不再发指令 -> 归零
    m.stop_policy()
    wait(m, "holding")
    assert db.angle_deg(port.pos[23], data[23]) == pytest.approx(db.STAND_DEG[23], abs=0.1)
    time.sleep(0.1)
    assert list((tmp_path / "logs").glob("policy_*.jsonl"))
    m.relax()


def test_policy_refuses_wrong_gain_tilted_or_not_at_stand(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch)
    port.imu = imu_block((1, 0, 0, 0))
    m.net, m.imu.samples = (lambda obs: [0.0] * 14), 30
    m.power_on(db.IDS, 5)
    with pytest.raises(dm.MotionError, match="回站姿"):
        m.start_policy()
    m.go_stand()
    wait(m, "holding")
    port.imu = imu_block((math.cos(0.4), 0, math.sin(0.4), 0))                 # 前倾 46°
    with pytest.raises(dm.MotionError, match="没有站直"):
        m.start_policy()
    m.relax()
    port.imu = imu_block((1, 0, 0, 0))
    m.power_on(db.IDS, 8)
    m.go_stand()
    wait(m, "holding")
    with pytest.raises(dm.MotionError, match="增益"):
        m.start_policy()
    m.relax()


def test_policy_keeps_running_through_a_fall_and_relaxes_only_if_it_stays_down(tmp_path, monkeypatch):
    port, calib, m = stand_rig(tmp_path, monkeypatch, [0.0] * 14)
    monkeypatch.setattr(dm, "DOWN_MAX_S", 0.6)
    m.start_policy()
    time.sleep(0.1)
    m.set_cmd(0.3, 0, 0)
    port.imu = imu_block((math.cos(0.7), 0, math.sin(0.7), 0))                 # 前倾 80°
    time.sleep(0.3)
    assert m.state == "policy" and "起身" in m.msg and all(port.torque.values())   # 倒了不卸力，模型继续跑
    m.set_cmd(0.3, 0, 0)
    time.sleep(0.06)
    assert m.seen[-1][48:51] == [0.0, 0.0, 0.0]                                # 倒地期间速度指令强制为 0
    port.imu = imu_block((1, 0, 0, 0))                                         # 站起来了
    time.sleep(0.3)
    assert m.state == "policy" and "已自己起身 1 次" in m.msg
    port.imu = imu_block((math.cos(0.7), 0, math.sin(0.7), 0))                 # 再倒，这次一直起不来
    wait(m, "relaxed")
    assert "没能自己站起来" in m.fault and not any(port.torque.values()) and all(g == [32, 40] for g in port.gain.values())


def test_policy_target_is_lowpassed_but_fed_back_action_is_raw(tmp_path, monkeypatch):
    port, calib, m = stand_rig(tmp_path, monkeypatch, [0.0] * 14)
    n = [0]

    def net(obs):                                                              # 第 1 拍输出 0，之后阶跃：左膝 0.5、头俯仰 0.4
        m.seen.append(list(obs))
        n[0] += 1
        a = [0.0] * 14
        if n[0] > 1:
            a[3], a[6] = 0.5, 0.4
        return a
    m.net = net
    seen = []
    real = m.bus.write_goals
    m.bus.write_goals = lambda g: (seen.append(dict(g)), real(g))[1]
    m.start_policy()
    time.sleep(0.3)
    m.relax()
    d = calib.load()
    knee = [math.radians(db.angle_deg(g[23], d[23]) - db.STAND_DEG[23]) for g in seen[1:4]]
    head = [math.radians(db.angle_deg(g[31], d[31]) - db.STAND_DEG[31]) for g in seen[1:4]]
    K = dp.volt_scale(7.5)                                                          # 假舵机 7.5 V：电压补偿
    assert knee == pytest.approx([K * 0.5 * 0.7, K * 0.5 * 0.91, K * 0.5 * 0.973], abs=0.004)   # 腿 0.7
    assert head == pytest.approx([K * 0.4 * 0.5, K * 0.4 * 0.75, K * 0.4 * 0.875], abs=0.004)   # 头颈 0.5
    assert m.seen[-1][34 + 3] == 0.5                                           # 喂回模型的是没滤过的动作


def test_imu_gyro_is_passed_through_without_delay():
    import struct
    imu = dp.Imu((1.0, 0.0, 0.0, 0.0))
    blk = lambda gx: struct.pack("<3h", int(gx / dp.GYRO_RAD), 0, 0) + b"\0" * 6
    for v in (1.0, 3.0, -2.0, 9.0):                                # 每一帧都是当拍的值，不是中值滤出来的旧值
        assert abs(imu.decode(blk(v))[0][0] - v) < 0.01


def test_skills_pick_the_right_net_and_command_and_hand_back_to_walk(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch)
    port.imu = imu_block((1, 0, 0, 0))
    seen = []                                                                  # (模型名, 指令 3, 头部 4)
    mk = lambda name: (lambda obs: (seen.append((name, obs[48:51], obs[51:55])) or [0.0] * 14))
    m.net, m.imu.samples = mk("walk"), 30
    m.nets = {n: mk(n) for n in ("sitstand", "ground_pick", "kick_left", "roulade")}
    with pytest.raises(dm.MotionError, match="启动行走"):
        m.skill("sit")
    with pytest.raises(dm.MotionError, match="没上力"):
        m.mouth(True)
    m.power_on(db.IDS, 5)
    m.go_stand()
    wait(m, "holding")
    m.mouth(True)                                                              # 嘴上着力就能动
    time.sleep(0.1)
    data = calib.load()
    assert db.angle_deg(port.pos[34], data[34]) == pytest.approx(dm.MOUTH_OPEN_DEG, abs=0.2)
    m.mouth(False)
    m.start_policy()
    time.sleep(0.1)
    m.set_head(0, 0, 9, 0)                                                     # 超量程夹到 1.4
    m.skill("sit")
    time.sleep(0.2)
    assert seen[-1] == ("sitstand", [1.0, 0.0, 0.0], [0.0, 0.0, 1.4, 0.0])     # 坐：vx 位 = 1，头部指令照常
    assert m.status()["policy"]["sit"] == "sitting" and m.state == "policy"   # 坐着一直保持上力
    with pytest.raises(dm.MotionError, match="站起来"):
        m.skill("kick_left")
    with pytest.raises(dm.MotionError, match="站起来"):
        m.stop_policy()
    m.skill("stand")
    time.sleep(0.2)
    assert seen[-1][:2] == ("sitstand", [0.0, 0.0, 0.0])                       # 起：同一个模型，标志 0
    time.sleep(dm.RISE_S + 0.2)
    assert seen[-1][0] == "walk" and m.status()["policy"]["sit"] == "up"
    m.skill("kick_left")
    with pytest.raises(dm.MotionError, match="没做完"):
        m.skill("roulade")
    time.sleep(0.15)
    assert seen[-1] == ("kick_left", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])    # 一次性技能：指令和头部全零
    time.sleep(dm.SKILL_S["kick_left"] + 0.2)
    assert seen[-1][0] == "walk"
    m.skill("ground_pick")
    time.sleep(0.5)
    name, cmd, head = seen[-1]
    assert name == "ground_pick" and cmd[0] ** 2 + cmd[1] ** 2 == pytest.approx(1.0, abs=1e-6) and cmd[1] > 0.3   # 相位编码在转
    time.sleep(dm.PICK_PERIOD_S * dm.PICK_END)
    assert seen[-1][0] == "walk"
    m.stop_policy()
    wait(m, "holding")
    m.relax()


def test_tilt_during_a_skill_is_not_counted_as_a_fall(tmp_path, monkeypatch):
    port, calib, m = rig(tmp_path, monkeypatch)
    port.imu = imu_block((1, 0, 0, 0))
    m.net, m.imu.samples = (lambda obs: [0.0] * 14), 30
    m.nets = {"roulade": (lambda obs: [0.0] * 14)}
    m.power_on(db.IDS, 5)
    m.go_stand()
    wait(m, "holding")
    m.start_policy()
    m.skill("roulade")
    port.imu = imu_block((math.cos(0.8), 0, math.sin(0.8), 0))                 # 翻滚中：机身倾 92°
    time.sleep(0.5)
    assert m.pol["falls"] == 0
    time.sleep(dm.SKILL_S["roulade"])                                          # 技能结束还躺着 -> 交给行走模型自己起身，这时才算倒地
    assert m.pol["falls"] == 1 and m.state == "policy"
    m.relax()


def test_level_mount_removes_a_mounting_tilt_and_keeps_real_tilt():
    """IMU 板装歪 2.7° 侧倾 + 1.1° 俯仰：调平后同一块数据读出来的重力 = 按关节角应有的方向；再调一次不再变。"""
    import math
    import duck_policy as dp
    pitch_true, roll_true = math.radians(3.4), 0.0
    g_true = (math.sin(pitch_true), 0.0, -math.cos(pitch_true))
    tilt = dp._mul((math.cos(math.radians(1.35)), math.sin(math.radians(1.35)), 0, 0), (math.cos(math.radians(0.55)), 0, math.sin(math.radians(0.55)), 0))
    g_meas = dp._rot(tilt, g_true)
    mount, ang, (mp, mr) = dp.level_mount(dp.MOUNT_DEFAULT, g_meas, pitch_true, roll_true)
    assert 2.5 < ang < 3.3 and abs(mr) > 2.0
    trim = dp._mul(mount, (dp.MOUNT_DEFAULT[0], -dp.MOUNT_DEFAULT[1], -dp.MOUNT_DEFAULT[2], -dp.MOUNT_DEFAULT[3]))
    g_fixed = dp._rot(trim, g_meas)
    assert max(abs(a - b) for a, b in zip(g_fixed, g_true)) < 1e-6
    mount2, ang2, _ = dp.level_mount(mount, g_fixed, pitch_true, roll_true)
    assert ang2 < 1e-4 and max(abs(a - b) for a, b in zip(mount, mount2)) < 1e-6


def test_body_tilt_from_legs_signs():
    import math
    import duck_policy as dp
    pos = list(dp.HOME_RAD)
    assert dp.body_tilt_from_legs(pos) == ((0.0, 0.0), (0.0, 0.0))
    pos[3] += math.radians(2)      # 左膝 +2° -> 左脚要求机身俯仰 +2°
    pos[12] -= math.radians(3)     # 右膝 -3° -> 右脚要求 +3°
    pos[1] += math.radians(1)      # 左髋滚转 +1° -> 侧倾 +1°
    (pl, rl), (pr, rr) = dp.body_tilt_from_legs(pos)
    assert [round(math.degrees(v), 3) for v in (pl, rl, pr, rr)] == [2.0, 1.0, 3.0, 0.0]


def test_volt_scale_matches_kissqy_runtime():
    import duck_policy as dp
    assert dp.volt_scale(7.4) == 1.0 and dp.volt_scale(None) == 1.0 and dp.volt_scale(0) == 1.0
    assert abs(dp.volt_scale(6.3) - 7.4 / 6.3) < 1e-9
    assert abs(dp.volt_scale(5.0) - 7.4 / 6.0) < 1e-9 and abs(dp.volt_scale(12.0) - 7.4 / 9.5) < 1e-9


def test_policy_rows_are_written_while_running(tmp_path):
    """逐拍日志要边跑边落盘：板子中途重启也不能整份丢（12-23 前滚翻那轮丢过）。"""
    import json
    import time
    import types
    import duck_motion as dm
    me = types.SimpleNamespace(log_dir=tmp_path)
    pol = {"rows": [{"t": 0.0}, {"t": 0.02}]}
    dm.Motion._start_row_writer(me, pol)
    deadline = time.time() + 3
    while pol["saved"] < 2 and time.time() < deadline:
        time.sleep(0.05)
    lines = open(pol["log_path"], encoding="utf-8").read().splitlines()   # 还没停止就已经在盘上
    assert [json.loads(x)["t"] for x in lines] == [0.0, 0.02]
    pol["rows"].append({"t": 0.04})
    pol["done"] = True
    pol["writer"].join(3)
    lines = open(pol["log_path"], encoding="utf-8").read().splitlines()
    assert len(lines) == 3 and json.loads(lines[-1])["t"] == 0.04


def test_roulade_refused_on_low_battery():
    """静止电压低时不许前滚翻：12-23 静止 7.2 V 翻到一半主板掉电死机。"""
    import types
    import threading
    import pytest
    import duck_motion as dm
    pol = {"skill": None, "pick": None, "sit": "up", "down_t": None, "vbat": 7.2}
    me = types.SimpleNamespace(lock=threading.Lock(), pol=pol, state="policy")
    with pytest.raises(dm.MotionError) as e:
        dm.Motion.skill(me, "roulade")
    assert "7.2" in str(e.value) and pol["skill"] is None
