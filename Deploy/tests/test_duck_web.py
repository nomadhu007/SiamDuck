"""duck_web 的接口单测：用真实导出的 onnx，在临时目录里起服务。

    ref/microduck_rl/.venv/Scripts/python.exe -m pytest deploy/tests/test_duck_web.py -q
"""
import importlib
import json
import shutil
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parent.parent
EXPORT = Path(__file__).resolve().parents[1] / "models"
MODEL = "walk_p1ax40lr2e5_it83500.onnx"


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    if not (EXPORT / MODEL).is_file():
        pytest.skip(f"没有导出文件 {EXPORT / MODEL}")
    home = tmp_path_factory.mktemp("siamduck")
    (home / "models").mkdir()
    shutil.copy(EXPORT / MODEL, home / "models" / MODEL)
    shutil.copy(DEPLOY / "models" / "manifest.json", home / "models" / "manifest.json")
    (home / "models" / "broken.onnx").write_bytes(b"not an onnx file")
    sys.path.insert(0, str(DEPLOY))
    import os

    os.environ["SIAMDUCK_HOME"] = str(home)
    web = importlib.reload(importlib.import_module("duck_web"))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", home
    srv.shutdown()


def call(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_and_health(base):
    url, _ = base
    assert call(url + "/healthz")[1]["ok"] is True
    html = urllib.request.urlopen(url + "/", timeout=10).read().decode("utf-8")
    assert "SiamDuck 管理页面" in html


def test_models_list_reads_metadata_and_shows_broken_file(base):
    url, _ = base
    code, d = call(url + "/api/models")
    assert code == 200
    by = {m["file"]: m for m in d["models"]}
    walk = by[MODEL]
    assert (walk["obs_dim"], walk["act_dim"], walk["joints"]) == (65, 15, 15)
    assert walk["checkpoint"] == "83500" and walk["slot"] == "walk" and walk["full_score"] is False
    assert "error" in by["broken.onnx"]  # 坏文件必须在列表里报错，不能悄悄消失


def test_bench_is_finite_and_within_budget(base):
    url, _ = base
    code, b = call(url + "/api/bench", {"model": MODEL, "n": 50})
    assert code == 200 and b["output_finite"] and b["n"] == 50
    assert 0 < b["mean_ms"] <= b["p99_ms"] <= b["max_ms"] and b["budget_ms"] == 20


def test_active_is_saved_and_rejects_bad_input(base):
    url, home = base
    assert call(url + "/api/active", {"slot": "walk", "model": MODEL})[0] == 200
    assert json.loads((home / "active.json").read_text(encoding="utf-8")) == {"walk": MODEL}
    assert MODEL in [m["file"] for m in call(url + "/api/models")[1]["models"] if m["active_slots"] == ["walk"]]
    assert call(url + "/api/active", {"slot": "walk", "model": "../../etc/passwd"})[0] == 400
    assert call(url + "/api/active", {"slot": "walk", "model": "broken.onnx"})[0] in (400, 500)
    assert call(url + "/api/active", {"slot": "fly", "model": MODEL})[0] == 400
    assert call(url + "/api/bench", {"model": "nope.onnx"})[0] == 400
    assert json.loads((home / "active.json").read_text(encoding="utf-8")) == {"walk": MODEL}  # 失败的请求不改已选


def test_joints_and_calibration_api(base, monkeypatch):
    import duck_bus
    import duck_web
    from test_duck_bus import FakePort

    base = base[0]
    port = FakePort()
    monkeypatch.setattr(duck_web, "_BUS", duck_bus.Bus(port))
    monkeypatch.setattr(duck_web, "_MOTION", None)
    r = json.loads(urllib.request.urlopen(base + "/api/joints").read())
    assert r["total"] == 15 and r["calibrated"] == 0 and r["imu"]["tilt_deg"] == 0.0

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())

    duck_web._HW["v"] = None
    hw = json.loads(urllib.request.urlopen(base + "/api/status").read())["hardware"]
    assert hw["servo_bus"].startswith("已接入，15 / 15") and hw["imu"].startswith("已接入") and hw["ok"] is True
    port.offline = {13}
    duck_web._HW["v"] = None
    hw = json.loads(urllib.request.urlopen(base + "/api/status").read())["hardware"]
    assert "14 / 15" in hw["servo_bus"] and "缺 ID [13]" in hw["servo_bus"] and hw["ok"] is False
    port.offline = set()
    assert post("/api/bus/torque_off", {})["no_reply"] == []
    assert len(post("/api/calib/zero", {"id": "all"})["saved"]) == 15
    port.pos[20] += 512
    post("/api/calib/dir", {"id": 20, "dir": -1})
    r = json.loads(urllib.request.urlopen(base + "/api/joints").read())
    assert r["calibrated"] == 15 and {j["id"]: j["angle_deg"] for j in r["joints"]}[20] == -45.0
    with pytest.raises(urllib.error.HTTPError) as e:
        post("/api/calib/zero", {"id": 99})
    assert e.value.code == 400
    assert all(addr == duck_bus.REG_TORQUE for _, addr, _ in port.writes)      # 除卸力外没有任何写


def test_motion_api_midpoint_power_on_stand_relax(base, monkeypatch):
    import time
    import duck_bus
    import duck_motion
    import duck_web
    from test_duck_bus import FakePort

    base = base[0]
    monkeypatch.setattr(duck_motion, "MIN_RAMP_S", 0.2)
    monkeypatch.setattr(duck_motion, "MAX_SPEED_DPS", 400.0)
    port = FakePort()
    port.torque = {i: 0 for i in duck_bus.IDS}
    port.pos[14] = 3                                                      # 真机实测：右踝零位读数 3
    monkeypatch.setattr(duck_web, "_BUS", duck_bus.Bus(port))
    monkeypatch.setattr(duck_web, "_MOTION", None)

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())

    def get():
        return json.loads(urllib.request.urlopen(base + "/api/motion").read())

    post("/api/calib/zero", {"id": "all"})
    for i in duck_bus.IDS:
        post("/api/calib/dir", {"id": i, "dir": -1})
    st = get()
    assert st["state"] == "relaxed" and st["ready"] is False and [r["id"] for r in st["plan"] if r["need_mid"]] == [14]
    with pytest.raises(urllib.error.HTTPError) as e:
        post("/api/motion/power_on", {"ids": "all", "model": "kissqy"})
    assert e.value.code == 409 and "设中位" in json.loads(e.value.read())["error"]
    assert [d["id"] for d in post("/api/servo/midpoint", {"id": "need"})["done"]] == [14]
    assert get()["ready"] is True
    assert post("/api/motion/power_on", {"ids": "all", "model": "kissqy"})["gain_p"] == 5
    with pytest.raises(urllib.error.HTTPError) as e:
        post("/api/calib/zero", {"id": 10})                               # 上力时不许改标定
    assert e.value.code == 400
    post("/api/motion/stand", {})
    end = time.time() + 3
    while get()["state"] != "holding" and time.time() < end:
        time.sleep(0.02)
    assert get()["state"] == "holding"
    assert post("/api/motion/relax", {})["state"] == "relaxed" and not any(port.torque.values())
