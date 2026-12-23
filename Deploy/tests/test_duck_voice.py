"""duck_voice：鸭叫合成、嘴的张合轨迹、语言选择、播放流程（不碰真声卡）。"""
import time

import numpy as np
import pytest

import duck_voice as dv


def test_pick_lang():
    assert dv.pick_lang("你好，我是小鸭子") == "zh"
    assert dv.pick_lang("สวัสดีครับ") == "th"
    assert dv.pick_lang("Hello duck") == "en"


def test_quack_is_audible_and_roundtrips_through_wav(tmp_path):
    q = dv.quack_samples(2)
    assert q.dtype == np.int16 and 0.4 < len(q) / dv.RATE < 1.2
    assert np.abs(q).max() > 20000 and abs(float(q.mean())) < 300
    dv.write_wav(tmp_path / "q.wav", q)
    x, rate = dv.read_wav(tmp_path / "q.wav")
    assert rate == dv.RATE and len(x) == len(q)


def test_mouth_track_opens_on_sound_and_closes_on_silence():
    rate = 8000
    loud = np.sin(2 * np.pi * 300 * np.arange(rate) / rate) * 0.8
    x = np.concatenate([np.zeros(rate), loud, np.zeros(rate)]).astype(np.float32)
    tr = dv.mouth_track(x, rate, hz=10, max_deg=25)
    assert len(tr) == 30
    assert max(tr[:9]) == 0 and max(tr[21:]) == 0
    assert min(tr[11:19]) > 20 and max(tr) <= 25


class FakeProc:
    def __init__(self, secs):
        self.t_end, self.stderr = time.time() + secs, None

    def poll(self):
        return 0 if time.time() >= self.t_end else None

    def wait(self, timeout=None):
        time.sleep(max(0.0, self.t_end - time.time()))
        return 0


def test_quack_moves_mouth_then_closes_and_refuses_overlap():
    seen = []
    v = dv.Voice(set_mouth=lambda d: seen.append(d) or True, player=lambda wav: FakeProc(0.5))
    st = v.quack(2)
    assert st["busy"] and st["engine"] == "本地合成" and st["seconds"] > 0.4
    with pytest.raises(dv.VoiceError):
        v.quack(1)                                  # 上一句没说完
    deadline = time.time() + 3
    while v.busy and time.time() < deadline:
        time.sleep(0.02)
    assert not v.busy and v.last["error"] == ""
    assert max(seen) > 10 and seen[-1] == 0.0       # 张过嘴，最后合上


def test_unpowered_mouth_still_plays():
    calls = []
    v = dv.Voice(set_mouth=lambda d: calls.append(d) and False, player=lambda wav: FakeProc(0.3))
    v.quack(1)
    while v.busy:
        time.sleep(0.02)
    assert v.last["error"] == "" and len(calls) == 2    # 第一次发现没上力就不再发，结束时再合一次


def test_say_rejects_empty_and_too_long():
    v = dv.Voice(player=lambda wav: FakeProc(0.1))
    with pytest.raises(dv.VoiceError):
        v.say("   ")
    with pytest.raises(dv.VoiceError):
        v.say("字" * (dv.MAX_CHARS + 1))
    assert not v.busy
