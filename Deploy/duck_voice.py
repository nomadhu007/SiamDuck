"""小鸭子说话 / 鸭叫（HAT 声卡 TLV320AIC3104，ALSA 卡名 aic3104，喇叭接 J1）。

- 说话：在线合成（edge-tts，中 / 英 / 泰自动选音色，板子要联网）；板上装了 espeak-ng 才有离线兜底。
- 鸭叫：本地用 numpy 合成，不联网、不用素材文件。
- 播放时按声音的响度让嘴（ID 34）跟着张合；嘴没上力就只出声。
- 同一时间只播一段，正在播时再点会被拒绝。

系统侧的安装（驱动模块、设备树叠加层、混音器）见 README_cn.md “声卡” 一节。
"""
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

CARD = "plughw:aic3104"
RATE = 24000
MAX_CHARS = 200
MOUTH_MAX_DEG = 25.0
MOUTH_HZ = 10.0
VOICES = {"zh": "zh-CN-XiaoyiNeural", "th": "th-TH-PremwadeeNeural", "en": "en-US-AnaNeural"}
ESPEAK = {"zh": "cmn", "th": "th", "en": "en"}


class VoiceError(Exception):
    pass


def pick_lang(text: str) -> str:
    """有泰文字符 → th；有汉字 → zh；否则 en。"""
    if any("\u0e00" <= ch <= "\u0e7f" for ch in text):
        return "th"
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    return "en"


def quack_samples(n_quacks: int = 2, rate: int = RATE) -> np.ndarray:
    """合成鸭叫：带鼻音共振的锯齿波，音高先升后降，每声约 0.22 秒。返回 int16 单声道。"""
    out = []
    for k in range(n_quacks):
        dur = 0.22 if k < n_quacks - 1 else 0.30
        t = np.arange(int(dur * rate)) / rate
        x = t / dur
        f0 = 520.0 + 160.0 * np.sin(math.pi * np.minimum(x * 1.6, 1.0)) - 180.0 * x      # 先升后降
        ph = 2 * math.pi * np.cumsum(f0) / rate
        saw = sum(np.sin(h * ph) / h for h in range(1, 14))                              # 锯齿波（13 次谐波）
        nasal = 1.0 + 0.9 * np.sin(2 * math.pi * 1150 * t) * np.exp(-3 * x)              # 鼻腔共振，听起来才“嘎”
        env = np.minimum(x / 0.08, 1.0) * np.exp(-2.2 * x) * (x < 1.0)
        out.append(saw * nasal * env)
        out.append(np.zeros(int(0.07 * rate)))
    y = np.concatenate(out)
    y = y / (np.abs(y).max() + 1e-9) * 0.85
    return (y * 32767).astype(np.int16)


def write_wav(path, samples: np.ndarray, rate: int = RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())


def read_wav(path):
    """读 16 位 wav，返回 (单声道 float 数组 −1~1, 采样率)。"""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise VoiceError(f"只支持 16 位 wav（这个是 {w.getsampwidth() * 8} 位）")
        rate, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate


def mouth_track(x: np.ndarray, rate: int, hz: float = MOUTH_HZ, max_deg: float = MOUTH_MAX_DEG) -> list:
    """按响度算嘴的张开角度序列（每 1/hz 秒一个）：最响 = max_deg，安静 = 0。"""
    step = max(1, int(rate / hz))
    rms = [float(np.sqrt(np.mean(x[i:i + step] ** 2))) for i in range(0, len(x), step)]
    if not rms:
        return []
    top = max(max(rms), 1e-6)
    return [round(max_deg * min(1.0, (r / top) ** 0.6), 1) if r > 0.05 * top else 0.0 for r in rms]


def mp3_to_wav(mp3: Path, wav: Path) -> str:
    """MP3 解成 16 位单声道 wav。用 imageio-ffmpeg 自带的 ffmpeg（板上系统软件源装不了 mpg123，12-23）。返回错误信息，空 = 成功。"""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        exe = shutil.which("ffmpeg")
        if not exe:
            return f"没有 MP3 解码器（venv 里装 imageio-ffmpeg）：{e}"
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(mp3), "-ac", "1", "-ar", str(RATE), "-sample_fmt", "s16", str(wav)],
                       capture_output=True, text=True, timeout=25)
    return "" if r.returncode == 0 and wav.exists() else "解码失败：" + r.stderr.strip()[-120:]


def synth(text: str, out_wav: Path) -> str:
    """把文字合成到 out_wav，返回用的引擎名。在线失败就用离线兜底（装了 espeak-ng 才有）；都不行就报错。"""
    lang = pick_lang(text)
    mp3 = out_wav.with_suffix(".mp3")
    errs = []
    try:
        mp3.unlink(missing_ok=True)
        r = subprocess.run([sys.executable, "-m", "edge_tts", "--voice", VOICES[lang], "--text", text, "--write-media", str(mp3)],
                           capture_output=True, text=True, timeout=25)
        if r.returncode == 0 and mp3.exists() and mp3.stat().st_size > 1000:
            err = mp3_to_wav(mp3, out_wav)
            if not err:
                return "在线合成"
            errs.append(err)
        else:
            errs.append("在线合成没成功（板子没联网？）" + r.stderr.strip()[-120:])
    except subprocess.TimeoutExpired:
        errs.append("在线合成超时（板子没联网？）")
    if shutil.which("espeak-ng"):
        r = subprocess.run(["espeak-ng", "-v", ESPEAK[lang], "-s", "150", "-w", str(out_wav), text], capture_output=True, text=True, timeout=25)
        if r.returncode == 0 and out_wav.exists():
            return "离线合成（" + "；".join(errs) + "）"
        errs.append("espeak-ng: " + r.stderr.strip()[-120:])
    raise VoiceError("合成失败：" + "；".join(errs))


class Voice:
    def __init__(self, set_mouth=None, card: str = CARD, player=None):
        """set_mouth(deg) -> bool：把嘴转到 deg 度，嘴没上力返回 False（那就只出声）。player 只给单测换。"""
        self.set_mouth, self.card = set_mouth, card
        self.player = player or self._aplay
        self.lock = threading.Lock()
        self.busy = False
        self.last = {"what": "", "engine": "", "error": "", "seconds": 0.0}
        self.tmp = Path(tempfile.gettempdir()) / "siamduck_voice"

    def available(self) -> bool:
        try:
            return "aic3104" in Path("/proc/asound/cards").read_text()
        except OSError:
            return False

    def status(self) -> dict:
        return {"available": self.available(), "busy": self.busy, **self.last}

    def _aplay(self, wav):
        return subprocess.Popen(["aplay", "-q", "-D", self.card, str(wav)], stderr=subprocess.PIPE)

    def _begin(self):
        with self.lock:
            if self.busy:
                raise VoiceError("上一句还没说完")
            self.busy = True

    def quack(self, n: int = 2) -> dict:
        self._begin()
        try:
            self.tmp.mkdir(parents=True, exist_ok=True)
            wav = self.tmp / "quack.wav"
            write_wav(wav, quack_samples(max(1, min(int(n), 5))))
            return self._play(wav, "鸭叫", "本地合成")
        except Exception:
            self.busy = False
            raise

    def say(self, text: str) -> dict:
        text = " ".join(str(text).split())
        if not text:
            raise VoiceError("没有要说的字")
        if len(text) > MAX_CHARS:
            raise VoiceError(f"太长了（{len(text)} 字），一次最多 {MAX_CHARS} 字")
        self._begin()
        try:
            self.tmp.mkdir(parents=True, exist_ok=True)
            wav = self.tmp / "say.wav"
            wav.unlink(missing_ok=True)
            engine = synth(text, wav)
            return self._play(wav, text, engine)
        except Exception as e:
            self.busy = False
            self.last = {"what": text, "engine": "", "error": str(e), "seconds": 0.0}
            raise

    def _play(self, wav, what: str, engine: str) -> dict:
        x, rate = read_wav(wav)
        track, secs = mouth_track(x, rate), round(len(x) / rate, 2)
        self.last = {"what": what, "engine": engine, "error": "", "seconds": secs}

        def run():
            err = ""
            try:
                p = self.player(wav)
                t0, moved = time.time(), True
                for k, deg in enumerate(track):
                    if p.poll() is not None:
                        break
                    if moved and self.set_mouth:
                        try:
                            moved = bool(self.set_mouth(deg))
                        except Exception:
                            moved = False
                    wait = t0 + (k + 1) / MOUTH_HZ - time.time()
                    if wait > 0:
                        time.sleep(wait)
                rc = p.wait(timeout=secs + 5)
                if rc != 0:
                    err = "播放失败：" + (p.stderr.read().decode("utf-8", "replace").strip()[-160:] if p.stderr else f"退出码 {rc}")
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            finally:
                if self.set_mouth:
                    try:
                        self.set_mouth(0.0)
                    except Exception:
                        pass
                self.last["error"] = err
                self.busy = False
        threading.Thread(target=run, daemon=True).start()
        return self.status()
