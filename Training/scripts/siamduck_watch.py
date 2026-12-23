#!/usr/bin/env python3
"""SiamDuck training watcher, runs detached on the training desktop.

Every ROUND_S: for every run under logs/rsl_rl whose name is a known SiamDuck line, evaluate the
checkpoints it has not evaluated yet (every EVERY-th iteration; velocity lines every VEL_EVERY) with
scripts/siamduck_eval.py, one at a time, servo env set from the run name. Results append to
<LOGS>/eval_<run>.jsonl. A motion run with >= FULL_NEEDED full-score checkpoints gets its train.exe killed:
its chain .bat then starts the next motion. A summary is rewritten to <LOGS>/eval_summary.md each round.

  uv run --no-sync python scripts/siamduck_watch.py            (loop)
  uv run --no-sync python scripts/siamduck_watch.py --once     (one round)
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOGS = Path(os.environ.get("SIAMDUCK_LOGS", str(REPO / "logs" / "siamduck_eval")))
SERVO = os.environ.get("SIAMDUCK_SERVO_JSON", "")          # BAM m6 servo parameter file for your servo (see SIAMDUCK.md)
ROUND_S, EVERY, VEL_EVERY, FULL_NEEDED = 900, 500, 2500, 5
FULL_PASS, FULL_FALL = 98.0, 1.0      # keep equal to scripts/siamduck_eval.py
TASK = {
    "groundpick": "Mjlab-GroundPick-Flat-MicroDuck",
    "ballkick": "Mjlab-BallKick-Flat-MicroDuck",
    "ballkickleft": "Mjlab-BallKickLeft-Flat-MicroDuck",
    "standup": "Mjlab-StandUp-Flat-MicroDuck",
    "sitstand": "Mjlab-SitStand-Flat-MicroDuck",
    "roulade": "Mjlab-Roulade-Flat-MicroDuck",
}
RUN_RE = re.compile(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_(?P<name>.+)$")


def parse(run: str):
    """run name -> (task, servo env, is_motion) or None."""
    if run == "xl330_base":
        return "Mjlab-Velocity-Flat-MicroDuck", {}, False
    m = re.fullmatch(r"hd1910_kp(\d+)(_[a-z0-9]+){0,2}", run)   # 12-22：允许两段后缀（配方_环境数），原来只认一段，_e4096 线两小时没被评   # _trkNN = walk fine-tune with a tighter tracking std
    if m:
        return "Mjlab-Velocity-Flat-MicroDuck", {"MICRODUCK_SERVO_JSON": SERVO, "MICRODUCK_KP_FW": m.group(1)}, False
    m = re.fullmatch(r"([a-z]+)_kp(\d+)", run)
    if m and m.group(1) in TASK:
        return TASK[m.group(1)], {"MICRODUCK_SERVO_JSON": SERVO, "MICRODUCK_KP_FW": m.group(2)}, True
    return None


def runs():
    for d in sorted((REPO / "logs" / "rsl_rl").glob("*/*")):
        m = RUN_RE.match(d.name)
        if d.is_dir() and m and parse(m.group("name")):
            yield d, m.group("name")


def done_iters(out: Path):
    if not out.exists():
        return {}
    res = {}
    for line in out.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            res[int(re.search(r"model_(\d+)\.pt", d["ckpt"]).group(1))] = d
    return res


def kill_run(name: str):
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like "
          f"'*--agent.run-name {name} *' -or $_.CommandLine -like '*--agent.run-name {name}' }} | "
          "ForEach-Object { Stop-Process -Id $_.ProcessId -Force; $_.ProcessId }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    return r.stdout.split()


def one_round(log):
    summary = ["# SiamDuck 评测汇总", "", f"更新：{datetime.datetime.now():%Y-%m-%d %H:%M}", "",
               "| 训练线 | 任务 | 已评测 | 满分数 | 最好通过率 | 最好的模型 | 状态 |", "|---|---|---|---|---|---|---|"]
    for d, name in runs():
        task, env_add, motion = parse(name)
        out = LOGS / f"eval_{name}.jsonl"
        have = done_iters(out)
        step = EVERY if motion or name.startswith("hd1910_kp") and name.count("_") >= 2 else VEL_EVERY
        cks = sorted((int(p.stem.split("_")[1]), p) for p in d.glob("model_*.pt"))
        # 同名线从旧存档重续时, 旧目录里"新目录起点之后"的存档已作废, 不评 (12-20 捡东西线旧 23500/24000 被重评)。
        newer = [int(q.stem.split("_")[1]) for d2, n2 in runs() if n2 == name and d2.name > d.name for q in d2.glob("model_*.pt")]
        if newer:
            cks = [(i, p) for i, p in cks if i < min(newer)]
        todo = [(i, p) for i, p in cks if i > 0 and i % step == 0 and i not in have]
        for i, p in (todo[-3:] if motion else todo[-1:]):  # newest first; velocity lines: newest only
            env = {**os.environ, **env_add}
            if not env_add:
                env.pop("MICRODUCK_SERVO_JSON", None)
                env.pop("MICRODUCK_KP_FW", None)
            cmd = ["uv", "run", "--no-sync", "python", "scripts/siamduck_eval.py", task, str(p), "--out", str(out)]
            t0 = time.time()
            r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
            log(f"{name} model_{i}: rc {r.returncode} {time.time() - t0:.0f}s "
                + (r.stdout.strip().splitlines()[-1][:300] if r.returncode == 0 and r.stdout.strip() else r.stderr[-600:]))
        have = done_iters(out)
        # 12-18 满分 = 通过率 >= 98 % 且摔倒率 <= 1 % (原来要求 240 个环境全过, GroundPick 99.17 % 评了 39 次也没有一个满分)。
        # 按记录里的数字现算, 旧记录也适用; 起身/翻滚本来就在地上, 旧记录的"摔倒率"不适用, 它们的通过判据已含"最后站稳"。
        ground = name.split("_")[0] in ("standup", "roulade")
        full = sorted(i for i, x in have.items() if x["pass %"] >= FULL_PASS and (ground or x.get("fall %", 0.0) <= FULL_FALL))
        best = max(have.items(), key=lambda kv: (kv[1]["pass %"], kv[0]), default=(None, None))
        state = "训练中"
        flag = LOGS / f"done_{name}.txt"
        if motion and len(full) >= FULL_NEEDED:
            if not flag.exists():
                pids = kill_run(name)
                flag.write_text(f"{datetime.datetime.now():%Y-%m-%d %H:%M} 满分 {full} -> 停训 pid {pids}\n", encoding="utf-8")
                log(f"{name}: {len(full)} full-score checkpoints {full} -> killed {pids}")
            state = "已满 5 个满分（≥98%），停训"
        summary.append(f"| {name} | {task.replace('Mjlab-', '').replace('-MicroDuck', '')} | {len(have)} | {len(full)} "
                       f"| {best[1]['pass %'] if best[1] else '-'} | {('model_' + str(best[0])) if best[0] is not None else '-'} | {state} |")
    (LOGS / "eval_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    logf = open(LOGS / "watch.log", "a", encoding="utf-8")

    def log(s):
        logf.write(f"{datetime.datetime.now():%m-%d %H:%M:%S} {s}\n")
        logf.flush()

    log("watch start")
    while True:
        try:
            one_round(log)
        except Exception as e:  # keep watching; the error is in watch.log
            log(f"round error: {e!r}")
        if a.once:
            break
        time.sleep(ROUND_S)


if __name__ == "__main__":
    sys.exit(main())
