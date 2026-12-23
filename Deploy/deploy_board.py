"""把 SiamDuck 板上程序和模型部署到 Radxa Zero 3W，并做健康检查。

    python tools/deploy_board.py                # 推程序 + 模型 + 装服务 + 重启 + 健康检查
    python tools/deploy_board.py --no-models    # 只推程序
    python tools/deploy_board.py --host <板子 IP> --user radxa --password radxa

板子：默认 radxa@siamduck.local（Radxa 官方系统的默认账号和密码，改过就用 --user / --password 或环境变量
SIAMDUCK_USER / SIAMDUCK_PASSWORD）。空板子第一次部署会自动装运行环境（setup_env.sh，要联网，几分钟）。
模型：deploy/models/ 里的 *.onnx，只推 manifest.json 里登记的。自己训练的模型导出成 onnx 放进去、在
manifest.json 里登记一条就会被推上去。
可选：--policies <目录>（或环境变量 SIAMDUCK_POLICIES）把目录里 <名字>/policy.onnx 推成板上
policies/kissqy_<名字>.onnx（61 -> 14 接口的行走 / 技能模型，名字 walk、sitstand、ground_pick、kick_left、roulade）。
页面: http://siamduck.local:8080/
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import paramiko

_HERE = Path(__file__).resolve().parent
DEPLOY = _HERE if (_HERE / "duck_web.py").is_file() else _HERE.parent / "deploy"     # 公开仓库里脚本和程序在同一目录
HERE = DEPLOY.parent
EXPORT = DEPLOY / "models"
FILES = ("duck_web.py", "duck_bus.py", "duck_motion.py", "duck_policy.py", "duck_voice.py", "duck_web.html",
         "siamduck-web.service", "bus_scan.py", "bus_probe.py", "cam_grab.py", "setup_env.sh")


def sh(c, cmd, timeout=120, check=True):
    _, o, e = c.exec_command(cmd, timeout=timeout)
    out, err = o.read().decode(errors="replace"), e.read().decode(errors="replace")
    code = o.channel.recv_exit_status()
    if check and code != 0:
        raise RuntimeError(f"板上命令失败({code}): {cmd}\n{out}\n{err}")
    return out.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="siamduck.local")
    ap.add_argument("--no-models", action="store_true")
    ap.add_argument("--user", default=os.environ.get("SIAMDUCK_USER", "radxa"))
    ap.add_argument("--password", default=os.environ.get("SIAMDUCK_PASSWORD", "radxa"))
    ap.add_argument("--policies", default=os.environ.get("SIAMDUCK_POLICIES", ""), help="含 <名字>/policy.onnx 的目录（61 -> 14 接口模型）")
    a = ap.parse_args()
    USER, PW = a.user, a.password
    REMOTE = f"/home/{USER}/siamduck"

    manifest = json.loads((DEPLOY / "models" / "manifest.json").read_text(encoding="utf-8"))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(a.host, username=USER, password=PW, timeout=15, allow_agent=False, look_for_keys=False)
    try:
        sh(c, f"mkdir -p {REMOTE}/models {REMOTE}/logs")
        sftp = c.open_sftp()
        for name in FILES:
            data = (DEPLOY / name).read_bytes()
            if name.endswith((".sh", ".service")):
                data = data.replace(b"\r\n", b"\n")                      # Windows 上检出的文件可能是 CRLF
            if name.endswith(".service") and USER != "radxa":
                data = data.replace(b"/home/radxa/", f"/home/{USER}/".encode()).replace(b"User=radxa", f"User={USER}".encode())
            with sftp.open(f"{REMOTE}/{name}", "wb") as f:
                f.write(data)
            print("推送", name)
        probe = f"{REMOTE}/venv/bin/python -c 'import numpy, onnxruntime; print(numpy.__version__, onnxruntime.__version__)'"
        env = sh(c, probe, check=False)
        if not env:                                                      # 空板子：第一次部署自动装运行环境
            print("板上还没有运行环境，正在安装（要联网，几分钟）…", flush=True)
            sh(c, f"sh {REMOTE}/setup_env.sh > {REMOTE}/logs/setup_env.log 2>&1", timeout=1800, check=False)
            env = sh(c, probe, check=False)
            if not env:
                sys.exit(f"板上运行环境没装好，看板上的 {REMOTE}/logs/setup_env.log")
        print("板上环境 numpy / onnxruntime:", env)
        sh(c, f"mkdir -p {REMOTE}/img")
        for f in sorted((DEPLOY / "img").glob("*.png")):          # 标定参考图（tools/calib_figs.py 生成）
            sftp.put(str(f), f"{REMOTE}/img/{f.name}")
        print("推送参考图", len(list((DEPLOY / "img").glob("*.png"))), "张")
        sftp.put(str(DEPLOY / "models" / "manifest.json"), f"{REMOTE}/models/manifest.json")
        # 61 -> 14 接口的行走和技能模型不随本仓库发布（各有自己的许可），只从 --policies 指的目录直接推到板上
        kqd = Path(a.policies) if a.policies else HERE.parent / "Microduck-kissqy" / "microduck-hd1910" / "firmware" / "policies"
        sh(c, f"mkdir -p {REMOTE}/policies")
        for name in ("walk", "sitstand", "ground_pick", "kick_left", "roulade"):
            kq = kqd / name / "policy.onnx"
            if kq.is_file():
                sftp.put(str(kq), f"{REMOTE}/policies/kissqy_{name}.onnx")
                print(f"推送 61->14 模型 {name}", kq.stat().st_size // 1024, "KB")
        if not a.no_models:
            for name in manifest:
                src = EXPORT / name
                if not src.is_file():
                    sys.exit(f"manifest 里登记了 {name}，但 {src} 不存在")
                sftp.put(str(src), f"{REMOTE}/models/{name}")
                print("推送模型", name, src.stat().st_size // 1024, "KB")
        sftp.close()

        old = sh(c, "systemctl show -p MainPID --value siamduck-web 2>/dev/null", check=False)
        sh(c, f"echo {PW} | sudo -S sh -c 'cp {REMOTE}/siamduck-web.service /etc/systemd/system/ && systemctl daemon-reload && "
              f"usermod -aG dialout,audio {USER} && "     # 舵机总线 /dev/ttyS2 属 dialout 组
              "systemctl enable siamduck-web >/dev/null 2>&1 && systemctl restart siamduck-web'")
        time.sleep(3)
        new = sh(c, "systemctl show -p MainPID --value siamduck-web")
        state = sh(c, "systemctl is-active siamduck-web", check=False)
        print(f"服务状态 {state}，PID {old or '-'} -> {new}")
        if state != "active" or new in ("", "0") or new == old:
            print(sh(c, f"echo {PW} | sudo -S journalctl -u siamduck-web -n 30 --no-pager", check=False))
            sys.exit("服务没有正常重启")
    finally:
        c.close()

    base = f"http://{a.host}:8080"
    h = json.loads(urllib.request.urlopen(base + "/healthz", timeout=10).read())
    if str(h["pid"]) != new:
        sys.exit(f"健康检查应答的 PID {h['pid']} 不是新进程 {new}")
    models = json.loads(urllib.request.urlopen(base + "/api/models", timeout=30).read())["models"]
    bad = [m for m in models if m.get("error")]
    for m in models:
        print("  模型", m["file"], m.get("error") or f"{m['obs_dim']} -> {m['act_dim']}  it{m['checkpoint']}")
    if bad or len(models) < len(manifest):
        sys.exit("板上模型不完整或加载失败")
    print(f"部署完成，管理页面: {base}/")


if __name__ == "__main__":
    main()
