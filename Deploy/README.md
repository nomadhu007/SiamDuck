# Deploy：把程序和模型部署到鸭子上

English summary: on-board software for SiamDuck (Radxa Zero 3W, 15 Feetech HD-1910 servos on a 1 Mbps bus, IMU board as bus device 200).
`python deploy_board.py --host <ip>` copies the program and the models in `models/` to the board, installs the service and checks it.
Control page: `http://siamduck.local:8080/`.

## 硬件

| 部件 | 说明 |
|---|---|
| 主控 | Radxa Zero 3W（RK3566），Radxa 官方 Debian 11 系统 |
| 舵机 | 15 个飞特 HD-1910，飞特协议 1 Mbps，接主控 UART2（`/dev/ttyS2`）。ID：右腿 10~14、左腿 20~24、头颈 30~33、嘴 34（每条腿依次是髋偏航、髋滚转、髋俯仰、膝、踝） |
| IMU | 挂在舵机总线上的 IMU 板，ID 200 |
| 相机 | IMX219（可选） |
| 声音 | 扩展板上的 TLV320AIC3104 声卡 + 喇叭（可选，说话 / 鸭叫用） |

## 第一次部署

1. **刷系统**：给 Radxa Zero 3W 刷官方 Debian 11 镜像，开机连上 WiFi，主机名设成 `siamduck`。
2. **打开舵机串口**：在板上运行 `sudo rsetup` → Overlays → 启用 UART2-M0，重启。
3. **电脑上装依赖**：`pip install paramiko`（Python 3.9 以上）。
4. **部署**（在本目录运行）：

   ```
   python deploy_board.py --host siamduck.local
   ```

   默认账号是 Radxa 镜像的 `radxa` / `radxa`，改过就加 `--user` / `--password`。空板子第一次会自动装运行环境（numpy、onnxruntime 等，要联网，几分钟）。结束时打印“部署完成”和页面地址。
5. **打开页面**：`http://siamduck.local:8080/`（或 `http://<板子 IP>:8080/`）。

以后改了程序或换了模型，再跑一次同一条命令。只推程序不推模型加 `--no-models`。**部署会重启板上服务，鸭子会卸力，先把它放稳或扶住。**

## 标定（新鸭子必做一次，在“标定”页）

1. **零位**：照页面的参考图把关节摆到图示位置，逐个记录。
2. **方向**：照图上的正方向掰一下每个关节，角度变大点“正确”，变小点“反向”。头部四个关节一定要逐个核对：方向反了走路可能看不出来，但头会歪、倒地后起不来。
3. **IMU 调平**：鸭子上力站稳在平地上，点“IMU 调平标定”。不做的话走路会往一边偏。

## 放自己的模型

1. 在 `../Training/` 训练并导出 ONNX（见 `../Training/SIAMDUCK.md`）。
2. 把 `.onnx` 放进 `models/`，在 `models/manifest.json` 里登记一条：

   ```json
   "my_walk_it5000.onnx": {"label": "我的行走模型", "slot": "walk", "full_score": false, "score": "仿真成绩写这里"}
   ```
3. 运行 `python deploy_board.py --host siamduck.local`。脚本会核对板上能加载每个模型，并打印它的输入输出维度。
4. 在页面“模型”页可以看到它、测板上推理速度、选用。

**现状说明**：行走控制循环目前接的是 61 → 14 接口的模型（放在板上 `policies/kissqy_<名字>.onnx`，用 `--policies <目录>` 推，目录里是 `walk/policy.onnx`、`sitstand/policy.onnx`、`ground_pick/policy.onnx`、`kick_left/policy.onnx`、`roulade/policy.onnx`）。`Training/` 训练出的 65 → 15 模型已经能部署、列出和测速，接进行走循环还在做。

## 页面功能

- **行走**：上力站立、启动行走、方向控制、坐下 / 站起来 / 低头捡东西 / 踢 / 前滚翻、头部动作、张嘴、说话和鸭叫、电池电压。
- **关节**：每个舵机的位置、电压、温度、负载，单个关节试动。
- **标定**：零位、方向、IMU 调平。
- **状态**：温度、内存、WiFi、相机、舵机总线和 IMU 是否在线。
- **模型**：已部署的模型、板上推理测速。

安全：电池静止电压低于 7.4 V 时拒绝前滚翻（翻滚时电压会再掉 1 V 以上，主板可能掉电）；总线成批掉线、舵机顶死、电压过低都会自动处理并写日志。日志在板上 `~/siamduck/logs/`，行走时逐拍数据每秒落盘一次。

## 说话（可选）

要先让系统认到扩展板上的声卡（`aplay -l` 里出现 `aic3104`）：编译 `snd-soc-tlv320aic3x` 驱动模块、加 I2C3 和声卡两个设备树叠加层、设置混音器音量。认到声卡后页面上的“说话”“鸭叫”就能用。说话用在线语音合成，板子要联网；鸭叫是本地合成。

## 文件

| 文件 | 作用 |
|---|---|
| `deploy_board.py` | 部署脚本（电脑上运行） |
| `duck_web.py` / `duck_web.html` | 板上网页服务和页面 |
| `duck_motion.py` | 上力、站立、50 Hz 控制循环、技能、保护 |
| `duck_policy.py` | 模型观测拼装、动作换算、IMU 安装角 |
| `duck_bus.py` | 飞特总线协议、标定数据 |
| `duck_voice.py` | 说话和鸭叫 |
| `bus_scan.py` / `bus_probe.py` | 总线排查工具（板上运行） |
| `setup_env.sh` | 板上运行环境安装 |
| `siamduck-web.service` | 开机自启服务 |
| `tests/` | 单元测试：`python -m pytest tests -q`（需要 numpy、onnxruntime、pillow、pytest） |
