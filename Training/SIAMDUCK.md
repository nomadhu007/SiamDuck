# SiamDuck 训练说明

这个目录是 [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)（Apache License 2.0）在提交 `5cb94ac` 上的修改版。
框架本身怎么用（任务列表、训练、回放、导出）看原版 [`README.md`](README.md) 和 [`AGENTS.md`](AGENTS.md)；这里只写 SiamDuck 加了什么、怎么从训练走到部署。

English summary: a modified copy of pollen-robotics/microduck_rl at commit `5cb94ac`. Changes: optional Feetech servo model on every joint
(`MICRODUCK_SERVO_JSON`, `MICRODUCK_KP_FW`), local teacher checkpoints for VelStand distillation, and three evaluation scripts (`scripts/siamduck_*.py`).

## 先取仿真网格（必须，本仓库不带 STL）

仿真模型的 XML 引用了 `src/mjlab_microduck/robot/*/assets/` 下的 `*.stl`，本仓库只保留 XML 和 `.part` 说明文件。训练前从上游同一提交把网格拷进来：

```bash
git clone https://github.com/pollen-robotics/microduck_rl upstream
git -C upstream checkout 5cb94ac
cp upstream/src/mjlab_microduck/robot/microduck/assets/*.stl       src/mjlab_microduck/robot/microduck/assets/
cp upstream/src/mjlab_microduck/robot/xl330_test_bench/assets/*.stl src/mjlab_microduck/robot/xl330_test_bench/assets/
```

## 相对原版的改动

| 文件 | 改动 |
|---|---|
| `src/mjlab_microduck/robot/microduck_constants.py` | 环境变量 `MICRODUCK_SERVO_JSON`（一个 BAM m6 舵机参数文件）把 15 个关节都换成这款舵机；`MICRODUCK_KP_FW` 是真机上舵机的 P 增益（默认 16）。不设这两个变量时和原版完全一样（XL330）。 |
| `src/mjlab_microduck/actuator/friction_dr_bam.py` | 飞特控制律需要的内部状态（限速目标）在批量仿真里补上，每次重置后重新初始化。 |
| `src/mjlab_microduck/tasks/distill.py` | 环境变量 `MICRODUCK_STAND_TEACHER_PT` / `MICRODUCK_ANCHOR_TEACHER_PT` 可以指定本地的教师模型存档，VelStand 蒸馏不必访问 wandb。 |
| `src/mjlab_microduck/tasks/mdp.py`、`tasks/microduck_velocity_env_cfg.py` | 行走任务的可选训练设置（单轴指令采样、速度跟踪奖励的宽度和权重、“完成指令速度的比例”奖励），都由 `SIAMDUCK_*` 环境变量开启，不设时和原版一样；代码里以 `SiamDuck` 注释标出。 |
| `scripts/siamduck_eval.py` | 对一个存档做严格的通过 / 摔倒评测（每个任务的判据写在文件开头）。 |
| `scripts/siamduck_watch.py` | 训练时自动评测新存档并汇总。 |
| `scripts/siamduck_drift.py` | 排查工具：往仿真里注入 IMU 安装偏角、关节零位偏差、关节方向标反等，看行走和倒地起身受多大影响。 |

## 环境

- 一台带 NVIDIA 显卡的电脑（训练用 4096 个并行环境时约需 8 GB 以上显存，环境数可以调小）。
- 安装 [uv](https://docs.astral.sh/uv/)，在本目录运行 `uv sync`。

## 舵机参数文件

换了舵机，仿真里的舵机模型也要换，否则仿真里能走、真机上不行。`MICRODUCK_SERVO_JSON` 指向一个 BAM m6 参数文件（字段 `kt`、`R`、`armature`、各摩擦项，`"model": "m6"`，`"actuator": "sts3215"`）。
这个文件**不随仓库发布**，需要你对自己的舵机做辨识得到，方法见 [Rhoban/bam](https://github.com/Rhoban/bam)。
`MICRODUCK_KP_FW` 要和真机上舵机的 P 增益一致（`../Deploy/duck_bus.py` 的 `MODEL_GAIN_P`）。

## 训练 → 导出 → 部署

```bash
# 1. 冒烟测试（几十秒，先确认配置没问题）
MICRODUCK_SERVO_JSON=/path/to/servo.json MICRODUCK_KP_FW=8 \
  uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5

# 2. 正式训练
MICRODUCK_SERVO_JSON=/path/to/servo.json MICRODUCK_KP_FW=8 \
  uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096

# 3. 评测一个存档（输出通过率和摔倒率）
MICRODUCK_SERVO_JSON=/path/to/servo.json MICRODUCK_KP_FW=8 \
  uv run python scripts/siamduck_eval.py --help

# 4. 导出 ONNX（观测归一化已经包含在文件里；必须用这个脚本导出）
MICRODUCK_SERVO_JSON=/path/to/servo.json MICRODUCK_KP_FW=8 \
  uv run python scripts/export.py Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file logs/rsl_rl/<实验>/<运行>/model_<轮数>.pt \
    --onnx-file ../Deploy/models/my_walk_it<轮数>.onnx --device cpu --num-envs 1

# 5. 在 ../Deploy/models/manifest.json 里登记这个文件，然后部署
python ../Deploy/deploy_board.py --host siamduck.local
```

Windows 的 PowerShell 里环境变量写成 `$env:MICRODUCK_SERVO_JSON = "C:/path/servo.json"` 单独一行。

训练和导出必须用同一组 `MICRODUCK_SERVO_JSON` / `MICRODUCK_KP_FW`：这两个变量不存在存档里。

## 部署端现状

本框架训练出的是 65 维观测 → 15 个关节的模型。`../Deploy/` 目前能把它部署到板上、列出、测推理速度；接进真机行走控制循环的工作还在做，见仓库根目录 README 的“当前状态”。

## 许可

代码 Apache License 2.0（[`LICENSE`](LICENSE)）。本仓库不带 `*.stl` 网格文件，它们版权属于 Pollen Robotics，CC BY-NC-SA 4.0（[`LICENSE-MODELS.md`](LICENSE-MODELS.md)）。
