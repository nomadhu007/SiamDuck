# SiamDuck

A small bipedal duck robot built with 15 Feetech HD-1910 bus servos and a Radxa Zero 3W, following the
[Microduck](https://github.com/pollen-robotics/microduck_rl) design by Pollen Robotics.
This repository has the two things you need to teach the duck a new motion and run it on the robot:

| Folder | What it is |
|---|---|
| [`Training/`](Training/) | Reinforcement-learning training framework (MuJoCo Warp + PPO). Train a motion in simulation, export it to ONNX. |
| [`Deploy/`](Deploy/) | On-board software: servo bus, IMU, 50 Hz control loop, browser control page, calibration, speech. One command deploys it from your computer to the robot. |

Workflow: **train in `Training/` → export ONNX → put the file in `Deploy/models/` → `python Deploy/deploy_board.py` → open `http://siamduck.local:8080/`**.

Start with [`Training/SIAMDUCK.md`](Training/SIAMDUCK.md) and [`Deploy/README.md`](Deploy/README.md).

Made by Siam Robotics Technology Co., Ltd. · https://siamrobot.org/

---

# SiamDuck（中文）

SiamDuck 是一只小鸭子双足机器人：15 个飞特 HD-1910 总线舵机 + Radxa Zero 3W 主控，结构参照 Pollen Robotics 的
[Microduck](https://github.com/pollen-robotics/microduck_rl)。这个仓库放的是“自己训练动作、自己部署到鸭子上”需要的两部分：

| 目录 | 内容 |
|---|---|
| [`Training/`](Training/) | 强化学习训练框架（MuJoCo Warp + PPO）：在仿真里训练动作，导出 ONNX 模型。 |
| [`Deploy/`](Deploy/) | 板上程序：舵机总线、IMU、50 Hz 控制循环、浏览器控制页面、标定、说话。一条命令从电脑部署到鸭子。 |

流程：**在 `Training/` 训练 → 导出 ONNX → 放进 `Deploy/models/` → `python Deploy/deploy_board.py` → 打开 `http://siamduck.local:8080/`**。

先看 [`Training/SIAMDUCK.md`](Training/SIAMDUCK.md) 和 [`Deploy/README.md`](Deploy/README.md)。

## 当前状态（请先读）

- `Deploy/` 的控制循环目前接的是 **61 维观测 → 14 个关节** 接口的行走 / 技能模型（社区 HD-1910 版 Microduck 模型用的接口）。这些模型不在本仓库里，各有自己的许可，需要自己取得后用 `--policies` 推到板上。
- `Training/` 训练出来的是 **65 → 15** 接口（多一个嘴关节）。这类模型现在可以部署到板上、在页面上列出、测板上推理速度；**接进行走控制循环的工作还在做**，做完会更新这里。
- 仓库里带的 3 个示例模型（`Deploy/models/`）是 65 → 15 接口，只在仿真里评过分，没有在真机上走过。

## 许可

- `Deploy/` 和本仓库新增的脚本、文档：Apache License 2.0（见 [`LICENSE`](LICENSE)）。
- `Training/` 是 [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)（Apache License 2.0）的修改版，改动清单见 [`Training/SIAMDUCK.md`](Training/SIAMDUCK.md)。
- 本仓库不带 3D 模型文件（`*.stl`）。仿真要用的网格属于 Pollen Robotics（CC BY-NC-SA 4.0，见 [`Training/LICENSE-MODELS.md`](Training/LICENSE-MODELS.md)），请从上游仓库取，做法见 [`Training/SIAMDUCK.md`](Training/SIAMDUCK.md)。

Siam Robotics Technology Co., Ltd. · https://siamrobot.org/
