# 运行与复现

在项目根目录使用 Python 3.10 或更高版本。四角点示例和回归测试只需要基础依赖，可以在普通 CPU 上运行。

## 复现十二个孔位

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m examples.reconstruct_slots
```

输出包括架体到相机的变换矩阵和十二个孔位的三维坐标。示例中 R1C1 和 R2C6 在相机坐标系下的深度分别为 **508.75 mm** 和 **526.25 mm**。输入角点、投影关系和坐标约定见[技术报告](TECHNICAL_REPORT.md)。

## 检查代码

```bash
python -m compileall -q tube_grabber tools examples tests
python -m unittest discover -s tests -v
python -m tube_grabber --help
```

## 查看同架搬运计划

仓库中的配置对应实验台。如果要在本机查看模拟扫描与规划，先将 [config/app.yaml](../config/app.yaml) 复制为同目录下的 `config/app.offline.yaml`，并把副本中的 `runtime.mode` 设为 `fake`。下面两条命令都显式使用该副本。

```bash
python -m tube_grabber --config config/app.offline.yaml scan --rack rack_1 --no-display
python -m tube_grabber --config config/app.offline.yaml plan-transfer --source rack_1.r1c1 --destination rack_1.r1c2
```

槽位地址按架号、行、列书写。源槽须有管，目标槽须为空。扫描输出各槽的状态，规划输出抓取点、放置点和法兰航点。

## 实验台配置

| 入口 | 用途 |
|---|---|
| [模型目录](../models/README.md) | 说明盖子和四螺丝权重的文件名、类别映射与验证命令。 |
| [手眼变换](../config/hand_eye.yaml)与[观察位姿](../config/poses.yaml) | 将腕部相机观测变换到机器人基座，并指定扫描时的观察位。 |
| [试管架标定](../config/racks/) | 保存首末两个槽心的归一化坐标。运行时根据当前架面四角重建整张网格。 |
| [运行时架构](ARCHITECTURE.md) | 说明扫描、规划、执行和放置复核怎样衔接。 |

接入实际设备时，视觉端需要 CUDA 版 PyTorch、Ultralytics 与 RealSense 驱动，机械臂端需要 RealMan SDK。操作前应核对手眼标定、观察位、TCP、限位及急停。先用 `doctor`、`arm-status`、`camera-check` 和 `gripper-status` 核对配置与设备状态，再在观察位用 `plan-transfer` 检查航点。实际搬运使用 `transfer`，程序会要求操作者确认空载和预览计划，释放后回到观察位复扫。
