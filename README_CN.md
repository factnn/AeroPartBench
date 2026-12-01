# 汽车气动区域评估与训练

[English](README.md)

给 PyTorch 气动预测模型加上指定部件的压力损失，并评估该部件的压力和力误差。

## 快速开始

在仓库根目录运行，使用 Python 3.10 或以上版本。

```bash
python -m pip install -r requirements.txt
cfd-regional train-demo
```

CPU 示例在合成数据上从同一份权重出发，比较普通续训、全表面压力加权和车轮指导。

安装支持 CUDA 的 PyTorch 后，可以用下面的命令让三组从同一份随机权重开始在显卡上训练。

```bash
cfd-regional train-demo --from-scratch --device cuda
```

`--device cuda:0` 选择第一张可见显卡。省略 `--device` 时使用 CPU，省略 `--from-scratch` 时从共同预训练的权重续训。

## 接入自己的模型

在现有场预测损失上加一项。下面假设第一个通道是压力系数 `Cp`。

```python
from cfd_regional.training import regional_pressure_loss

loss = base_loss + weight * regional_pressure_loss(
    pred[..., 0], target[..., 0], cell_area, wheel_mask, valid_mask=valid_cells,
)
```

用 `component_masks` 根据单元几何和部件标签得到 `wheel_mask`。
从头训练时，正常初始化模型，从第一次参数更新起使用这个损失。
输入维度、权重选择和匹配对照见[训练指南](docs/training.md)。

## 命令

| 命令 | 用途 | Python 脚本 |
| --- | --- | --- |
| `cfd-regional train-demo` | 在 CPU 或 CUDA 上运行训练对比 | [train_with_guidance.py](examples/training/train_with_guidance.py) |
| `cfd-regional score-demo` | 用四单元例子检查评分 | [synthetic_demo.py](examples/evaluation/synthetic_demo.py) |
| `cfd-regional prepare-star` | 将 DrivAerStar 的 VTK 表面和采样预测转成对齐的 NPZ | [drivaerstar_vehicle.py](examples/evaluation/drivaerstar_vehicle.py) |
| `cfd-regional score` | 评估对齐后的 DrivAerStar 或 DrivAerML 预测 | `python -m cfd_regional.cli score` |

用 `cfd-regional <命令> --help` 查看参数。用 `python` 直接运行示例脚本时，参数相同。

## 评估预测

```bash
cfd-regional score-demo --output example.npz
cfd-regional score example.npz --dataset star --units coef --output scores.json
```

```python
from cfd_regional import score_npz

scores = score_npz("example.npz", dataset="star", units="coef")
```

只用评分功能时，运行 `python -m pip install .` 即可。另见 [NPZ 输入格式](docs/input_format.md)
和[评分规则](docs/protocol.md)。

## 准备 DrivAerStar 车辆数据

```bash
python -m pip install '.[drivaerstar]'
cfd-regional prepare-star --mesh vehicle.vtk --samples predictions.npz --output vehicle.npz
cfd-regional score vehicle.npz --dataset star --units Pa --output vehicle_scores.json
```

[数据指南](docs/datasets.md)列出了所需的 VTK 字段和预测数组。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`src/cfd_regional/`](src/cfd_regional/) | 评分、部件掩码和命令行 |
| [`src/cfd_regional/training/`](src/cfd_regional/training/) | PyTorch 损失和训练示例 |
| [`src/cfd_regional/preprocessing/`](src/cfd_regional/preprocessing/) | 数据集适配 |
| [`examples/`](examples/) | 示例脚本入口 |
| [`docs/`](docs/) | 使用说明 |
| [`splits/`](splits/) | 基准车辆划分 |
| [`tests/`](tests/) | 单元测试 |

运行 `python -m unittest discover -s tests -v` 检查环境。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。数据集和预训练模型遵循各自的上游许可。
