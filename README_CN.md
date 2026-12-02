# AeroPartBench

![AeroPartBench 汽车气动区域评估与训练项目封面，包含车辆压力误差图和机构标志](assets/aeropartbench-banner.png)

[English](README.md) · [快速开始](#快速开始)

给 PyTorch 气动预测模型加上指定部件的压力损失，并评估该部件的压力和力误差。

## DrivAerStar 测试结果

在 1,400 辆 DrivAerStar 测试车上，车轮指导降低了车轮压力和车轮力误差。同一模型的各组
从同一份权重出发，各续训十轮。压力权重按验证集车轮压力 RMSE 选定，车轮力单独用于测试评估。

| 模型 | 对照 | 车轮压力 RMSE 降幅 | 车轮力 MAE 降幅 |
| --- | --- | ---: | ---: |
| Transolver | 普通续训 | 4.92% | 7.46% |
| Transolver | 全表面压力加权 | 2.86% | 4.97% |
| PointNet | 普通续训 | 3.67% | 2.76% |
| PointNet | 全表面压力加权 | 2.58% | 3.68% |

在另一组匹配实验中，相比普通续训，前进气口指导将适配版 Transolver 的进气口力 MAE
从 **1.248 N 降至 0.571 N**。

![普通续训和车轮指导的轮区压力误差](assets/wheel-pressure-fields.png)

*同一辆 CFD 测试车在等预算续训后的轮区压力误差。上排是 Transolver，下排是 PointNet。
最右列显示绝对误差变化，蓝色表示误差变小。*

<details>
<summary>查看完整测试集的逐车压力误差改善分布</summary>

![逐车车轮压力 RMSE 降幅分布](assets/wheel-pressure-distributions.png)

*分别以普通续训和全表面压力加权为对照，正值表示车轮指导的压力误差更低。*

</details>

以上结果和图来自论文 *AeroPartBench: Error Dilution and Cancellation in the Evaluation of Neural
Aerodynamics* 第 4.4 节及图 2、图 6。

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
