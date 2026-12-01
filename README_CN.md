# 汽车气动区域评估与训练

[English](README.md)

先找出气动预测模型在哪些部件上算得不准，再用这个诊断结果改进训练。本仓库实现了论文
*Error Dilution and Cancellation in the Evaluation of Neural Aerodynamics*
中的区域压力指导，以及按部件评估压力、壁面剪切和阻力误差的方法。

## 用区域指标训练模型

在 Python 3.10 或以上的环境安装可选的 PyTorch 训练依赖。

```bash
python -m pip install '.[training]'
python examples/training/train_with_guidance.py --output outputs/training_demo.json
```

这个 CPU 示例在合成表面场上训练一个小模型，从同一份权重出发比较普通续训、全表面压力加权
和车轮指导。在留出的样本上报告整车压力 RMSE、车轮压力 RMSE 和车轮力 MAE。

接入自己的模型时，把区域项加到原有的场预测损失上。下面假设输出首通道是压力系数 `Cp`。

```python
from cfd_regional.training import regional_pressure_loss

optimizer.zero_grad(set_to_none=True)
pred = model(inputs)
loss = field_loss(pred, target) + weight * regional_pressure_loss(
    pred[..., 0], target[..., 0], cell_area, wheel_mask, valid_mask=valid_cells,
)
loss.backward()
optimizer.step()
```

用 `cfd_regional.component_masks` 获取与评分器一致的部件掩码。[训练指南](docs/training.md)
说明了掩码准备、匹配对照和验证集选权重的做法。

论文在 1,400 辆 DrivAerStar 测试车上验证了两种适配模型。相对全表面压力对照，车轮指导使
车轮压力 RMSE 降低 2.58%–2.86%，车轮力 MAE 降低 3.68%–4.97%。部件力只用于独立评估，
训练和选权重用的是压力误差。

## 评估自己的预测

CPU 评分器只依赖 NumPy 和 PyYAML。以下四单元示例可以检查整车净阻力误差 `G`、部件绝对
误差之和 `B` 和单元绝对误差之和 `W`。

```bash
python -m pip install .
python examples/evaluation/synthetic_demo.py --write-npz outputs/example.npz
cfd-regional outputs/example.npz --dataset star --units coef --output outputs/scores.json
```

可以直接调用 Python 接口 `score_case`，也可以用命令行接收[对齐的 NPZ 输入](docs/input_format.md)。
[数据指南](docs/datasets.md)演示怎样将采样预测映射回一辆 DrivAerStar 车的原始 CFD 表面。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`src/cfd_regional/`](src/cfd_regional/) | 评分接口、命令行、部件规则与统计 |
| [`src/cfd_regional/training/`](src/cfd_regional/training/) | PyTorch 可微训练损失 |
| [`examples/training/`](examples/training/) | 匹配续训示例 |
| [`examples/evaluation/`](examples/evaluation/) | 评分示例和真实车辆数据转换 |
| [`docs/`](docs/) | 训练、数据和输入格式说明 |
| [`splits/`](splits/) | 基准固定的车辆划分 |
| [`tests/`](tests/) | 评分、统计和训练梯度测试 |

运行 `python -m unittest discover -s tests -v` 检查环境。
