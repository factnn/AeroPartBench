# AeroPartBench

![AeroPartBench cover featuring vehicle pressure errors and institutional logos](assets/aeropartbench-banner.png)

[Paper](https://arxiv.org/abs/2612.04313) · [简体中文](README_CN.md) · [Quick start](#quick-start)

Add a region-specific pressure loss to a PyTorch aerodynamic model and measure
the resulting changes in pressure and force errors on vehicle components.

## Training results on DrivAerStar

Wheel guidance reduced both wheel pressure and wheel force errors on 1,400
DrivAerStar test vehicles. Within each adapted model, the runs started from the
same weights and trained for ten more epochs. Validation wheel pressure RMSE
selected the pressure weights. Wheel force served as a separate test metric.

| Model | Compared with | Wheel pressure RMSE reduction | Wheel force MAE reduction |
| --- | --- | ---: | ---: |
| Transolver | Ordinary continuation | 4.92% | 7.46% |
| Transolver | Whole-surface pressure weighting | 2.86% | 4.97% |
| PointNet | Ordinary continuation | 3.67% | 2.76% |
| PointNet | Whole-surface pressure weighting | 2.58% | 3.68% |

In a separate matched comparison, guiding the front intake reduced the adapted
Transolver's intake-force MAE from **1.248 N to 0.571 N** relative to ordinary
continuation.

![Wheel pressure errors for ordinary continuation and wheel guidance](assets/wheel-pressure-fields.png)

*Wheel pressure errors on one CFD test vehicle after equal-budget continuation.
Transolver is on the top row and PointNet on the bottom. The last column shows
the change in absolute error, with blue indicating a reduction.*

<details>
<summary>Pressure improvements across the full test set</summary>

![Distributions of per-vehicle wheel pressure RMSE reductions](assets/wheel-pressure-distributions.png)

*Per-vehicle wheel pressure RMSE reduction relative to ordinary continuation or
whole-surface pressure weighting. Positive values favor wheel guidance.*

</details>

The results and figures are from Section 4.4 and Figures 2 and 6 of *AeroPartBench: Error Dilution and Cancellation
in the Evaluation of Neural Aerodynamics*.

## Quick start

From the repository root, install the `aeropartbench` package with training support
using Python 3.10 or later. Then run the demo.

```bash
python -m pip install -r requirements.txt
aeropartbench train-demo
```

The CPU demo compares ordinary continuation, whole-surface pressure weighting
and wheel guidance from the same starting weights on synthetic data.

With CUDA-enabled PyTorch, this command trains all three arms on a GPU from the
same random initialization.

```bash
aeropartbench train-demo --from-scratch --device cuda
```

Use `--device cuda:0` to select the first visible GPU. Omit `--device` to run on
CPU and omit `--from-scratch` to use shared pretraining.

## Use with your own model

Add the regional term to your existing field loss. Here the first channel is
the pressure coefficient `Cp`.

```python
from aeropartbench.training import regional_pressure_loss

loss = base_loss + weight * regional_pressure_loss(
    pred[..., 0], target[..., 0], cell_area, wheel_mask, valid_mask=valid_cells,
)
```

Build `wheel_mask` from the cell labels and geometry with `component_masks`.
For training from scratch, initialize your model as usual and use this loss from
the first optimizer update.
See the [training guide](docs/training.md) for the input shapes, weight selection
and matched controls.

## Commands

| Command | Use | Python script |
| --- | --- | --- |
| `aeropartbench train-demo` | Run the training comparison on CPU or CUDA | [train_with_guidance.py](examples/training/train_with_guidance.py) |
| `aeropartbench score-demo` | Check the scores on a four-cell example | [synthetic_demo.py](examples/evaluation/synthetic_demo.py) |
| `aeropartbench prepare-star` | Convert a DrivAerStar VTK surface and sampled predictions to an aligned NPZ | [drivaerstar_vehicle.py](examples/evaluation/drivaerstar_vehicle.py) |
| `aeropartbench score` | Score an aligned prediction NPZ for DrivAerStar or DrivAerML | `python -m aeropartbench.cli score` |

Run `aeropartbench <command> --help` for options. The example scripts accept the
same options when run with `python`.

## Score a prediction

```bash
aeropartbench score-demo --output example.npz
aeropartbench score example.npz --dataset star --units coef --output scores.json
```

```python
from aeropartbench import score_npz

scores = score_npz("example.npz", dataset="star", units="coef")
```

For evaluation only, install with `python -m pip install .`. See the
[NPZ input format](docs/input_format.md) and [scoring protocol](docs/protocol.md).

## Prepare a DrivAerStar vehicle

```bash
python -m pip install '.[drivaerstar]'
aeropartbench prepare-star --mesh vehicle.vtk --samples predictions.npz --output vehicle.npz
aeropartbench score vehicle.npz --dataset star --units Pa --output vehicle_scores.json
```

The [data guide](docs/datasets.md) lists the VTK fields and prediction arrays.

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/aeropartbench/`](src/aeropartbench/) | Scoring, component masks and CLI |
| [`src/aeropartbench/training/`](src/aeropartbench/training/) | PyTorch loss and training demo |
| [`src/aeropartbench/preprocessing/`](src/aeropartbench/preprocessing/) | Dataset adapters |
| [`examples/`](examples/) | Example entry points |
| [`docs/`](docs/) | User guides |
| [`splits/`](splits/) | Benchmark vehicle lists |
| [`tests/`](tests/) | Unit tests |

Run the checks with `python -m unittest discover -s tests -v`.

## Citation

```bibtex
@misc{zang2026aeropartbencherrordilutioncancellation,
  title = {AeroPartBench: Error Dilution and Cancellation in the Evaluation of Neural Aerodynamics},
  author = {Peiyu Zang and Chenheng Xu and Yixin Zhu},
  year = {2026},
  eprint = {2612.04313},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.04313}
}
```

## License

This project uses the [MIT License](LICENSE). Datasets and pretrained models
are subject to their respective upstream licenses.
