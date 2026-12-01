# Regional CFD Benchmark

[简体中文](README_CN.md)

Add a region-specific pressure loss to a PyTorch aerodynamic model and measure
the resulting changes in pressure and force errors on vehicle components.

## Quick start

From the repository root with Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
cfd-regional train-demo
```

The CPU demo compares ordinary continuation, whole-surface pressure weighting
and wheel guidance from the same starting weights on synthetic data.

With CUDA-enabled PyTorch, this command trains all three arms on a GPU from the
same random initialization.

```bash
cfd-regional train-demo --from-scratch --device cuda
```

Use `--device cuda:0` to select the first visible GPU. Omit `--device` to run on
CPU and omit `--from-scratch` to use shared pretraining.

## Use with your own model

Add the regional term to your existing field loss. Here the first channel is
the pressure coefficient `Cp`.

```python
from cfd_regional.training import regional_pressure_loss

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
| `cfd-regional train-demo` | Run the training comparison on CPU or CUDA | [train_with_guidance.py](examples/training/train_with_guidance.py) |
| `cfd-regional score-demo` | Check the scores on a four-cell example | [synthetic_demo.py](examples/evaluation/synthetic_demo.py) |
| `cfd-regional prepare-star` | Convert a DrivAerStar VTK surface and sampled predictions to an aligned NPZ | [drivaerstar_vehicle.py](examples/evaluation/drivaerstar_vehicle.py) |
| `cfd-regional score` | Score an aligned prediction NPZ for DrivAerStar or DrivAerML | `python -m cfd_regional.cli score` |

Run `cfd-regional <command> --help` for options. The example scripts accept the
same options when run with `python`.

## Score a prediction

```bash
cfd-regional score-demo --output example.npz
cfd-regional score example.npz --dataset star --units coef --output scores.json
```

```python
from cfd_regional import score_npz

scores = score_npz("example.npz", dataset="star", units="coef")
```

For evaluation only, install with `python -m pip install .`. See the
[NPZ input format](docs/input_format.md) and [scoring protocol](docs/protocol.md).

## Prepare a DrivAerStar vehicle

```bash
python -m pip install '.[drivaerstar]'
cfd-regional prepare-star --mesh vehicle.vtk --samples predictions.npz --output vehicle.npz
cfd-regional score vehicle.npz --dataset star --units Pa --output vehicle_scores.json
```

The [data guide](docs/datasets.md) lists the VTK fields and prediction arrays.

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/cfd_regional/`](src/cfd_regional/) | Scoring, component masks and CLI |
| [`src/cfd_regional/training/`](src/cfd_regional/training/) | PyTorch loss and training demo |
| [`src/cfd_regional/preprocessing/`](src/cfd_regional/preprocessing/) | Dataset adapters |
| [`examples/`](examples/) | Example entry points |
| [`docs/`](docs/) | User guides |
| [`splits/`](splits/) | Benchmark vehicle lists |
| [`tests/`](tests/) | Unit tests |

Run the checks with `python -m unittest discover -s tests -v`.

## License

This project uses the [MIT License](LICENSE). Datasets and pretrained models
are subject to their respective upstream licenses.
