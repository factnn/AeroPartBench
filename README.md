# Regional CFD Benchmark

[简体中文](README_CN.md)

Find which components an aerodynamic surrogate predicts poorly, then use the
diagnosis to improve training. The benchmark implements regional pressure
guidance and component-level field and force evaluation from *Error Dilution
and Cancellation in the Evaluation of Neural Aerodynamics*.

## Train with regional pressure guidance

Install the optional PyTorch dependency using Python 3.10 or later.

```bash
python -m pip install '.[training]'
python examples/training/train_with_guidance.py --output outputs/training_demo.json
```

The CPU example trains a small predictor on synthetic surface fields. It starts
three continuations from the same weights and reports surface pressure RMSE,
wheel pressure RMSE and wheel force MAE on held-out cases. The three arms are
ordinary continuation, whole-surface pressure weighting and wheel guidance.

In your model, add the regional term to the existing field loss. The example
below assumes pressure is the first output channel and is expressed as `Cp`.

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

Use `cfd_regional.component_masks` to build the same component masks used for
evaluation. The [training guide](docs/training.md) covers mask preparation,
matched controls and validation-based weight selection.

In the paper's 1,400-vehicle DrivAerStar test, the two adapted models with wheel
guidance reduced wheel pressure RMSE by 2.58%–2.86% and wheel force MAE by
3.68%–4.97% relative to whole-surface pressure controls. Force was evaluated
independently of the pressure training objective and weight selection.

## Evaluate your predictions

The CPU scorer uses NumPy and PyYAML. Run the four-cell example to check the
net, summed regional and cellwise absolute drag errors `G`, `B` and `W`.

```bash
python -m pip install .
python examples/evaluation/synthetic_demo.py --write-npz outputs/example.npz
cfd-regional outputs/example.npz --dataset star --units coef --output outputs/scores.json
```

Use `score_case` from Python or pass an [aligned NPZ file](docs/input_format.md)
to the CLI. The [dataset guide](docs/datasets.md) shows how to project sampled
predictions onto a DrivAerStar vehicle's original CFD surface.

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/cfd_regional/`](src/cfd_regional/) | Scoring API, CLI, component rules and cohort statistics |
| [`src/cfd_regional/training/`](src/cfd_regional/training/) | Differentiable PyTorch loss |
| [`examples/training/`](examples/training/) | Matched continuation example |
| [`examples/evaluation/`](examples/evaluation/) | Scorer example and real-vehicle preparation |
| [`docs/`](docs/) | Training, data and input format guides |
| [`splits/`](splits/) | Fixed vehicle lists for the benchmark |
| [`tests/`](tests/) | Tests for scoring, statistical comparisons and training gradients |

Run the checks with `python -m unittest discover -s tests -v`.
