# Training with regional pressure guidance

Choose a component that matters for the intended application. You can use the
[scorer](protocol.md) on a baseline's training or validation predictions to
help make this choice. Fix the component before assessing the test set.

## Objective

Keep the predictor's global field loss and add `weight * regional_pressure_loss`.
For each vehicle, the additional term is the area-weighted pressure RMSE on the
selected component divided by the area-weighted RMS of CFD reference pressure over
all valid surface cells. The loss averages this ratio over vehicles. Both square
roots use a stabilizer of `1e-12` added to the area-weighted mean square.

The training function accepts pressure coefficients, cell areas and boolean
masks on the same device. Every input has shape `[cells]` or `[vehicles, cells]`.
For models trained on normalized fields, convert predictions back to `Cp` in
PyTorch so the regional term remains differentiable. Pass `valid_mask` for
padding or excluded cells. Provide a selected region with at least one valid
cell in each vehicle. For half-precision inputs the loss arithmetic uses at
least single precision.

## Build the masks once per surface

Use the original CFD cell order and the dataset's part IDs described in the
[input guide](input_format.md). The mask builder returns a boolean array for each
component. Cache it alongside the geometry and collate it with the same order
and padding as the fields.

```python
import torch
from aeropartbench import component_masks

masks = component_masks(coords, normals, area, part_id, dataset="star", mask=valid)
wheel_mask = torch.as_tensor(masks["wheel"], device=pred.device)
```

For training on sampled cells, select the same indices in the area array and
the component and validity masks. The normalization then uses the sampled
surface. Evaluate the resulting predictions on the original surface using the
same transfer rule for every run.

## Measure the gain with matched controls

Use the same starting weights, data order, optimizer setup and update budget
across the three arms. For training from scratch, apply the objective from the
first update of a randomly initialized model. The demo copies the same random
weights to all three arms when run with `--from-scratch`. With `--device cuda`,
training uses CUDA and sends the final predictions to the NumPy scorer on CPU.

| Arm | Objective |
| --- | --- |
| Ordinary training | Original global field loss |
| Whole-surface pressure control | Original loss plus the same form of pressure term over all valid cells |
| Regional guidance | Original loss plus the pressure term on the selected component |

Use a boolean all-surface mask for the whole-surface control. If you also test
reweighting the original whole-surface pressure loss, include it among the
global controls. Choose the weights for the two additional-term arms using
validation target-region pressure RMSE. If the application requires a maximum
whole-surface pressure error, apply that same validation ceiling to both sweeps.
The useful weight range depends on the original loss and the application. The
demonstration uses a fixed shared weight to show the interface.

On the held-out test vehicles, report pressure RMSE of the chosen component and
of the whole surface. Evaluate the component's force error with `score_case`.
For example, `roi.wheel.absolute_drag_error_N` is the absolute streamwise force
error of the combined wheel region. It provides an outcome independent of the
pressure loss. For multiple vehicles, average the per-vehicle force errors to
obtain MAE and use paired comparisons between runs on the same vehicles.
