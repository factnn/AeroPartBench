# Regional CFD Benchmark

Evaluate where neural aerodynamic predictions are inaccurate and how those errors
affect drag. The benchmark scores pressure and wall shear on the original CFD
surface, reports errors for individual vehicle components, and measures how much
signed drag error cancels within and between those components. It implements the
protocol in *Error Dilution and Cancellation in the Evaluation of Neural Aerodynamics*.

## Quick start

Use Python 3.10 or later. NumPy and PyYAML are the only runtime dependencies for
scoring the included example or your own cell-aligned fields.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .

python examples/synthetic_demo.py --write-npz outputs/example.npz
cfd-regional outputs/example.npz --dataset star --units coef --output outputs/scores.json
```

The four-cell example has net, summed regional, and cellwise absolute drag errors
of 20, 100, and 300 drag counts, respectively.

## Score your data

Prepare one [NPZ input](docs/input_format.md) per vehicle using predictions,
reference fields, geometry and part labels in the same cell order. The CLI accepts
`star` for DrivAerStar and `ml` for DrivAerML. To score from Python, pass the same
arrays directly to `score_case`.

```python
from cfd_regional import aggregate, score_case

record = score_case(
    pred, truth, coords, normals, area, part_id, a_ref,
    dataset="star", units="coef",
)
print(record["roi.wheel.rmse_cp"], record["force.B_counts"])
summary = aggregate([record])
```

- [Dataset access and DrivAerStar vehicle example](docs/datasets.md)
- [Scoring definitions and evaluation splits](docs/protocol.md)

## Run the checks

```bash
python -m unittest discover -s tests -v
```

The tests cover units, cell validity, the region partitions for both datasets,
force cancellation and cohort statistics.
