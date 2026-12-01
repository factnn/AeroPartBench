# Scoring protocol

Pressure and wall shear are scored separately. For each region, the absolute field
score is the area-weighted RMSE. The relative score divides the square root of the
area-weighted squared error by the square root of the area-weighted squared
reference field. Use the same formulas over the complete vehicle surface for the
global scores. The wheel pressure RMSE ratio divides the wheel RMSE by the global
RMSE for the same vehicle.

## Drag errors

Let `d_i` be the signed drag coefficient error contributed by surface cell `i`.
In coefficient units it is
`area_i * ((Cp_pred - Cp_true) * n_x + Cf_x_pred - Cf_x_true) / a_ref`.

| Output | Definition |
| --- | --- |
| `G` | Absolute value of the sum of signed cell errors over the whole vehicle |
| `B` | Sum over regions of the absolute value of each region's signed error |
| `W` | Sum of absolute cell errors over the whole vehicle |
| `B - G` | Drag error that cancels between regions |
| `W - B` | Drag error that cancels within regions |

The units of keys ending in `_counts` are thousandths of a drag coefficient. To
convert a drag coefficient error to newtons, multiply by dynamic pressure and
frontal area. On a fixed mesh with a complete partition, `G <= B <= W`. Compare
these scores using the same mesh and partition for all predictions of a vehicle.

## Aggregation and splits

Score each vehicle first, then summarize the cohort. The scorecard uses the median
vehicle wheel/global pressure RMSE ratio and means for the reported errors.
`aggregate()` returns the mean, median and finite count of each metric.

The [split files](../splits/) record the evaluation protocol for this benchmark.

| Dataset | Cohort | Vehicles |
| --- | --- | --- |
| DrivAerStar | Training | 2,000 |
| DrivAerStar | Validation | 201 |
| DrivAerStar | Test | 1,400 |
| DrivAerML | Test | 48 |
| DrivAerML | Training for the benchmark retrainings | 435 |

For DrivAerML, the training list applies to models retrained for this benchmark.
Use the originating model's documentation for the training provenance of released
weights.
