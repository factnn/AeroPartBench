# Datasets and vehicle example

Obtain the CFD reference files from the dataset providers.

- DrivAerStar is available through [Harvard Dataverse](https://doi.org/10.7910/DVN/UXVXQV)
  and the [DrivAerStar Hugging Face dataset](https://huggingface.co/datasets/drivaerstar/DrivAerStar-Review).
- DrivAerML is available from its [dataset site](https://caemldatasets.org/drivaerml/)
  and [Hugging Face](https://huggingface.co/datasets/neashton/drivaerml).

## Prepare a DrivAerStar vehicle

The example maps predictions at sampled surface cells back to every valid cell
of one vehicle. Supply its original DrivAerStar boundary VTK with cell arrays
`Area`, `Normals`, `Pressure`, `WallShearStressi`, `WallShearStressj`, and
`WallShearStressk`. Supply your model predictions and the original-cell labels in
a separate NPZ archive with these arrays.

| Array | Meaning |
| --- | --- |
| `sample_index` | Distinct indices of at least five valid cells in the original VTK |
| `sample_coef` | Predicted `Cp, Cf_x, Cf_y, Cf_z` for those samples in index order |
| `part_id` | DrivAerStar part IDs for every original VTK cell |
| `frontal_area_m2` | Vehicle frontal area in square metres |

Read the part IDs and traction convention in the [input guide](input_format.md).
The example uses five nearest samples, with normalized inverse-distance weights
and exact copies at coincident sample locations. Score the prepared archive with
the same CPU CLI used for the synthetic example.

```bash
python -m pip install '.[drivaerstar]'
python examples/evaluation/drivaerstar_vehicle.py \
    --mesh vehicle.vtk --samples predictions.npz --output outputs/vehicle.npz
cfd-regional outputs/vehicle.npz --dataset star --units Pa --output outputs/vehicle.json
```

For DrivAerML, use its native boundary fields and aligned part IDs to build the
scorer NPZ directly. For predictions made on a sampled point set, record the
transfer rule used to align the predictions with the CFD surface.
