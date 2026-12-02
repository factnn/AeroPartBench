# Scorer input

For each vehicle, store the following arrays in an NPZ archive or pass them to
`score_case`. Use the original CFD surface cell order throughout.

| Array | Shape | Meaning |
| --- | --- | --- |
| `pred`, `truth` | `[N, 4]` | Pressure followed by the three body-force wall-shear components |
| `coords` | `[N, 3]` | Surface cell centroids in metres |
| `normals` | `[N, 3]` | Unit surface normals pointing into the body |
| `area` | `[N]` | Cell areas in square metres |
| `part_id` | `[N]` | Integer part IDs from the dataset's label dictionary |
| `a_ref` | scalar | Vehicle frontal area in square metres |
| `mask` | `[N]`, optional | Boolean cell validity mask |

## Units and directions

Set `--units coef` for `Cp, Cf_x, Cf_y, Cf_z`. Set `--units Pa` for gauge pressure
and body-force wall shear in pascals. Use the same pressure reference for the
prediction and the CFD solution. In pascal mode the scorer divides the four field
channels by dynamic pressure. The defaults are 1000 Pa for DrivAerStar and
756.177 Pa for DrivAerML. Use `--q` to set the dynamic pressure explicitly.

The scorer uses `Cp * n + Cf` for the dimensionless traction acting on the body.
The coordinate axes are x for drag, y for side force, and z for lift. DrivAerML
stores the reference shear field `wallShearStressMeanTrim` with the fluid-side sign.
For coefficient inputs, use `CpMeanTrim` for pressure and
`-wallShearStressMeanTrim / q` for the reference `Cf`.

The label dictionaries and region definitions are in the packaged
[DrivAerStar](../src/aeropartbench/configs/star.yaml) and
[DrivAerML](../src/aeropartbench/configs/ml.yaml) configurations.

## Cell validity

The scorer excludes cells with nonpositive or nonfinite area and cells with
nonfinite geometry. The optional mask can exclude additional cells such as
padding. Every remaining cell must have a unit normal, a recognized part label
and finite field values. The part regions must cover each remaining cell once.

A relative error is undefined when its reference energy is zero. The Python API
returns NaN and the CLI writes JSON `null` in that case. Empty regions have
undefined field norms and contribute zero to integrated force.
