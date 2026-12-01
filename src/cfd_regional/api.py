"""Public array interface; physical arithmetic reuses the paper's scorer."""
from pathlib import Path

import numpy as np

from . import _core
from .regions import CaseGeometry, build_masks, load_config

DATASETS = {"star": "star.yaml", "ml": "ml.yaml"}


def dataset_config(dataset):
    if dataset not in DATASETS:
        raise ValueError("dataset must be 'star' or 'ml'")
    return load_config(Path(__file__).parent / "configs" / DATASETS[dataset])


def _component_masks(coords, normals, area, part_id, cfg, mask):
    coords, normals, area = (np.asarray(x, dtype=np.float64)
                             for x in (coords, normals, area))
    if area.ndim != 1 or coords.shape != (len(area), 3) or normals.shape != coords.shape:
        raise ValueError("area must be [N]; coords and normals must be [N,3]")
    valid = ((area > 0) & np.isfinite(area) & np.isfinite(coords).all(1)
             & np.isfinite(normals).all(1))
    if mask is not None:
        if np.asarray(mask).shape != area.shape:
            raise ValueError("mask must have shape [N]")
        valid &= np.asarray(mask, dtype=bool)
    if not valid.any():
        raise ValueError("no valid positive-area cells")
    labels = np.asarray(part_id)
    if labels.shape != area.shape:
        raise ValueError("part_id must have shape [N]")
    if not np.isin(labels[valid], list(cfg["part_labels"]["ids"].values())).all():
        raise ValueError("part_id contains unknown labels on valid cells")
    if not np.allclose(np.linalg.norm(normals[valid], axis=1), 1., rtol=1e-5, atol=1e-5):
        raise ValueError("normals must be unit vectors on valid cells")
    geo = CaseGeometry(coords, normals, area, part_id=labels, valid=valid)
    masks = build_masks(geo, cfg, source="part", include_variants=False,
                        include_subregions=False)
    memberships = np.stack(list(masks.values())).sum(axis=0)
    if not np.all(memberships[valid] == 1):
        raise ValueError("regions must partition every valid cell exactly once")
    return masks


def component_masks(coords, normals, area, part_id, *, dataset="star", mask=None):
    """Build the scorer's boolean component masks for one vehicle.

    Pass the same surface geometry, cell labels and optional validity mask to
    scoring and to this function. Use the selected component's mask in training.
    """
    return _component_masks(coords, normals, area, part_id, dataset_config(dataset), mask)


def score_case(pred, truth, coords, normals, area, part_id, a_ref, *,
               dataset="star", units="coef", q=None, mask=None):
    """Score one vehicle. Fields are [N,4]: pressure and body-force wall shear.

    Normals must be inward unit vectors. ``part_id`` uses the dataset's supplied
    label dictionary. Use units="coef" for Cp and body-force Cf, or "Pa"
    for gauge pressure and body-force wall shear in pascals.
    Returns per-vehicle metrics; undefined relative errors remain NaN in Python.
    """
    cfg = dataset_config(dataset)
    q = float(cfg["reference"]["q"] if q is None else q)
    _component_masks(coords, normals, area, part_id, cfg, mask)
    rec = _core.evaluate_case(pred, truth, coords, normals, area, part_id, a_ref,
                              mask=mask, cfg=cfg, units=units, q=q, source="part")
    # Explicit names used by the paper; the signed regional terms come from
    # the same traction integration as the global force error.
    g = abs(rec["force.dCd_counts"])
    b = sum(abs(rec[f"roi.{name}.dCd_counts"]) for name in cfg["rois"])
    w = rec["roi.sum_E_force_x_counts"]
    rec.update(dataset=dataset, **{
        "force.G_counts": g, "force.B_counts": b, "force.W_counts": w,
        "force.between_region_cancellation_counts": b - g,
        "force.within_region_cancellation_counts": w - b,
        "force.absolute_drag_error_N": g / _core.COUNT * q * float(a_ref),
    })
    for name in cfg["rois"]:
        glob = rec["glob.rmse_cp"]
        rec[f"roi.{name}.pressure_rmse_ratio"] = (
            rec[f"roi.{name}.rmse_cp"] / glob if glob > 0 else float("nan"))
        rec[f"roi.{name}.absolute_drag_error_N"] = (
            abs(rec[f"roi.{name}.dCd_counts"]) / _core.COUNT * q * float(a_ref))
    return rec


def score_npz(path, *, dataset="star", units="coef", q=None):
    """Score one aligned NPZ file and return the same metrics as ``score_case``."""
    fields = ("pred", "truth", "coords", "normals", "area", "part_id", "a_ref")
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected an NPZ archive.")
    with archive as case:
        missing = [field for field in fields if field not in case.files]
        if missing:
            raise ValueError(f"Missing NPZ arrays: {', '.join(missing)}")
        values = {field: case[field] for field in fields}
        if values["a_ref"].size != 1:
            raise ValueError("a_ref must be a scalar.")
        values["a_ref"] = float(values["a_ref"].item())
        return score_case(**values, dataset=dataset, units=units, q=q, mask=case.get("mask"))


def aggregate(records):
    """Mean and median per-vehicle metrics; never drop undefined values.

    Relative errors may be undefined when the reference field has zero energy.
    The returned finite count makes this explicit; incomplete columns have NaN
    summaries rather than a statistic over a silently reduced cohort.
    Table 1 uses mean scores and the median wheel/global pressure RMSE ratio.
    """
    records = list(records)
    if not records:
        raise ValueError("empty cohort")
    if any(set(row) != set(records[0]) for row in records):
        raise ValueError("all records must have identical metric keys")
    if len({(r["dataset"], r["input_units"], r["scorer_version"]) for r in records}) != 1:
        raise ValueError("aggregate one dataset, unit convention and scorer at a time")
    metrics = {}
    for key, value in records[0].items():
        if isinstance(value, (int, float, np.number)):
            values = np.asarray([row[key] for row in records], dtype=float)
            finite = np.isfinite(values)
            metrics[key] = {"mean": float(values.mean()) if finite.all() else float("nan"),
                            "median": float(np.median(values)) if finite.all() else float("nan"),
                            "n_finite": int(finite.sum())}
    return {"n_cases": len(records), "metrics": metrics}
