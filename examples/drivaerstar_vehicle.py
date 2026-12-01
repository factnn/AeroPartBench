"""Map sampled predictions to one DrivAerStar CFD surface for scoring."""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy

from cfd_regional.api import dataset_config


FIELDS = ("Pressure", "WallShearStressi", "WallShearStressj", "WallShearStressk")
NEIGHBORS = 5


def project(sample_xyz, sample_coef, target_xyz):
    """Interpolate coefficients from the five nearest samples in bounded batches."""
    tree = cKDTree(sample_xyz)
    result = np.empty((len(target_xyz), 4), dtype=np.float32)
    for start in range(0, len(target_xyz), 65536):
        query = target_xyz[start:start + 65536]
        distance, index = tree.query(query, k=NEIGHBORS)
        weight = 1 / (distance + 1e-8)
        weight /= weight.sum(axis=1, keepdims=True)
        values = (weight[:, :, None] * sample_coef[index]).sum(axis=1)
        coincident = distance[:, 0] <= 1e-12
        values[coincident] = sample_coef[index[coincident, 0]]
        result[start:start + len(query)] = values
    return result


def prepare(mesh_path, samples_path):
    mesh = pv.read(mesh_path)
    if not isinstance(mesh, pv.PolyData) or mesh.n_cells == 0:
        raise ValueError("Expected a nonempty polygonal VTK surface.")
    polygons = mesh.GetPolys()
    offsets = vtk_to_numpy(polygons.GetOffsetsArray())
    if len(offsets) != mesh.n_cells + 1:
        raise ValueError("The mesh must consist of polygon cells only.")
    vertices = vtk_to_numpy(polygons.GetConnectivityArray())
    centers = np.add.reduceat(mesh.points.astype(np.float64)[vertices], offsets[:-1], axis=0)
    centers /= np.diff(offsets)[:, None]
    # Use VTK query centers for projection and vertex means for the region rules.
    query_xyz = mesh.cell_centers().points.astype(np.float32)
    cells = mesh.cell_data
    area, normals = np.asarray(cells["Area"]), np.asarray(cells["Normals"])
    truth_pa = np.column_stack([cells[field] for field in FIELDS])
    valid = ((area > 0) & np.isfinite(area) & np.isfinite(query_xyz).all(axis=1)
             & np.isfinite(centers).all(axis=1) & np.isfinite(normals).all(axis=1))

    with np.load(samples_path, allow_pickle=False) as samples:
        index = samples["sample_index"]
        coef = samples["sample_coef"]
        labels = samples["part_id"]
        a_ref = float(samples["frontal_area_m2"].item())

    if index.ndim != 1 or index.dtype.kind not in "iu" or len(index) < NEIGHBORS:
        raise ValueError("sample_index must be a one-dimensional array of at least five integers.")
    if (np.any(index < 0) or np.any(index >= mesh.n_cells)
            or len(np.unique(index)) != len(index) or not valid[index].all()):
        raise ValueError("Sample indices must identify distinct valid cells in the mesh.")
    if coef.shape != (len(index), 4) or not np.isfinite(coef).all():
        raise ValueError("sample_coef must have four finite coefficients per sample.")
    if labels.shape != area.shape or not np.isfinite(a_ref) or a_ref <= 0:
        raise ValueError("Provide one part ID per cell and a positive frontal area.")

    q = dataset_config("star")["reference"]["q"]
    pred_pa = np.zeros_like(truth_pa)
    pred_pa[valid] = project(query_xyz[index], coef, query_xyz[valid]) * q
    return dict(pred=pred_pa, truth=truth_pa, coords=centers, normals=normals,
                area=area, part_id=labels, a_ref=np.array(a_ref), mask=valid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, type=Path, help="Original surface VTK")
    parser.add_argument("--samples", required=True, type=Path, help="Sample predictions and part labels NPZ")
    parser.add_argument("--output", required=True, type=Path, help="Aligned scoring NPZ")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    arrays = prepare(args.mesh, args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"Prepared {arrays['mask'].sum():,} valid cells in {args.output}")


if __name__ == "__main__":
    main()
