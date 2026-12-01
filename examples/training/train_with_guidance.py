"""Compare three continuation objectives on synthetic surface fields using a CPU."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch import nn

from cfd_regional import component_masks, score_case
from cfd_regional.training import regional_pressure_loss


def make_surface():
    n_cells = 32
    coords = np.zeros((n_cells, 3))
    coords[:, 0] = np.linspace(0, 1, n_cells)
    normals = np.zeros_like(coords)
    normals[:, 0] = 1
    part_id = np.array([3] * 24 + [1] * 4 + [2] * 4)
    area = np.where(part_id == 3, 0.05, 0.0125).astype(np.float32)
    wheel = component_masks(coords, normals, area, part_id, dataset="star")["wheel"]
    return coords, normals, part_id, area, torch.from_numpy(wheel)


def make_cases(n_cases, wheel, generator):
    features = torch.randn(n_cases, len(wheel), 2, generator=generator)
    x, y = features.unbind(dim=-1)
    pressure = 0.6 + 0.15 * x - 0.07 * y + wheel * (0.32 + 0.04 * y)
    true_fields = torch.stack((pressure, 0.02 + 0.003 * x,
                               0.006 - 0.003 * y, 0.003 + 0.001 * x), dim=-1)
    return features, true_fields


def global_field_loss(prediction, target, area):
    def relative_error(channels):
        error = (prediction[..., channels] - target[..., channels]).square()
        reference = target[..., channels].square()
        error_energy = (area[..., None] * error).sum()
        reference_energy = (area[..., None] * reference).sum()
        return torch.sqrt((error_energy + 1e-12) / (reference_energy + 1e-12))

    return relative_error(slice(0, 1)) + relative_error(slice(1, 4))


def fit(model, features, target, area, steps, *, region=None, weight=0.0):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(features)
        loss = global_field_loss(prediction, target, area)
        if region is not None and weight > 0:
            loss = loss + weight * regional_pressure_loss(
                prediction[..., 0], target[..., 0], area, region,
            )
        loss.backward()
        optimizer.step()


def evaluate(model, features, target, coords, normals, area, part_id):
    with torch.no_grad():
        predictions = model(features).numpy()
    scores = [score_case(pred, truth, coords, normals, area, part_id, a_ref=2.0)
              for pred, truth in zip(predictions, target.numpy())]
    return {
        "surface_pressure_rmse": fmean(row["glob.rmse_cp"] for row in scores),
        "wheel_pressure_rmse": fmean(row["roi.wheel.rmse_cp"] for row in scores),
        "wheel_force_mae_n": fmean(row["roi.wheel.absolute_drag_error_N"] for row in scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=160, help="Updates per continuation arm")
    parser.add_argument("--weight", type=float, default=0.25, help="Weight of the additional pressure term")
    parser.add_argument("--output", type=Path, help="Save the synthetic demo's metrics as JSON")
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.weight) or args.weight < 0:
        parser.error("Use positive steps and a finite, nonnegative weight.")

    torch.set_num_threads(1)
    torch.manual_seed(11)
    generator = torch.Generator().manual_seed(11)
    coords, normals, part_id, cell_area, wheel = make_surface()
    train_x, train_y = make_cases(32, wheel, generator)
    test_x, test_y = make_cases(16, wheel, generator)
    area = torch.from_numpy(cell_area).expand(train_y.shape[:2])
    wheel_region = wheel.expand_as(area)

    initial = nn.Linear(2, 4)
    fit(initial, train_x, train_y, area, steps=260)
    arms = (
        ("Ordinary", None),
        ("Whole-surface pressure", torch.ones_like(wheel_region)),
        ("Wheel guidance", wheel_region),
    )
    results = {}
    print("Synthetic training demo on held-out cases")
    print(f"{'Training arm':<25} {'Surface Cp RMSE':>16} {'Wheel Cp RMSE':>16} {'Wheel force MAE (N)':>21}")
    for name, region in arms:
        model = deepcopy(initial)
        fit(model, train_x, train_y, area, args.steps, region=region, weight=args.weight)
        values = evaluate(model, test_x, test_y, coords, normals, cell_area, part_id)
        results[name] = values
        print(f"{name:<25} {values['surface_pressure_rmse']:16.5f} "
              f"{values['wheel_pressure_rmse']:16.5f} {values['wheel_force_mae_n']:21.3f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"dataset": "synthetic", "steps": args.steps, "weight": args.weight, "metrics": results}
        args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
