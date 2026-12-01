"""Portable NPZ-to-JSON scoring; no dataset-specific filesystem assumptions."""
import argparse
import json
from pathlib import Path

import numpy as np

from .api import score_case


def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with pred, truth, coords, normals, area, part_id, a_ref")
    parser.add_argument("--dataset", choices=("star", "ml"), required=True)
    parser.add_argument("--units", choices=("coef", "Pa"), required=True)
    parser.add_argument("--q", type=float, default=None, help="Dynamic pressure in Pa; defaults to dataset value")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        required = ("pred", "truth", "coords", "normals", "area", "part_id", "a_ref")
        if set(required) - set(data.files):
            parser.error("input is missing one or more required arrays")
        if np.asarray(data["a_ref"]).size != 1:
            parser.error("a_ref must be a scalar")
        rec = score_case(*(data[k] for k in required[:-1]), float(data["a_ref"].item()),
                         dataset=args.dataset, units=args.units, q=args.q,
                         mask=data["mask"] if "mask" in data else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_ready(rec), indent=2, allow_nan=False) + "\n")
    print(f"Scored {rec['n_valid']} valid cells; G/B/W = "
          f"{rec['force.G_counts']:.6g}/{rec['force.B_counts']:.6g}/{rec['force.W_counts']:.6g} counts")


if __name__ == "__main__":
    main()
