"""Score four synthetic CFD surface cells on CPU with Python 3.10 or later.

From the directory containing pyproject.toml, install with:
    python -m pip install .

Run this file to score the example and check G=20, B=100 and W=300 drag counts.
Pass --write-npz example.npz to also save the input for the command-line scorer:
    cfd-regional example.npz --dataset star --units coef --output scores.json
"""
import argparse
from pathlib import Path

import numpy as np

from cfd_regional import score_case


def example():
    truth = np.array([[1., 0., .01, 0.]] * 4)
    pred = truth.copy()
    pred[:, 0] += [.2, -.08, .12, -.2]
    return dict(pred=pred, truth=truth,
                coords=np.array([[0., -.5, .2], [1., .5, .2], [.4, 0., .7], [.8, 0., .9]]),
                normals=np.array([[1., 0., 0.]] * 4), area=np.ones(4),
                part_id=np.array([1, 2, 3, 3]), a_ref=np.array(2.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-npz", type=Path)
    args = parser.parse_args()
    arrays = example()
    rec = score_case(**arrays, dataset="star", units="coef")
    for key, expected in (("G", 20.), ("B", 100.), ("W", 300.)):
        np.testing.assert_allclose(rec[f"force.{key}_counts"], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rec["glob.rmse_cp"], np.sqrt(.0252), rtol=1e-12)
    if args.write_npz:
        args.write_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.write_npz, **arrays)
    print("Synthetic example passed: pressure RMSE=sqrt(0.0252); G=20, B=100, W=300 counts.")


if __name__ == "__main__":
    main()
