"""A four-cell example with known global, regional and cellwise drag errors."""

import numpy as np

from .api import score_case


def example():
    truth = np.array([[1., 0., .01, 0.]] * 4)
    pred = truth.copy()
    pred[:, 0] += [.2, -.08, .12, -.2]
    return dict(pred=pred, truth=truth,
                coords=np.array([[0., -.5, .2], [1., .5, .2], [.4, 0., .7], [.8, 0., .9]]),
                normals=np.array([[1., 0., 0.]] * 4), area=np.ones(4),
                part_id=np.array([1, 2, 3, 3]), a_ref=np.array(2.))


def run():
    arrays = example()
    rec = score_case(**arrays, dataset="star", units="coef")
    for key, expected in (("G", 20.), ("B", 100.), ("W", 300.)):
        np.testing.assert_allclose(rec[f"force.{key}_counts"], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rec["glob.rmse_cp"], np.sqrt(.0252), rtol=1e-12)
    print("Synthetic example passed: pressure RMSE=sqrt(0.0252); G=20, B=100, W=300 counts.")
    return arrays
