"""Paired, body-style-stratified vehicle bootstrap used in the paper."""
import numpy as np


def paired_group_bootstrap(values, styles, reps=10000, seed=20261105):
    """Return cohort means for shared resamples of [vehicle, arm, outcome].

    Sampling preserves each style's observed case count. The same vehicle draws
    are used for every arm and outcome. These intervals describe vehicle
    variation conditional on trained models, not training-seed uncertainty.
    """
    values = np.asarray(values, dtype=float)
    styles = np.asarray(styles)
    if (values.ndim != 3 or styles.shape != (len(values),) or not len(values)
            or not np.isfinite(values).all() or reps < 1):
        raise ValueError("invalid paired bootstrap input")
    rng = np.random.default_rng(seed)
    n, groups, metrics = values.shape
    flat = values.reshape(n, groups * metrics)
    out = np.empty((reps, groups, metrics), dtype=float)
    for begin in range(0, reps, 256):
        size = min(256, reps - begin)
        counts = np.zeros((size, n), dtype=float)
        for style in sorted(set(styles.tolist())):
            idx = np.flatnonzero(styles == style)
            counts[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=size)
        out[begin:begin + size] = (counts @ flat / n).reshape(size, groups, metrics)
    return out


def contrast(values, boot, left, right, metric, alpha=.05, ratio_interval=False):
    """Mean changes and paired percentile intervals for one outcome.

    With ratio_interval, bootstrap the ratio of arm means. Otherwise bootstrap
    their difference; displayed percentages divide the difference interval by
    the observed control mean. These are distinct interval rules.
    """
    lv, rv = values[:, left, metric], values[:, right, metric]
    lm, rm = float(lv.mean()), float(rv.mean())
    if rm <= 0 or not 0 < alpha < 1:
        raise ValueError("nonpositive reference mean or invalid interval level")
    delta = boot[:, left, metric] - boot[:, right, metric]
    if ratio_interval:
        if np.any(boot[:, right, metric] <= 0):
            raise ValueError("nonpositive bootstrap denominator")
        delta = 100 * (boot[:, left, metric] / boot[:, right, metric] - 1)
    lo, hi = np.quantile(delta, [alpha / 2, 1 - alpha / 2])
    result = dict(left_mean=lm, right_mean=rm, difference=lm - rm,
                  change_percent=100 * (lm / rm - 1), interval_alpha=alpha,
                  fraction_cases_lower=float(np.mean(lv < rv)))
    if ratio_interval:
        result.update(ci_low_percent=float(lo), ci_high_percent=float(hi))
    else:
        result.update(ci_low=float(lo), ci_high=float(hi),
                      ci_low_percent=float(100 * lo / rm), ci_high_percent=float(100 * hi / rm))
    return result
