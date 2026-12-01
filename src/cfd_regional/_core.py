"""Numerical core extracted from the paper's validated v0.3 scorer."""
import numpy as np
from .regions import CaseGeometry, build_masks, load_config, primary_rois
SCORER_VERSION = "0.3.1"
Q_DEFAULT = 1000.0
COUNT = 1000.0
TOPK = (0.01, 0.05, 0.10, 0.20)
E_X, E_Y, E_Z = np.eye(3)
FORCE_NAMES = ("Cd", "Cd_p", "Cd_f", "Cl", "Cl_p", "Cl_f", "Cs", "Cs_p", "Cs_f")


def _wrel(err2, ref2, w):
    """sqrt(sum w err2 / sum w ref2); nan when the denominator vanishes."""
    keep = w > 0
    (err2, ref2, w) = (err2[keep], ref2[keep], w[keep])
    den = float((w * ref2).sum())
    return float(np.sqrt((w * err2).sum() / den)) if den > 0 else float('nan')

def _wrmse(err2, w):
    keep = w > 0
    (err2, w) = (err2[keep], w[keep])
    ws = float(w.sum())
    return float(np.sqrt((w * err2).sum() / ws)) if ws > 0 else float('nan')

def _wrel1(err_abs, ref_abs, w):
    """相对 L1：sum w|e| / sum w|true|。`_wrel` 的 L1 对应物。

    Per case RMSE = relative L2 * truth RMS. Truth RMS varies across cases;
    averages across a fixed cohort need not have identical model rankings.
    """
    keep = w > 0
    (err_abs, ref_abs, w) = (err_abs[keep], ref_abs[keep], w[keep])
    den = float((w * ref_abs).sum())
    return float((w * err_abs).sum() / den) if den > 0 else float('nan')

def _wpct(err_abs, w, q):
    """面积加权的 q 分位（把权重当重复次数做加权分位）。"""
    keep = w > 0
    (err_abs, w) = (err_abs[keep], w[keep])
    ws = float(w.sum())
    if ws <= 0:
        return float('nan')
    o = np.argsort(err_abs)
    c = np.cumsum(w[o]) / ws
    i = int(np.searchsorted(c, q))
    return float(err_abs[o[min(i, err_abs.size - 1)]])

def _wmean(v, w):
    keep = w > 0
    (v, w) = (v[keep], w[keep])
    ws = float(w.sum())
    return float((w * v).sum() / ws) if ws > 0 else float('nan')

def rel_l2_flat(a, b):
    """The baseline's TestLoss.rel: ||a - b|| / ||b|| on the flattened array."""
    den = float(np.linalg.norm(b.ravel()))
    return float(np.linalg.norm((a - b).ravel()) / den) if den > 0 else float('nan')

def force_coefficients(cp, cf, normals, area, w, a_ref):
    """Cd/Cl/Cs with pressure/friction split from a dimensionless field.

    F/q = sum w (Cp n + Cf) A ; C = (F/q) / A_ref.  `w` is the valid-cell weight (0/1).
    """
    keep = (w > 0) & (area > 0) & np.isfinite(area)
    (cp, cf, normals, area, w) = (x[keep] for x in (cp, cf, normals, area, w))
    wa = (w * area)[:, None]
    fp = (cp[:, None] * normals * wa).sum(0) / a_ref
    ff = (cf * wa).sum(0) / a_ref
    f = fp + ff
    return {'Cd': f[0], 'Cd_p': fp[0], 'Cd_f': ff[0], 'Cl': f[2], 'Cl_p': fp[2], 'Cl_f': ff[2], 'Cs': f[1], 'Cs_p': fp[1], 'Cs_f': ff[1]}

def traction(cp, cf, normals):
    """Dimensionless surface traction t = Cp n + Cf, [N, 3]."""
    return cp[:, None] * normals + cf

def evaluate_case(pred, true, coords, normals, area, part_id, a_ref, *, mask=None, cfg=None, units='Pa', q=Q_DEFAULT, source='auto', wheel_centers=None, cd_head=None, cl_head=None, cs_head=None, topk=TOPK, include_extended=True):
    """Per-vehicle field and force scorecard on a part-labelled surface."""
    cfg = cfg or load_config()
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if pred.shape != true.shape or pred.ndim != 2 or pred.shape[1] != 4:
        raise ValueError(f'pred/true must be [N, 4]; got {pred.shape} / {true.shape}')
    if units not in ('Pa', 'coef'):
        raise ValueError('units must be Pa or coef')
    if not np.isfinite(q) or q <= 0 or (not np.isfinite(a_ref)) or (a_ref <= 0):
        raise ValueError('q and a_ref must be finite and positive')
    (coords, normals, area) = (np.asarray(x, dtype=np.float64) for x in (coords, normals, area))
    size = len(pred)
    for (name, arr, shape) in (('coords', coords, (size, 3)), ('normals', normals, (size, 3)), ('area', area, (size,))):
        if arr.shape != shape:
            raise ValueError(f'{name} must have shape {shape}, got {arr.shape}')
    if part_id is not None and np.asarray(part_id).shape != (size,):
        raise ValueError('part_id must have shape [N]')
    valid = (area > 0) & np.isfinite(area) & np.isfinite(coords).all(1) & np.isfinite(normals).all(1)
    if mask is not None:
        if np.asarray(mask).shape != (size,):
            raise ValueError('mask must have shape [N]')
        valid &= np.asarray(mask, dtype=bool)
    if not valid.any():
        raise ValueError('no valid positive-area cells')
    if not (np.isfinite(pred[valid]).all() and np.isfinite(true[valid]).all()):
        raise ValueError('nonfinite field on valid cells')
    if part_id is None and source == 'auto':
        source = 'rule'
    geo = CaseGeometry(coords, normals, area, part_id=part_id, wheel_centers=wheel_centers, valid=valid)
    physical_pred = np.where(valid[:, None], pred, 0.0)
    physical_true = np.where(valid[:, None], true, 0.0)
    scale = 1.0 / q if units == 'Pa' else 1.0
    (cp_t, cf_t) = (physical_true[:, 0] * scale, physical_true[:, 1:] * scale)
    (cp_p, cf_p) = (physical_pred[:, 0] * scale, physical_pred[:, 1:] * scale)
    n = np.where(valid[:, None], geo.normals, 0.0)
    A = np.where(valid, geo.area, 0.0)
    w = valid.astype(np.float64)
    wA = A
    a_valid = float(wA.sum())
    rec = {'n_cells': int(len(A)), 'n_valid': int(geo.valid.sum()), 'wetted_area': a_valid, 'scorer_version': SCORER_VERSION, 'input_units': units, 'q_pa': float(q), 'A_ref': float(a_ref), 'roi_source': 'rule' if source == 'rule' else 'part'}
    e2_cp = (cp_p - cp_t) ** 2
    e2_cf = ((cf_p - cf_t) ** 2).sum(1)
    r2_cp = cp_t ** 2
    r2_cf = (cf_t ** 2).sum(1)
    rec['glob.E_cp'] = _wrel(e2_cp, r2_cp, wA)
    rec['glob.E_cf'] = _wrel(e2_cf, r2_cf, wA)
    rec['glob.rmse_cp'] = _wrmse(e2_cp, wA)
    rec['glob.rmse_cf'] = _wrmse(e2_cf, wA)
    rec['glob.rmse_p_pa'] = rec['glob.rmse_cp'] * q
    rec['glob.rmse_tau_pa'] = rec['glob.rmse_cf'] * q
    abs_e_cp = np.abs(physical_pred[:, 0] - physical_true[:, 0])
    abs_e_cf = np.linalg.norm(physical_pred[:, 1:] - physical_true[:, 1:], axis=1)
    rec['glob.relL1_cp'] = _wrel1(abs_e_cp, np.abs(physical_true[:, 0]), wA)
    rec['glob.p95_cp'] = _wpct(abs_e_cp, wA, 0.95)
    rec['glob.linf_cp'] = float(abs_e_cp[valid].max())
    rec['glob.relL1_cf'] = _wrel1(abs_e_cf, np.linalg.norm(physical_true[:, 1:], axis=1), wA)
    rec['glob.p95_cf'] = _wpct(abs_e_cf, wA, 0.95)
    fin = np.isfinite(pred).all(1) & np.isfinite(true).all(1)
    (pp, tt) = (pred[fin], true[fin])
    rec['legacy.rel_l2_flat'] = rel_l2_flat(pp, tt)
    rec['legacy.rel_l2_p'] = rel_l2_flat(pp[:, 0], tt[:, 0])
    rec['legacy.rel_l2_wss'] = rel_l2_flat(pp[:, 1:], tt[:, 1:])
    fin_area = fin & (area > 0)
    finv = fin & valid
    (qq, ss) = (pred[finv], true[finv])
    rec['legacy.rel_l2_flat_masked'] = rel_l2_flat(qq, ss)
    rec['legacy.rel_l2_p_masked'] = rel_l2_flat(qq[:, 0], ss[:, 0])
    rec['legacy.rel_l2_wss_masked'] = rel_l2_flat(qq[:, 1:], ss[:, 1:])
    rec['legacy.zero_area_share'] = float(1.0 - fin_area.sum() / fin.sum()) if fin.sum() else float('nan')
    ft = force_coefficients(cp_t, cf_t, n, A, w, a_ref)
    fp_ = force_coefficients(cp_p, cf_p, n, A, w, a_ref)
    for k in FORCE_NAMES:
        rec[f'force.{k}_true'] = float(ft[k])
        rec[f'force.{k}_pred'] = float(fp_[k])
        rec[f'force.d{k}_counts'] = float((fp_[k] - ft[k]) * COUNT)
    rec['force.rel_dCd'] = float((fp_['Cd'] - ft['Cd']) / ft['Cd']) if ft['Cd'] else float('nan')
    names = list(cfg['rois']) if include_extended else primary_rois(cfg)
    masks = build_masks(geo, cfg, source=source, include_variants=True, include_subregions=True, names=names, skip_unavailable=True)
    t_t = traction(cp_t, cf_t, n)
    t_p = traction(cp_p, cf_p, n)
    dt = t_p - t_t
    (dfx, dfz) = (dt @ E_X, dt @ E_Z)
    fx_t = t_t @ E_X
    prim = [r for r in primary_rois(cfg) if r in masks]
    for (name, m) in masks.items():
        wR = wA * m
        aR = float(wR.sum())
        key = f'roi.{name}'
        rec[f'{key}.area_frac'] = aR / a_valid if a_valid else float('nan')
        rec[f'{key}.n_cells'] = int((m & geo.valid).sum())
        rec[f'{key}.E_cp'] = _wrel(e2_cp, r2_cp, wR)
        rec[f'{key}.E_cf'] = _wrel(e2_cf, r2_cf, wR)
        rec[f'{key}.rmse_cp'] = _wrmse(e2_cp, wR)
        rec[f'{key}.rmse_cf'] = _wrmse(e2_cf, wR)
        rec[f'{key}.den_cp'] = np.sqrt(_wmean(r2_cp, wR))
        rec[f'{key}.den_cf'] = np.sqrt(_wmean(r2_cf, wR))
        rec[f'{key}.E_force_x_counts'] = float((wR * np.abs(dfx)).sum() / a_ref * COUNT)
        rec[f'{key}.dCd_counts'] = float((wR * dfx).sum() / a_ref * COUNT)
        rec[f'{key}.E_force_z_counts'] = float((wR * np.abs(dfz)).sum() / a_ref * COUNT)
        rec[f'{key}.dCl_counts'] = float((wR * dfz).sum() / a_ref * COUNT)
        rec[f'{key}.Cd_true'] = float((wR * fx_t).sum() / a_ref)
        rec[f'{key}.Cd_share_true'] = rec[f'{key}.Cd_true'] / ft['Cd'] if ft['Cd'] else float('nan')
    for metric in ('E_cp', 'E_cf', 'rmse_cp', 'rmse_cf', 'E_force_x_counts'):
        vals = {r: rec[f'roi.{r}.{metric}'] for r in prim}
        vals = {k: v for (k, v) in vals.items() if np.isfinite(v)}
        if vals:
            worst = max(vals, key=vals.get)
            rec[f'worst.{metric}'] = vals[worst]
            rec[f'worst.{metric}_roi'] = worst
        else:
            rec[f'worst.{metric}'] = float('nan')
            rec[f'worst.{metric}_roi'] = ''
    top = [k for k in masks if '.' not in k]
    rec['roi.sum_dCd_counts'] = float(sum((rec[f'roi.{k}.dCd_counts'] for k in top)))
    rec['roi.sum_E_force_x_counts'] = float(sum((rec[f'roi.{k}.E_force_x_counts'] for k in top)))
    union = np.zeros(len(A), dtype=bool)
    for k in top:
        union |= masks[k]
    rec['roi.coverage'] = float(wA[union].sum() / a_valid) if a_valid else float('nan')
    return rec
