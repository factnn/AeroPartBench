"""Part-label regions with the paper's original mask arithmetic."""
from pathlib import Path
import numpy as np
import yaml

def load_config(path=None):
    path = Path(path) if path is not None else Path(__file__).parent / "configs/star.yaml"
    return yaml.safe_load(path.read_text())


class CaseGeometry:
    """Per-cell geometry of one case, plus the normalised coordinates the rules use.

    `part_id` may be None; then only rule-based ROIs can be built. Normals point into
    the body (data inventory: stagnation cells have n_x > 0), which is what the sign
    conventions in the config assume.
    """

    def __init__(self, centroids, normals, area, part_id=None, valid=None, wheel_centers=None):
        self.centroids = np.asarray(centroids, dtype=np.float64)
        self.normals = np.asarray(normals, dtype=np.float64)
        self.area = np.asarray(area, dtype=np.float64)
        self.part_id = None if part_id is None else np.asarray(part_id)
        self.n_cells = len(self.area)
        if valid is None:
            valid = (self.area > 0) & np.isfinite(self.area) & np.isfinite(self.centroids).all(1) & np.isfinite(self.normals).all(1)
        self.valid = np.asarray(valid, dtype=bool)
        self.wheel_centers = wheel_centers
        c = self.centroids[self.valid]
        (self.bbox_min, self.bbox_max) = (c.min(0), c.max(0))
        span = np.where(self.bbox_max - self.bbox_min > 0, self.bbox_max - self.bbox_min, 1.0)
        self.norm_coords = (self.centroids - self.bbox_min) / span

    @property
    def x_n(self):
        return self.norm_coords[:, 0]

    @property
    def z_n(self):
        return self.norm_coords[:, 2]

    @property
    def length(self):
        return float(self.bbox_max[0] - self.bbox_min[0])

def _geometric_require(geo, spec):
    """Apply the geometric conditions of a `part.require` or `rule` block."""
    m = np.ones(geo.n_cells, dtype=bool)
    if spec is None:
        return m
    if 'x_n_min' in spec:
        m &= geo.x_n >= spec['x_n_min']
    if 'x_n_max' in spec:
        m &= geo.x_n <= spec['x_n_max']
    if 'z_n_min' in spec:
        m &= geo.z_n >= spec['z_n_min']
    if 'z_n_max' in spec:
        m &= geo.z_n <= spec['z_n_max']
    if 'n_x_min' in spec:
        m &= geo.normals[:, 0] >= spec['n_x_min']
    if 'n_x_max' in spec:
        m &= geo.normals[:, 0] <= spec['n_x_max']
    if 'n_z_min' in spec:
        m &= geo.normals[:, 2] >= spec['n_z_min']
    if 'n_z_max' in spec:
        m &= geo.normals[:, 2] <= spec['n_z_max']
    if spec.get('exclude_wheel_spheres'):
        m &= ~_near_wheel_centers(geo, spec)
    elif 'wheel_center_radius' in spec:
        m &= _near_wheel_centers(geo, spec)
    return m

def detect_wheel_centers(geo, z_frac_max=0.45, y_band_min=0.3, min_cells_per_cluster=50):
    """The four axle centres, inferred from the mesh.

    The 20 LHS CAD parameters carry no axle positions, so the rule fallback has to
    find them itself: the low outboard cells are almost all tyre, so split them by
    side and by front/rear of the mid-x plane and take the median of each cluster.
    Returns an (n, 3) array with n <= 4 -- fewer if a cluster is too small to trust.
    """
    (z0, z1) = (geo.bbox_min[2], geo.bbox_max[2])
    y_c = 0.5 * (geo.bbox_max[1] + geo.bbox_min[1])
    x_mid = 0.5 * (geo.bbox_max[0] + geo.bbox_min[0])
    seed = geo.valid & (geo.centroids[:, 2] <= z0 + z_frac_max * (z1 - z0)) & (np.abs(geo.norm_coords[:, 1] - 0.5) >= y_band_min)
    centers = []
    for sign in (+1, -1):
        side = geo.centroids[seed & (np.sign(geo.centroids[:, 1] - y_c) == sign)]
        if len(side) < min_cells_per_cluster:
            continue
        for group in (side[:, 0] < x_mid, side[:, 0] >= x_mid):
            if group.sum() < min_cells_per_cluster:
                continue
            pts = side[group]
            centers.append([np.median(pts[:, 0]), np.median(pts[:, 1]), z0 + 0.5 * (pts[:, 2].max() - z0)])
    return np.asarray(centers, dtype=np.float64).reshape(-1, 3)

def _near_wheel_centers(geo, spec):
    """Cells within `wheel_center_radius` of any wheel centre."""
    wc = geo.wheel_centers
    if wc is None:
        wc = detect_wheel_centers(geo, **spec.get('wheel_center_detect') or {})
    near = np.zeros(geo.n_cells, dtype=bool)
    for c in np.asarray(wc, dtype=np.float64).reshape(-1, 3):
        near |= np.linalg.norm(geo.centroids - c, axis=1) <= spec['wheel_center_radius']
    return near

def build_mask(geo, cfg, name, source='auto', _stack=()):
    """One ROI mask. `source`: 'part', 'rule' or 'auto' (part if labels are present)."""
    if name in _stack:
        raise ValueError(f"circular ROI reference: {' -> '.join(_stack + (name,))}")
    spec = cfg['rois'][name]
    ids = cfg['part_labels']['ids']
    use_part = spec.get('part') is not None and (source == 'part' or (source == 'auto' and geo.part_id is not None))
    if source == 'part' and geo.part_id is None:
        raise ValueError(f'ROI {name!r} asked for part labels but none were given')
    if use_part:
        want = [ids[p] for p in spec['part']['include']]
        m = np.isin(geo.part_id, want)
        m &= _geometric_require(geo, spec['part'].get('require'))
        for other in spec['part'].get('exclude_roi', []):
            m &= ~build_mask(geo, cfg, other, source=source, _stack=_stack + (name,))
    else:
        rule = spec.get('rule')
        if rule is None:
            raise ValueError(f'ROI {name!r} has no geometry rule (labels required)')
        m = _geometric_require(geo, rule)
    return m & geo.valid

def build_masks(geo, cfg, source='auto', include_variants=True, include_subregions=True, names=None, skip_unavailable=False):
    """Every ROI in the config, plus declared variants / subregions.

    Variants are named `<roi>.<variant>` (e.g. `rear_base.rear15`), subregions
    `<roi>.<sub>`. ROIs are allowed to overlap; `overlap_matrix` quantifies it.

    `names` restricts the set. With `skip_unavailable`, an ROI that cannot be built
    from `source` (an extended ROI has no geometry rule) is left out instead of
    raising -- what a caller wants when it asks for `source='rule'` on purpose.
    """
    out = {}
    for (name, spec) in cfg['rois'].items():
        if names is not None and name not in names:
            continue
        if skip_unavailable and source == 'rule' and (spec.get('rule') is None):
            continue
        out[name] = build_mask(geo, cfg, name, source=source)
        if include_variants:
            for (vname, vspec) in (spec.get('variants') or {}).items():
                base = np.isin(geo.part_id, [cfg['part_labels']['ids'][p] for p in spec['part']['include']]) if spec.get('part') and geo.part_id is not None else np.ones(geo.n_cells, dtype=bool)
                out[f'{name}.{vname}'] = base & _geometric_require(geo, vspec) & geo.valid
        if include_subregions:
            for (sname, sspec) in (spec.get('subregions') or {}).items():
                if geo.part_id is None or source == 'rule':
                    continue
                sub = np.isin(geo.part_id, [cfg['part_labels']['ids'][p] for p in sspec['part']['include']])
                sub &= _geometric_require(geo, sspec['part'].get('require'))
                out[f'{name}.{sname}'] = sub & geo.valid
    return out

def primary_rois(cfg):
    return [k for (k, v) in cfg['rois'].items() if v.get('role') == 'primary']
