"""Declared image bounds and normalization, including genuine zero weights."""
import numpy as np
from scipy.optimize import brentq


def image_bounds(features, regime):
    n = len(features['ids'])
    lo, hi = map(float, regime['clip'])
    rule = regime.get('zero_weight_rule', 'uniform')
    if not 0 <= lo <= 1 <= hi or rule not in {'uniform', 'background_only', 'all_images'}:
        raise ValueError('Invalid image weight bounds/rule')
    lower = np.full(n, lo)
    if rule == 'background_only':
        lower[np.asarray(features['gt']) == 0] = 0.
    elif rule == 'all_images':
        lower[:] = 0.
    return lower, np.full(n, hi)


def bounds_arrays(clip, shape, target):
    lo, hi = (np.broadcast_to(np.asarray(x, float), shape).copy() for x in clip)
    if (not np.isfinite(lo).all() or not np.isfinite(hi).all() or
            (lo < 0).any() or (hi < lo).any() or
            not np.isfinite(target) or target < lo.sum()-1e-9 or target > hi.sum()+1e-9):
        raise ValueError('Infeasible box/sum constraints')
    return lo, hi


def project_box_sum(values, clip, target=None):
    """Euclidean capped-simplex projection; no silent relaxation."""
    v = np.asarray(values, float)
    target = float(len(v) if target is None else target)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError('Invalid projection input')
    lo, hi = bounds_arrays(clip, v.shape, target)
    if not len(v):
        return v.copy()
    if abs(target-lo.sum()) < 1e-12:
        return lo
    if abs(target-hi.sum()) < 1e-12:
        return hi
    tau = brentq(lambda t: float(np.clip(v-t, lo, hi).sum()-target),
                 float(np.min(v-hi))-1., float(np.max(v-lo))+1., xtol=1e-12)
    return np.clip(v-tau, lo, hi)


def box_normalize(raw, clip, target_sum=None):
    """Multiplicative clipping; raw=0 retains only its declared lower mass.

    Insufficient positive raw support raises rather than inventing support.
    This is distinct from the Euclidean projection used by KMM/solver repair.
    """
    raw = np.asarray(raw, float)
    target = float(len(raw) if target_sum is None else target_sum)
    if raw.ndim != 1 or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError('Invalid raw importance weights')
    lo, hi = bounds_arrays(clip, raw.shape, target)
    if not len(raw) or abs(target-lo.sum()) < 1e-12:
        return lo
    positive = raw > 0
    support_max=float(hi[positive].sum()+lo[~positive].sum())
    if support_max < target-1e-9:
        raise ValueError('Insufficient raw support for box/sum normalization')
    if abs(support_max-target)<1e-10:
        return np.where(positive,hi,lo)
    logs = np.full(raw.shape, -np.inf)
    logs[positive] = np.log(raw[positive])
    log_lo = np.full(raw.shape, -np.inf)
    log_lo[lo > 0] = np.log(lo[lo > 0])
    log_hi = np.full(raw.shape, -np.inf)
    log_hi[hi > 0] = np.log(hi[hi > 0])
    def scaled(shift):
        return np.exp(np.clip(logs+shift, log_lo, log_hi))
    shift = brentq(lambda x: float(scaled(x).sum()-target), -2000., 2000., xtol=1e-12)
    return scaled(shift)
