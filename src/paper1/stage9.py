"""Stage 9 Extensions: Ultra-low budgets, zero-label Coreset/Active sampling, AP_small & low-G mitigations,
Ledoit-Wolf shrinkage, IoU/Bias-Variance analysis, and cross-modal RGB/IR adapters.

Strictly preserves zero Eval leakage in all gating, sampling, mitigation, and shrinkage interfaces.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .datasets import subset
from .metrics import group_ess
from .statistics import group_multiplicities

DRONEVEHICLE_TO_COCO = {
    'car': 3,
    'bus': 6,
    'truck': 8,
    'freight_car': 8,
    'feright_car': 8,  # Known typo in official DroneVehicle XML annotations
    'feright car': 8,
    'freight car': 8,
    'van': 3,
}

DRONEVEHICLE_TO_VISDRONE_VEHICLE = {
    'car': 4,
    'van': 4,
    'truck': 6,
    'freight_car': 6,
    'feright_car': 6,
    'feright car': 6,
    'freight car': 6,
    'bus': 9,
}


# ------------------------------------------------------------------ 1. Zero-Label & Stratified Calibration Samplers
def select_cal_indices(
    method: str,
    n_pool: int,
    budget: int,
    seed: int,
    *,
    embeddings: np.ndarray | None = None,
    disagreement_scores: np.ndarray | None = None,
    cal_features: dict | None = None,
) -> np.ndarray:
    """Select `budget` calibration image indices using the specified sampling policy.

    - `random`: uniform random draw without replacement.
    - `visual_coreset`: 0-label deterministic Farthest-First (K-Center) coreset in L2-normalized ResNet18 space.
    - `active_disagree`: 0-label detector box-disagreement score top-K with visual diversity regularization.
    - `ns_stratified`: proportional stratified draw over (count x scale) CalPool strata.
    """
    budget = min(int(budget), int(n_pool))
    rng = np.random.default_rng(int(seed))
    if method == 'random':
        return np.sort(rng.permutation(n_pool)[:budget])

    if method == 'visual_coreset':
        if embeddings is None or len(embeddings) != n_pool:
            raise ValueError('visual_coreset requires aligned embeddings of length n_pool')
        X = np.asarray(embeddings, np.float64)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.maximum(norms, 1e-12)
        first = int(rng.integers(0, n_pool))
        chosen = [first]
        # Cosine distance = 1 - dot(x, y) on unit sphere
        min_d = np.maximum(0.0, 1.0 - X @ X[first])
        min_d[first] = -1.0
        while len(chosen) < budget:
            nxt = int(np.argmax(min_d))
            chosen.append(nxt)
            d_new = np.maximum(0.0, 1.0 - X @ X[nxt])
            min_d = np.minimum(min_d, d_new)
            min_d[chosen] = -1.0
        return np.sort(np.asarray(chosen, dtype=int))

    if method == 'active_disagree':
        if disagreement_scores is None or len(disagreement_scores) != n_pool:
            raise ValueError('active_disagree requires disagreement_scores of length n_pool')
        sc = np.asarray(disagreement_scores, np.float64)
        sc = np.nan_to_num(sc, nan=0.0)
        # Rank-normalize disagreement + optional diversity bonus if embeddings exist
        ranks = np.argsort(np.argsort(sc)) / max(n_pool - 1, 1)
        if embeddings is None:
            noise = rng.uniform(0, 1e-6, size=n_pool)
            return np.sort(np.argsort(-(ranks + noise))[:budget])
        X = np.asarray(embeddings, np.float64)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        chosen = [int(np.argmax(ranks))]
        min_d = np.maximum(0.0, 1.0 - X @ X[chosen[0]])
        min_d[chosen[0]] = -1.0
        while len(chosen) < budget:
            combined = 0.65 * ranks + 0.35 * np.clip(min_d / max(float(min_d.max()), 1e-6), 0.0, 1.0)
            combined[chosen] = -1e9
            nxt = int(np.argmax(combined))
            chosen.append(nxt)
            d_new = np.maximum(0.0, 1.0 - X @ X[nxt])
            min_d = np.minimum(min_d, d_new)
        return np.sort(np.asarray(chosen, dtype=int))

    if method == 'ns_stratified':
        if cal_features is None:
            raise ValueError('ns_stratified requires cal_features')
        J = np.asarray(cal_features['blocks']['GT_joint'], np.float64)
        if len(J) != n_pool:
            raise ValueError('ns_stratified features length mismatch')
        # Dominant cell per image (background images grouped into extra stratum)
        dom = np.where(J.sum(1) > 0, np.argmax(J, axis=1), J.shape[1])
        strata = defaultdict(list)
        for idx, s in enumerate(dom):
            strata[int(s)].append(idx)
        chosen = []
        # Hamilton / largest-remainder allocation
        counts = {s: len(ixs) for s, ixs in strata.items()}
        exact = {s: budget * c / n_pool for s, c in counts.items()}
        alloc = {s: min(counts[s], int(np.floor(val))) for s, val in exact.items()}
        rem = budget - sum(alloc.values())
        if rem > 0:
            order = sorted(exact, key=lambda s: -(exact[s] - alloc[s]))
            for s in order:
                if rem == 0:
                    break
                if alloc[s] < counts[s]:
                    alloc[s] += 1
                    rem -= 1
        for s, ixs in sorted(strata.items()):
            k = alloc[s]
            if k > 0:
                perm = rng.permutation(ixs)[:k]
                chosen.extend(perm.tolist())
        return np.sort(np.asarray(chosen[:budget], dtype=int))

    raise ValueError(f'Unknown calibration sampling method: {method}')


# ------------------------------------------------------------------ 2. AP_small & Low-G Mitigations (Zero Eval Leakage)
def small_stratum_support_diagnostics(source_features: dict, w_j: np.ndarray, small_col_idx: int = 0) -> dict:
    """Compute Source+Cal small-GT group ESS and weighted small-GT share without touching Eval."""
    w = np.asarray(w_j, np.float64)
    S = np.asarray(source_features['blocks']['GT_S'], np.float64)
    small_mass = S[:, int(small_col_idx)]
    groups = source_features['groups']
    gess_small = group_ess(w * small_mass, groups)['group_ESS'] if (w * small_mass).sum() > 0 else 0.0
    gess_small_unw = group_ess(small_mass, groups)['group_ESS'] if small_mass.sum() > 0 else 0.0
    src_tot = float(S.sum())
    w_tot = float((w @ S).sum())
    small_share_unw = float(small_mass.sum() / max(src_tot, 1e-12))
    small_share_w = float((w @ small_mass) / max(w_tot, 1e-12))
    ratio = small_share_w / max(small_share_unw, 1e-12)
    return {
        'small_gess_w': float(gess_small),
        'small_gess_unw': float(gess_small_unw),
        'small_gess_ratio': float(gess_small / max(gess_small_unw, 1e-12)),
        'small_share_w': small_share_w,
        'small_share_unw': small_share_unw,
        'small_share_retention': float(ratio),
    }


def small_stratum_damped_weights(
    source_features: dict,
    w_j: np.ndarray,
    *,
    blend_lam: float = 0.50,
    min_small_gess: float = 180.0,
    min_small_retention: float = 0.35,
    mode: str = 'soft_damp',
) -> tuple[np.ndarray, dict]:
    """Mitigate sparse-small collapse when J severely starves small-GT support (Source+Cal only)."""
    diag = small_stratum_support_diagnostics(source_features, w_j)
    triggered = (diag['small_gess_w'] < float(min_small_gess)) or (
        diag['small_share_retention'] < float(min_small_retention)
    )
    w_unw = np.ones_like(w_j, dtype=np.float64)
    if not triggered:
        return np.asarray(w_j, np.float64).copy(), {**diag, 'small_mitigation_triggered': False, 'effective_lam': 0.0}
    if mode == 'hard_gate':
        w_out = w_unw
        eff_lam = 1.0
    elif mode == 'soft_damp':
        eff_lam = float(np.clip(blend_lam, 0.0, 1.0))
        w_out = (1.0 - eff_lam) * np.asarray(w_j, np.float64) + eff_lam * w_unw
    else:
        raise ValueError(f'Unknown small mitigation mode: {mode}')
    diag_after = small_stratum_support_diagnostics(source_features, w_out)
    return w_out, {
        **diag,
        'small_gess_after': diag_after['small_gess_w'],
        'small_mitigation_triggered': True,
        'effective_lam': eff_lam,
    }


def _ledoit_wolf_diag_shrinkage(boot: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf shrinkage of sample covariance toward scaled identity / diagonal."""
    n_b, p = boot.shape
    X = boot - boot.mean(axis=0, keepdims=True)
    S = (X.T @ X) / max(n_b - 1, 1)
    target = np.diag(np.diag(S))
    diff_sq = float(np.sum((S - target) ** 2))
    if diff_sq <= 1e-12 or n_b <= 2:
        return S, 0.0
    # Estimate sum_k Var(X_ki X_kj) / n_b (oracle diagonal shrinkage numerator)
    num = 0.0
    for b in range(n_b):
        outer = np.outer(X[b], X[b]) - S
        off = outer - np.diag(np.diag(outer))
        num += float(np.sum(off ** 2))
    num /= max(n_b * (n_b - 1), 1)
    delta = float(np.clip(num / diff_sq, 0.0, 1.0))
    return (1.0 - delta) * S + delta * target, delta


def cal_residual_shrinkage_ledoit_wolf(
    cal_packs: dict,
    direct_scores: dict[str, float],
    proxy_scores: dict[str, float],
    cal_indices: np.ndarray,
    cal_groups: np.ndarray,
    panel: list[int],
    seed: int,
    *,
    draws: int = 128,
    minimum_groups: int = 8,
    minimum_valid_draws: int = 15,
    c0: float = 25.0,
    max_ceiling: float = 1.0,
    use_cluster_boot: bool = True,
    area: str = 'all',
) -> tuple[dict[str, float], dict]:
    """Ledoit-Wolf covariance-shrunk adaptive residual shrinkage for low-group regimes (e.g. UAVDT G=11)."""
    from .metrics import weighted_ap

    mids = sorted(direct_scores)
    fallback = dict(proxy_scores)
    groups = np.asarray(cal_groups, str)
    idx = np.asarray(cal_indices, int)
    ng = len(np.unique(groups))
    if ng < int(minimum_groups) or not mids or not all(
        np.isfinite(direct_scores[m]) and np.isfinite(proxy_scores.get(m, np.nan)) for m in mids
    ):
        return fallback, {'status': 'unavailable', 'correction_evaluable': False, 'n_groups': ng, 'lw_delta': np.nan}

    n_pool = len(cal_packs[mids[0]]['image_ids'])
    boot_groups = groups if use_cluster_boot else np.array([f'img_{i}' for i in range(len(idx))], str)
    valid = []
    for mult in group_multiplicities(boot_groups, int(draws), int(seed) + 913):
        w = np.zeros(n_pool, float)
        np.add.at(w, idx, mult)
        vals = [weighted_ap(cal_packs[m], w, area, panel)['ap'] for m in mids]
        if np.isfinite(vals).all():
            valid.append(vals)
    if len(valid) < int(minimum_valid_draws):
        return fallback, {
            'status': 'insufficient_draws',
            'correction_evaluable': False,
            'n_groups': ng,
            'valid_draws': len(valid),
            'lw_delta': np.nan,
        }
    boot = np.asarray(valid, np.float64)
    cov_lw, delta = _ledoit_wolf_diag_shrinkage(boot)
    direct = np.array([direct_scores[m] for m in mids], float)
    proxy = np.array([proxy_scores[m] for m in mids], float)
    residual = direct - proxy
    common = float(residual.mean())
    centered = residual - common
    ones = np.ones(len(mids)) / len(mids)
    common_var = max(float(ones @ cov_lw @ ones), 0.0)
    common_factor = common ** 2 / (common ** 2 + common_var) if common ** 2 + common_var > 1e-12 else 0.0
    proj = np.eye(len(mids)) - np.ones((len(mids), len(mids))) / len(mids)
    contrast_noise = max(float(np.trace(proj @ cov_lw @ proj)), 0.0)
    contrast_energy = float(centered @ centered)
    gamma_max = min(float(max_ceiling), max(0.0, float(ng) / (float(c0) + max(ng, 1))))
    contrast_factor = min(gamma_max, max(0.0, 1.0 - contrast_noise / max(contrast_energy, 1e-12)))
    corrected = np.clip(proxy + common_factor * common + contrast_factor * centered, 0.0, 100.0)
    return dict(zip(mids, map(float, corrected))), {
        'status': 'ok',
        'correction_evaluable': True,
        'n_groups': ng,
        'valid_draws': len(valid),
        'lw_delta': float(delta),
        'gamma_max': float(gamma_max),
        'contrast_shrinkage_factor': float(contrast_factor),
    }


# ------------------------------------------------------------------ 3. Multi-IoU Fast Weighted AP & Bias-Variance Decomposition
def weighted_ap_iou_slice(pack: dict, weights: np.ndarray, panel: list[int], *, area: str = 'all', iou_mode: str = 'all') -> dict:
    """Compute weighted AP across all COCO IoUs (`all`) or specific IoU thresholds (`AP50`, `AP75`) from cached packs."""
    w = np.asarray(weights, float)
    if iou_mode == 'all':
        t_indices = list(range(10))
    elif iou_mode == 'AP50':
        t_indices = [0]
    elif iou_mode == 'AP75':
        t_indices = [5]
    else:
        raise ValueError(f'Unknown iou_mode: {iou_mode}')
    values = []
    for cid in panel:
        base = f'{area}__c{int(cid)}_'
        total_gt = float(pack[base + 'gt'] @ w)
        if total_gt <= 0:
            return {'ap': float('nan'), 'evaluable': False}
        image = pack[base + 'image']
        positive = w[image] > 0
        tp = pack[base + 'tp'][t_indices][:, positive] * w[image[positive]][None, :]
        fp = pack[base + 'fp'][t_indices][:, positive] * w[image[positive]][None, :]
        if not tp.shape[1]:
            ap = 0.0
        else:
            tp = np.cumsum(tp, axis=1)
            fp = np.cumsum(fp, axis=1)
            recall = tp / total_gt
            precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
            precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
            samples = np.zeros((len(t_indices), 101), float)
            for ti in range(len(t_indices)):
                ix = np.searchsorted(recall[ti], np.linspace(0, 1, 101), side='left')
                good = ix < precision.shape[1]
                samples[ti, good] = precision[ti, ix[good]]
            ap = float(samples.mean() * 100.0)
        values.append(ap)
    return {'ap': float(np.mean(values)) if values else float('nan'), 'evaluable': bool(values)}


def decompose_pair_mse(proxy_ap_by_design: list[dict[str, float]], target_ap: dict[str, float]) -> dict:
    """Decompose pairwise AP-gap estimation error into mean(Bias^2), mean(Variance), MSE, RMSE, and MAE."""
    mids = sorted(target_ap)
    pairs = list(combinations(mids, 2))
    delta_true = np.array([target_ap[a] - target_ap[b] for a, b in pairs], dtype=np.float64)
    delta_hat = np.array([[d[a] - d[b] for a, b in pairs] for d in proxy_ap_by_design], dtype=np.float64)
    valid_rows = np.isfinite(delta_hat).all(axis=1)
    if not valid_rows.any():
        return {'n_valid': 0, 'Bias2_mean': np.nan, 'Var_mean': np.nan, 'MSE_mean': np.nan, 'RMSE': np.nan, 'Gap_MAE': np.nan}
    H = delta_hat[valid_rows]
    err = H - delta_true[None, :]
    mean_err = err.mean(axis=0)
    bias2 = float(np.mean(mean_err ** 2))
    var = float(np.mean(np.var(H, axis=0, ddof=1))) if len(H) > 1 else 0.0
    mse = float(np.mean(err ** 2))
    return {
        'n_valid': int(len(H)),
        'Bias2_mean': bias2,
        'Var_mean': var,
        'MSE_mean': mse,
        'RMSE': float(np.sqrt(mse)),
        'Gap_MAE': float(np.mean(np.abs(err))),
    }


# ------------------------------------------------------------------ 4. Cross-Modal RGB/IR Dataset Adapters (LLVIP & DroneVehicle)
def _parse_voc_like_xml(xml_path: Path, class_map: dict[str, int]) -> list[tuple[int, list[float], int]]:
    """Parse standard VOC <bndbox> OR DroneVehicle <polygon> XML annotations into (cid, xywh, ignore)."""
    root = ET.parse(xml_path).getroot()
    out = []
    for obj in root.findall('object'):
        name_el = obj.find('name')
        if name_el is None or name_el.text is None:
            continue
        cname = name_el.text.strip().lower()
        cid = class_map.get(cname)
        if cid is None:
            continue
        diff_el = obj.find('difficult')
        diff = int(float(diff_el.text)) if (diff_el is not None and diff_el.text) else 0
        bb = obj.find('bndbox')
        poly = obj.find('polygon')
        if bb is not None:
            x1 = float(bb.find('xmin').text)
            y1 = float(bb.find('ymin').text)
            x2 = float(bb.find('xmax').text)
            y2 = float(bb.find('ymax').text)
        elif poly is not None:
            xs = [float(poly.find(f'x{k}').text) for k in (1, 2, 3, 4)]
            ys = [float(poly.find(f'y{k}').text) for k in (1, 2, 3, 4)]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        else:
            continue
        w, h = x2 - x1, y2 - y1
        if w > 1.0 and h > 1.0:
            out.append((int(cid), [x1, y1, w, h], int(diff > 0)))
    return out


def build_llvip_crossmodal(
    dataset_root: Path,
    modality: str,
    *,
    cal_images: int = 800,
    eval_images: int = 2000,
    seed: int = 20261211,
) -> dict[str, dict]:
    """Build group-disjoint Cal & Eval datasets for LLVIP `visible` or `infrared` (COCO person id=1)."""
    from PIL import Image
    import hashlib

    base = Path(dataset_root) / 'LLVIP' / 'LLVIP'
    if not (base / 'Annotations').is_dir():
        base = Path(dataset_root) / 'LLVIP'
    ann_dir = base / 'Annotations'
    img_dir = base / modality
    if not ann_dir.is_dir() or not img_dir.is_dir():
        raise FileNotFoundError(f'LLVIP {modality} not ready under {base}')

    imgs_all = sorted(img_dir.rglob('*.jpg'))
    images = []
    annotations = []
    for p in imgs_all:
        xp = ann_dir / f'{p.stem}.xml'
        if not xp.is_file():
            continue
        with Image.open(p) as im:
            w, h = im.size
        iid = len(images) + 1
        # LLVIP filenames start with 2-digit camera/scene ID (e.g., 010001 -> prefix '01');
        # within camera scenes we also group sequential 10-frame chunks for balanced split
        stem_digits = p.stem
        cam = stem_digits[:2]
        seq_chunk = int(stem_digits[2:]) // 20 if stem_digits[2:].isdigit() else 0
        gid = f'llvip_c{cam}_blk{seq_chunk:04d}'
        images.append({
            'id': iid, 'file_name': str(p), 'absolute_image_path': str(p),
            'width': int(w), 'height': int(h), 'group_id': gid, 'ignore_regions': [],
        })
        for cid, xywh, ign in _parse_voc_like_xml(xp, {'person': 1}):
            annotations.append({
                'id': len(annotations) + 1, 'image_id': iid, 'category_id': cid,
                'bbox': xywh, 'area': float(xywh[2] * xywh[3]), 'iscrowd': 0, 'paper1_ignore': ign,
            })

    ds = {'images': images, 'annotations': annotations, 'categories': [{'id': 1, 'name': 'person'}]}
    groups = defaultdict(list)
    for im in images:
        groups[im['group_id']].append(im['id'])
    ordered = sorted(groups, key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    cal_ids, ev_ids = [], []
    for g in ordered:
        if len(cal_ids) < cal_images:
            cal_ids.extend(groups[g])
        elif len(ev_ids) < eval_images:
            ev_ids.extend(groups[g])
    return {'Cal': subset(ds, cal_ids), 'Eval': subset(ds, ev_ids)}


def build_dronevehicle_crossmodal(
    dataset_root: Path,
    modality: str,
    target_mode: str = 'coco',
    *,
    cal_images: int = 800,
    eval_images: int = 2000,
    seed: int = 20261211,
) -> dict[str, dict]:
    """Build group-disjoint Cal & Eval datasets for DroneVehicle RGB (`vi`) or Infrared (`ir`).

    Uses `val` and `test` splits. `target_mode='coco'` maps {car,bus,truck} to COCO IDs {3,6,8};
    `target_mode='visdrone'` maps to VisDrone IDs {4,5,6,9}.
    """
    from PIL import Image
    import hashlib

    base = Path(dataset_root) / 'DroneVehicle'
    class_map = DRONEVEHICLE_TO_COCO if target_mode == 'coco' else DRONEVEHICLE_TO_VISDRONE_VEHICLE
    cats = (
        [{'id': 3, 'name': 'car'}, {'id': 6, 'name': 'bus'}, {'id': 8, 'name': 'truck'}]
        if target_mode == 'coco'
        else [{'id': 4, 'name': 'car'}, {'id': 5, 'name': 'van'}, {'id': 6, 'name': 'truck'}, {'id': 9, 'name': 'bus'}]
    )

    split_dirs = []
    for sp in ('val', 'test'):
        img_sub = f'{sp}img' if modality == 'vi' else f'{sp}imgr'
        lbl_sub = f'{sp}label' if modality == 'vi' else f'{sp}labelr'
        idir = base / sp / img_sub
        ldir = base / sp / lbl_sub
        if idir.is_dir() and ldir.is_dir():
            split_dirs.append((sp, idir, ldir))
    if not split_dirs:
        raise FileNotFoundError(f'DroneVehicle {modality} val/test not ready under {base}')

    images = []
    annotations = []
    for sp, idir, ldir in split_dirs:
        for p in sorted(idir.glob('*.jpg')):
            xp = ldir / f'{p.stem}.xml'
            if not xp.is_file():
                continue
            with Image.open(p) as im:
                w, h = im.size
            iid = len(images) + 1
            num = int(p.stem) // 10 if p.stem.isdigit() else 0
            gid = f'dv_{sp}_blk{num:05d}'
            images.append({
                'id': iid, 'file_name': str(p), 'absolute_image_path': str(p),
                'width': int(w), 'height': int(h), 'group_id': gid, 'ignore_regions': [],
            })
            for cid, xywh, ign in _parse_voc_like_xml(xp, class_map):
                annotations.append({
                    'id': len(annotations) + 1, 'image_id': iid, 'category_id': cid,
                    'bbox': xywh, 'area': float(xywh[2] * xywh[3]), 'iscrowd': 0, 'paper1_ignore': ign,
                })

    ds = {'images': images, 'annotations': annotations, 'categories': cats}
    groups = defaultdict(list)
    for im in images:
        groups[im['group_id']].append(im['id'])
    ordered = sorted(groups, key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    cal_ids, ev_ids = [], []
    for g in ordered:
        if len(cal_ids) < cal_images:
            cal_ids.extend(groups[g])
        elif len(ev_ids) < eval_images:
            ev_ids.extend(groups[g])
    return {'Cal': subset(ds, cal_ids), 'Eval': subset(ds, ev_ids)}
