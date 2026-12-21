"""Stage 8 Unified Protocol & Mechanism Experiments (P0-1, P0-2, P1-1, P1-2).

Modules:
  - 8A (P0-1): Deployable Pre-Eval Composition-Alignment Gate (strictly Source + Cal, zero Eval access)
               evaluated across ALL 12 task-bank pairs (10 archived + 2 S02 9-Family heterogeneous),
               including ablations (FlipOnly, RhoOnly) and (tau_flip, tau_rho) threshold sensitivity grid.
  - 8B (P0-2): Budget-Adaptive Empirical Residual Shrinkage (gamma_max(G) = G / (G + c0), max_ceiling=1.0,
               matching Theorem 2 without any artificial 0.75 or 0.98 cap) promoted to primary method and
               evaluated across ALL 12 task-bank pairs (including BDD blind shifts, S02 9-Family, S10 From-Scratch),
               combined with 8A into `Unified_Gated_Adapt_c25` to verify any-budget safety.
  - 8C (P1-1): Controlled 2x2 Factorial Mechanism Experiment ("Appearance Shift vs. Composition Shift") on
               a deterministic 500-image stratified COCO val2017 subset (fixed GT composition TV=0 across 4
               controlled low-light levels L0..L3), contrasting Official Pretrained 12m vs. From-Scratch 12m
               on conditional performance stability P(AP | N, S) and Stage-1 J reweighting interaction.
  - 8D (P1-2): Hard Model-Selection Decision Metrics (Top-1 Regret, Top-1/2/3 Hit Rate, Kendall's tau_b,
               Hard Near-Tie Pair Flip Error, and Rank-Flipping Pair Recovery Rate) across S02 9-Family,
               S10 From-Scratch, and all archived tasks.

All temporary inference artifacts live strictly inside `<out_dir>/_tmp_cache/` so they can be cleanly removed
after final tables and figures are exported.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.artifacts import load_pack
from paper1.datasets import image_path
from paper1.designs import load_designs
from paper1.evaluation import match
from paper1.features import build as build_features, take as feat_take
from paper1.inference import _predict_batch, load_model, raw_to_predictions
from paper1.io import read, save_npz, write_csv, write_json
from paper1.metrics import bank_utility, group_ess, weighted_ap
from paper1.statistics import group_multiplicities, paired_t_interval
from paper1.strategies import (
    cal_residual_shrinkage,
    cal_residual_shrinkage_adaptive,
    fit_candidates,
    pre_eval_composition_alignment_gate,
)

RUNS = ROOT / 'runs'
DEFAULT_OUT = RUNS / 'stage8_unified_protocol_20261209'

STAGE2_I800_IDS = [
    'coco_pre_fasterrcnn_v2_i800',
    'coco_pre_fcos_i800',
    'coco_pre_retinanet_v2_i800',
]

DARK_LEVELS = [
    ('L0_Clean', 1.00, 1.00, 0.000),
    ('L1_MildDark', 0.70, 1.80, 0.010),
    ('L2_SevereDark', 0.45, 2.60, 0.025),
    ('L3_ExtremeDark', 0.30, 3.40, 0.045),
]

ARCHIVED_TASKS = [
    ('Stage2_ExDark', 'stage2_multidomain_12m_20261203_221600', 'coco_exdark', '12m_pretrained', 'exdark_cal'),
    ('Stage2_VOC', 'stage2_multidomain_12m_20261203_221600', 'coco_voc2007', '12m_pretrained', 'voc_cal'),
    ('Stage2_BDD', 'stage2_multidomain_12m_20261203_221600', 'coco_bdd', '12m_pretrained', 'bdd_cal'),
    ('Stage4_VisDrone', 'stage4_coco_visdrone_12m_20261205_075752', 'coco_visdrone', '12m_pretrained', 'visdrone_cal'),
    ('Stage1C_UAVDT', 'stage1_aerial_uavdt_20261203_221601', 'aerial_uavdt', '12m_aerial', None),
    ('Stage6_Control', 'stage6_coco_control_12m_20261205_150604', 'coco_control', '12m_pretrained', 'control_cal'),
    ('Stage7C_BDD_Night', 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_day_to_night', '12m_pretrained', 'bdd_night_cal'),
    ('Stage7C_BDD_Adv', 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_clear_to_adverse', '12m_pretrained', 'bdd_adv_cal'),
    ('Stage7E_Scratch_VOC', 'stage7e_coco_from_scratch_eval_20261208', 'coco_voc2007', '12m_from_scratch', 'voc_cal'),
    ('Stage7E_Scratch_ExDark', 'stage7e_coco_from_scratch_eval_20261208', 'coco_exdark', '12m_from_scratch', 'exdark_cal'),
]


# ------------------------------------------------------------------ Helpers
def _ap_map(packs: dict, weights: np.ndarray, panel: list[int], area: str = 'all') -> dict[str, float]:
    out = {}
    for m, p in packs.items():
        r = weighted_ap(p, weights, area=area, panel=panel)
        out[m] = float(r['ap']) if r.get('evaluable') else float('nan')
    return out


def _paired(a, b) -> dict:
    da = np.asarray(a, float)
    db = np.asarray(b, float)
    d = da - db
    v = d[np.isfinite(d)]
    if len(v) < 2:
        return {
            'n': int(len(v)),
            'diff': float(v.mean()) if len(v) else float('nan'),
            'ci_lo': float('nan'),
            'ci_hi': float('nan'),
            'p': float('nan'),
        }
    pt = paired_t_interval(v)
    return {
        'n': int(len(v)),
        'diff': float(v.mean()),
        'ci_lo': float(pt['lower']),
        'ci_hi': float(pt['upper']),
        'p': float(pt['p_two_sided']),
    }


def _per_image_scale_counts(ds: dict, panel: list[int]) -> tuple[np.ndarray, np.ndarray]:
    pset = set(int(c) for c in panel)
    imgs = sorted(ds['images'], key=lambda x: x['id'])
    id2ix = {int(im['id']): i for i, im in enumerate(imgs)}
    sm = np.zeros(len(imgs), int)
    lg = np.zeros(len(imgs), int)
    for a in ds['annotations']:
        if int(a.get('iscrowd', 0)) != 0 or int(a['category_id']) not in pset:
            continue
        i = id2ix.get(int(a['image_id']))
        if i is None:
            continue
        area = float(a.get('area', a['bbox'][2] * a['bbox'][3]))
        if area < 32.0 ** 2:
            sm[i] += 1
        else:
            lg[i] += 1
    return sm, lg


def _observed_panel_in_cal(cal_packs: dict, wcal: np.ndarray, panel: list[int]) -> list[int]:
    ref_pack = next(iter(cal_packs.values()))
    obs = []
    for cid in panel:
        if float(ref_pack[f'all__c{int(cid)}_gt'] @ wcal) > 0.0:
            obs.append(int(cid))
    return obs


def _load_specs_map() -> dict[str, dict]:
    specs = {}
    for cfg_path in (
        ROOT / 'configs/models_pretrained_12m.json',
        ROOT / 'configs/models_coco_from_scratch_12m.json',
        ROOT / 'configs/models_unseen_stage3.json',
    ):
        for sp in read(cfg_path)['coco']:
            specs[sp['id']] = sp
    return specs


def _infer_raw_cached(
    raw_dir: Path,
    tag: str,
    dataset: dict,
    spec: dict,
    paths: dict,
    inf_conf: dict,
    image_override_map: dict[int, Path] | None = None,
) -> dict:
    """Run deterministic local GPU inference and save compact raw .npz cache under `_tmp_cache/raw/`."""
    out_npz = raw_dir / tag / f'{spec["id"]}.npz'
    if out_npz.is_file():
        with np.load(out_npz, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    import torch

    os.environ['YOLO_CONFIG_DIR'] = str(raw_dir / '_yolo_cfg')
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_OFFLINE'] = 'true'

    images = sorted(dataset['images'], key=lambda x: x['id'])
    device = inf_conf.get('device', 'auto')
    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    t0 = time.time()
    model = load_model(spec, device, inf_conf)
    boxes, scores, classes, offsets = [], [], [], [0]
    batch = int(inf_conf.get('batch', 8))
    try:
        start = 0
        while start < len(images):
            chunk = images[start : start + batch]
            if image_override_map is not None:
                paths_batch = [image_override_map[int(im['id'])] for im in chunk]
            else:
                paths_batch = [image_path(paths, im) for im in chunk]
            try:
                batch_outputs = _predict_batch(model, paths_batch, spec, inf_conf, device)
                if len(batch_outputs) != len(chunk):
                    raise RuntimeError('Inference batch/result count mismatch')
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if batch <= 1:
                    raise
                batch = max(1, batch // 2)
                print(f'  [OOM] {tag}/{spec["id"]} -> retry batch={batch}', flush=True)
                continue
            for xywh, score, native in batch_outputs:
                boxes.extend(xywh.tolist())
                scores.extend(score.tolist())
                classes.extend(native.tolist())
                offsets.append(len(scores))
            start += len(chunk)
        arrays = {
            'image_ids': np.array([int(im['id']) for im in images], np.int64),
            'offsets': np.array(offsets, np.int64),
            'bbox': np.asarray(boxes, np.float32).reshape(-1, 4),
            'score': np.array(scores, np.float32),
            'category': np.array(classes, np.int32),
        }
        save_npz(out_npz, **arrays)
        print(f'  [RAW] {tag}/{spec["id"]}: {len(images)} imgs in {time.time() - t0:.1f}s', flush=True)
        return arrays
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _get_or_build_pack(
    cache_dir: Path,
    raw_tag: str,
    pack_tag: str,
    dataset: dict,
    spec: dict,
    paths: dict,
    inf_conf: dict,
    mapping: dict,
    panel: list[int],
    scale_edges: tuple,
    image_override_map: dict[int, Path] | None = None,
) -> dict:
    pack_path = cache_dir / 'packs' / pack_tag / f'{spec["id"]}.npz'
    if pack_path.is_file():
        return load_pack(pack_path)
    raw = _infer_raw_cached(cache_dir / 'raw', raw_tag, dataset, spec, paths, inf_conf, image_override_map=image_override_map)
    preds = raw_to_predictions(raw, mapping, panel)
    pack = match(
        dataset,
        preds,
        max_det=inf_conf['max_det'],
        score_floor=inf_conf['score_floor'],
        ignore_mode=inf_conf['ignore_mode'],
        input_size=spec['input_size'],
        scale_edges=scale_edges,
        architecture=spec['architecture'],
    )
    save_npz(pack_path, **pack)
    return pack


# ------------------------------------------------------------------ Stage 8C Stratified Dark COCO Subset
def _build_stage8c_subset_and_images(cache_dir: Path, paths: dict) -> tuple[dict, dict[int, str], dict[str, dict[int, Path]]]:
    """Deterministic 500-image stratified subset of COCO ExDark Source (fixed GT composition TV=0 across L0..L3)."""
    from PIL import Image

    meta_path = cache_dir / 'stage8c_subset_500.json'
    s2 = RUNS / 'stage2_multidomain_12m_20261203_221600'
    conf = read(s2 / 'protocol.json')['contract']['config']
    panel = conf['cases']['coco_exdark']['panel']
    ds_full = read(s2 / 'datasets/coco_exdark/Source.json.gz')

    if meta_path.is_file():
        meta = read(meta_path)
        selected_ids = set(int(x) for x in meta['image_ids'])
        stratum_map = {int(k): v for k, v in meta['stratum_map'].items()}
    else:
        imgs = sorted(ds_full['images'], key=lambda x: x['id'])
        sm, lg = _per_image_scale_counts(ds_full, panel)
        gt_tot = sm + lg
        pos_ix = np.flatnonzero(gt_tot > 0)
        med_n = float(np.median(gt_tot[pos_ix]))
        strata: dict[str, list[int]] = {'LowN_Small': [], 'LowN_Large': [], 'HighN_Small': [], 'HighN_Large': []}
        for i in pos_ix:
            n_tag = 'HighN' if gt_tot[i] >= med_n else 'LowN'
            s_tag = 'Small' if (sm[i] / max(gt_tot[i], 1)) >= 0.5 else 'Large'
            strata[f'{n_tag}_{s_tag}'].append(int(imgs[i]['id']))
        rng = np.random.default_rng(20261209)
        chosen = []
        stratum_map = {}
        # Stratified draw targeting 125 per quadrant (500 total), filling any shortfall from remaining positive images
        for k in ('LowN_Small', 'LowN_Large', 'HighN_Small', 'HighN_Large'):
            pool = sorted(strata[k])
            take = min(125, len(pool))
            picks = rng.choice(pool, size=take, replace=False).tolist()
            for pid in picks:
                chosen.append(int(pid))
                stratum_map[int(pid)] = k
        if len(chosen) < 500:
            rem = [int(imgs[i]['id']) for i in pos_ix if int(imgs[i]['id']) not in stratum_map]
            extra = rng.choice(sorted(rem), size=500 - len(chosen), replace=False).tolist()
            for pid in extra:
                i = next(idx for idx, im in enumerate(imgs) if int(im['id']) == pid)
                n_tag = 'HighN' if gt_tot[i] >= med_n else 'LowN'
                s_tag = 'Small' if (sm[i] / max(gt_tot[i], 1)) >= 0.5 else 'Large'
                chosen.append(int(pid))
                stratum_map[int(pid)] = f'{n_tag}_{s_tag}'
        selected_ids = set(chosen)
        write_json(
            meta_path,
            {
                'seed': 20261209,
                'n_images': len(chosen),
                'median_gt_threshold': med_n,
                'stratum_counts': {k: sum(1 for v in stratum_map.values() if v == k) for k in strata},
                'image_ids': sorted(chosen),
                'stratum_map': {str(k): v for k, v in stratum_map.items()},
            },
        )

    sub_imgs = [im for im in sorted(ds_full['images'], key=lambda x: x['id']) if int(im['id']) in selected_ids]
    sub_anns = [a for a in ds_full['annotations'] if int(a['image_id']) in selected_ids]
    sub_ds = {'images': sub_imgs, 'categories': ds_full['categories'], 'annotations': sub_anns}

    override_maps: dict[str, dict[int, Path]] = {}
    for lvl_name, gain, gamma, noise_std in DARK_LEVELS:
        if lvl_name == 'L0_Clean':
            override_maps[lvl_name] = {int(im['id']): image_path(paths, im) for im in sub_imgs}
            continue
        lvl_dir = cache_dir / 'dark_coco' / lvl_name
        lvl_dir.mkdir(parents=True, exist_ok=True)
        lvl_map = {}
        n_gen = 0
        for im in sub_imgs:
            iid = int(im['id'])
            dst = lvl_dir / f'{iid:012d}.png'
            lvl_map[iid] = dst
            if dst.is_file():
                continue
            src = image_path(paths, im)
            with Image.open(src) as img:
                arr = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
            # Deterministic per-(image_id, level) low-light transform: gain * x^gamma + Gaussian readout noise
            h = hashlib.sha256(f'{iid}_{lvl_name}'.encode('utf-8')).digest()
            seed_px = int.from_bytes(h[:8], 'little') & 0xFFFFFFFF
            rng_px = np.random.default_rng(seed_px)
            deg = float(gain) * np.power(np.clip(arr, 0.0, 1.0), float(gamma))
            if noise_std > 0.0:
                deg = deg + rng_px.normal(0.0, float(noise_std), size=deg.shape).astype(np.float32)
            out_u8 = np.clip(np.round(deg * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(out_u8, mode='RGB').save(dst)
            n_gen += 1
        if n_gen:
            print(f'  [8C-IMG] Generated {n_gen} controlled synthetic images for {lvl_name}', flush=True)
        override_maps[lvl_name] = lvl_map
    return sub_ds, stratum_map, override_maps


# ------------------------------------------------------------------ Phase 0: Minimal GPU Caching
def run_phase_cache(out_dir: Path):
    print('[Phase 0] Running minimal deterministic GPU inference into _tmp_cache...', flush=True)
    t_start = time.time()
    cache_dir = out_dir / '_tmp_cache'
    paths = read(ROOT / 'configs/paths.json')
    specs = _load_specs_map()
    pre12 = [sp['id'] for sp in read(ROOT / 'configs/models_pretrained_12m.json')['coco']]
    scr12 = [sp['id'] for sp in read(ROOT / 'configs/models_coco_from_scratch_12m.json')['coco']]
    uns6 = [sp['id'] for sp in read(ROOT / 'configs/models_unseen_stage3.json')['coco']]

    s2 = RUNS / 'stage2_multidomain_12m_20261203_221600'
    s2_conf = read(s2 / 'protocol.json')['contract']['config']
    inf_conf = s2_conf['inference']
    scale_edges = tuple(s2_conf['feature_schema']['scale_edges'])

    # 1. Shared COCO Source (2,491 imgs) — inferred ONCE per model across all 30 models
    ds_coco_src = read(s2 / 'datasets/coco_exdark/Source.json.gz')
    print('[Phase 0.1] Shared COCO Source (2,491 imgs) x 30 models (12 pre + 12 scratch + 6 unseen)...', flush=True)
    for mid in pre12 + scr12 + uns6:
        _infer_raw_cached(cache_dir / 'raw', 'shared_coco_source', ds_coco_src, specs[mid], paths, inf_conf)

    # 2. Target Cal pools across all archived tasks (except UAVDT which has ng=12<20 so Stage 2 never runs)
    cal_jobs = [
        ('exdark_cal', s2, 'coco_exdark', pre12 + scr12 + uns6),
        ('voc_cal', s2, 'coco_voc2007', pre12 + scr12 + uns6),
        ('bdd_cal', s2, 'coco_bdd', pre12),
        ('visdrone_cal', RUNS / 'stage4_coco_visdrone_12m_20261205_075752', 'coco_visdrone', pre12),
        ('control_cal', RUNS / 'stage6_coco_control_12m_20261205_150604', 'coco_control', pre12),
        ('bdd_night_cal', RUNS / 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_day_to_night', pre12),
        ('bdd_adv_cal', RUNS / 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_clear_to_adverse', pre12),
    ]
    print('[Phase 0.2] Target Cal pools...', flush=True)
    for raw_tag, run_dir, case, model_ids in cal_jobs:
        ds_cal = read(run_dir / 'datasets' / case / 'Cal.json.gz')
        for mid in model_ids:
            _infer_raw_cached(cache_dir / 'raw', raw_tag, ds_cal, specs[mid], paths, inf_conf)

    # 3. S02 9-Family Eval pools ONLY for the 6 fast unseen models (Stage2_i800 Eval APs are already in Stage2 MODEL_AP.csv!)
    print('[Phase 0.3] S02 9-Family Eval pools (6 fast unseen models on ExDark & VOC)...', flush=True)
    for raw_tag, case in (('exdark_eval', 'coco_exdark'), ('voc_eval', 'coco_voc2007')):
        ds_ev = read(s2 / 'datasets' / case / 'Eval.json.gz')
        for mid in uns6:
            _infer_raw_cached(cache_dir / 'raw', raw_tag, ds_ev, specs[mid], paths, inf_conf)

    # 4. Stage 8C Controlled Synthetic Low-Light COCO val2017 (500 imgs x L1/L2/L3 x 24 models; L0 reuses shared_coco_source)
    print('[Phase 0.4] Stage 8C Controlled Low-Light COCO (500 imgs x L1..L3 x 24 models)...', flush=True)
    sub_ds, _, override_maps = _build_stage8c_subset_and_images(cache_dir, paths)
    for lvl_name, _, _, _ in DARK_LEVELS:
        if lvl_name == 'L0_Clean':
            continue
        raw_tag = f'stage8c_{lvl_name}'
        for mid in pre12 + scr12:
            _infer_raw_cached(
                cache_dir / 'raw',
                raw_tag,
                sub_ds,
                specs[mid],
                paths,
                inf_conf,
                image_override_map=override_maps[lvl_name],
            )

    print(f'[Phase 0] All GPU raw inference complete in {(time.time() - t_start) / 60.0:.1f} min!', flush=True)


# ------------------------------------------------------------------ Stage 8D Selection Metrics Helper
def _compute_selection_metrics(
    proxy: dict[str, float],
    target: dict[str, float],
    source_unw: dict[str, float],
    models: list[str],
    tie_margin: float = 0.1,
) -> dict[str, float]:
    """Full-bank + hard near-tie + rank-flipping selection metrics (frozen model tie-break order)."""
    ids = list(models)
    v = np.array([proxy.get(m, float('nan')) for m in ids], float)
    t = np.array([target.get(m, float('nan')) for m in ids], float)
    s = np.array([source_unw.get(m, float('nan')) for m in ids], float)
    if len(ids) < 2 or not np.isfinite(v).all() or not np.isfinite(t).all():
        return {k: float('nan') for k in (
            'Gap', 'Top1_Regret', 'Top1_Hit', 'Top2_Hit', 'Top3_Hit', 'Kendall_tau_b',
            'Pairwise_Flip_Error', 'Hard2_Flip_Error', 'Hard2_Regret',
            'Hard3_Flip_Error', 'Hard3_Regret', 'RankFlip_Recovery_Rate', 'RankFlip_Regret',
            'n_hard2_pairs', 'n_hard3_pairs', 'n_rankflip_pairs',
        )}
    a, b = np.array(list(combinations(range(len(ids)), 2))).T
    pgap = v[a] - v[b]
    tgap = t[a] - t[b]
    sgap = s[a] - s[b]

    gap = float(np.mean(np.abs(pgap - tgap)))
    winner = int(np.argmax(v))
    best = float(np.max(t))
    regret = max(0.0, best - float(t[winner]))
    top1_hit = float(best - float(t[winner]) <= 1e-10)

    # Top-k hit: is the selected model within the true top-k models (by target AP)?
    rank_desc = np.argsort(-t, kind='stable')
    top2_thresh = float(t[rank_desc[min(1, len(ids) - 1)]]) - 1e-10
    top3_thresh = float(t[rank_desc[min(2, len(ids) - 1)]]) - 1e-10
    top2_hit = float(float(t[winner]) >= top2_thresh)
    top3_hit = float(float(t[winner]) >= top3_thresh)

    kt = float(kendalltau(v, t).statistic)
    non_ties = np.abs(tgap) > tie_margin
    psign = np.where(np.abs(pgap) <= 1e-10, 0.0, np.sign(pgap))
    tsign = np.sign(tgap)
    pw_err = float(np.mean(tsign[non_ties] != psign[non_ties])) if non_ties.any() else float('nan')

    def _pair_subset_stats(mask):
        idx = np.flatnonzero(mask)
        if not len(idx):
            return float('nan'), float('nan'), 0
        errs = (tsign[idx] != psign[idx]).astype(float)
        # Pairwise decision regret: if estimator chooses wrong model of the pair, loss is |t_a - t_b|
        reg = np.where(psign[idx] == tsign[idx], 0.0, np.where(psign[idx] == 0.0, 0.5 * np.abs(tgap[idx]), np.abs(tgap[idx])))
        return float(np.mean(errs)), float(np.mean(reg)), int(len(idx))

    h2_mask = non_ties & (np.abs(sgap) <= 2.0)
    h3_mask = non_ties & (np.abs(sgap) <= 3.0)
    # Rank-flipping pairs: Source Unweighted predicts opposite winner from Target, with meaningful Target gap >= 0.5 AP
    rf_mask = (np.abs(tgap) >= 0.5) & (np.sign(sgap) * tsign < 0)

    h2_err, h2_reg, n_h2 = _pair_subset_stats(h2_mask)
    h3_err, h3_reg, n_h3 = _pair_subset_stats(h3_mask)
    rf_err, rf_reg, n_rf = _pair_subset_stats(rf_mask)
    rf_rec = (1.0 - rf_err) if np.isfinite(rf_err) else float('nan')

    return {
        'Gap': gap,
        'Top1_Regret': regret,
        'Top1_Hit': top1_hit,
        'Top2_Hit': top2_hit,
        'Top3_Hit': top3_hit,
        'Kendall_tau_b': kt,
        'Pairwise_Flip_Error': pw_err,
        'Hard2_Flip_Error': h2_err,
        'Hard2_Regret': h2_reg,
        'Hard3_Flip_Error': h3_err,
        'Hard3_Regret': h3_reg,
        'RankFlip_Recovery_Rate': rf_rec,
        'RankFlip_Regret': rf_reg,
        'n_hard2_pairs': n_h2,
        'n_hard3_pairs': n_h3,
        'n_rankflip_pairs': n_rf,
    }


# ------------------------------------------------------------------ Exact Fast Single-Process Pre-Sliced Bootstrap
_RECALL_GRID = np.linspace(0.0, 1.0, 101)


def _compute_design_cov_fast(
    cal_packs: dict,
    mids: list[str],
    idx: np.ndarray,
    groups: np.ndarray,
    panel: list[int],
    seed: int,
    draws: int,
    minimum_groups: int,
    minimum_valid_draws: int,
) -> np.ndarray | None:
    """Compute exact Cal group-bootstrap covariance ONCE per design (single-process, pre-sliced to idx, bitwise identical)."""
    groups_arr = np.asarray(groups, str)
    idx_arr = np.asarray(idx, int)
    ng = len(np.unique(groups_arr))
    if ng < int(minimum_groups):
        return None
    n_pool = len(cal_packs[mids[0]]['image_ids'])
    # Precompute all bootstrap image-weight vectors (D x n_pool) once
    mults = list(group_multiplicities(groups_arr, int(draws), int(seed) + 913))
    D = len(mults)
    W_all = np.zeros((D, n_pool), float)
    for d_i, mult in enumerate(mults):
        np.add.at(W_all[d_i], idx_arr, mult)
    # Only images appearing in idx can EVER have positive weight in any bootstrap draw!
    in_design = np.zeros(n_pool, dtype=bool)
    in_design[idx_arr] = True
    # Check per-draw class GT support once (shared across all models)
    ref_pack = cal_packs[mids[0]]
    gt_mat = np.stack([W_all @ ref_pack[f'all__c{int(c)}_gt'] for c in panel], axis=1)  # (D, C)
    valid_draw_mask = np.all(gt_mat > 0.0, axis=1)
    valid_d_ix = np.flatnonzero(valid_draw_mask)
    if len(valid_d_ix) < int(minimum_valid_draws):
        return None
    W_val = W_all[valid_d_ix]  # (Dv, n_pool)
    Dv = len(valid_d_ix)
    M = len(mids)
    C = len(panel)
    boot = np.empty((Dv, M), float)
    eps = np.finfo(float).eps

    for m_i, m in enumerate(mids):
        pk = cal_packs[m]
        ap_sum = np.zeros(Dv, float)
        for c_i, cid in enumerate(panel):
            base = f'all__c{int(cid)}_'
            gt_vec = W_val @ pk[base + 'gt']  # (Dv,)
            img = pk[base + 'image']
            keep = in_design[img]
            if not np.any(keep):
                continue
            img_k = img[keep]
            tp_k = pk[base + 'tp'][:, keep]  # (10, Nk)
            fp_k = pk[base + 'fp'][:, keep]  # (10, Nk)
            w_det = W_val[:, img_k]  # (Dv, Nk)
            for d_j in range(Dv):
                wd = w_det[d_j]
                pos = wd > 0.0
                if not np.any(pos):
                    continue
                wd_p = wd[pos][None, :]
                tp = np.cumsum(tp_k[:, pos] * wd_p, axis=1)
                fp = np.cumsum(fp_k[:, pos] * wd_p, axis=1)
                rec = tp / gt_vec[d_j]
                prec = tp / np.maximum(tp + fp, eps)
                prec = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
                n_cols = prec.shape[1]
                s_tot = 0.0
                for t in range(10):
                    ix_r = np.searchsorted(rec[t], _RECALL_GRID, side='left')
                    good = ix_r < n_cols
                    if np.any(good):
                        s_tot += float(prec[t, ix_r[good]].sum())
                ap_sum[d_j] += (s_tot / 1010.0) * 100.0
        boot[:, m_i] = ap_sum / C
    return np.atleast_2d(np.cov(boot, rowvar=False, ddof=1))


def _apply_shrinkage_from_cov(
    mids: list[str],
    direct_scores: dict[str, float],
    proxy_scores: dict[str, float],
    cov: np.ndarray | None,
    *,
    max_shrinkage: float,
    common_shift_shrinkage: bool = True,
) -> tuple[dict[str, float], bool]:
    """Apply exact cal_residual_shrinkage formula from precomputed group-bootstrap covariance."""
    if cov is None or not mids or not all(
        np.isfinite(direct_scores.get(m, np.nan)) and np.isfinite(proxy_scores.get(m, np.nan)) for m in mids
    ):
        return dict(proxy_scores), False
    direct = np.array([direct_scores[m] for m in mids], float)
    proxy = np.array([proxy_scores[m] for m in mids], float)
    residual = direct - proxy
    common = float(residual.mean())
    centered = residual - common
    ones = np.ones(len(mids)) / len(mids)
    common_variance = max(float(ones @ cov @ ones), 0.0)
    common_factor = common ** 2 / (common ** 2 + common_variance) if common ** 2 + common_variance > 1e-12 else 0.0
    if not common_shift_shrinkage:
        common_factor = 1.0
    projection = np.eye(len(mids)) - np.ones((len(mids), len(mids))) / len(mids)
    contrast_noise = max(float(np.trace(projection @ cov @ projection)), 0.0)
    contrast_energy = float(centered @ centered)
    contrast_factor = min(float(max_shrinkage), max(0.0, 1.0 - contrast_noise / max(contrast_energy, 1e-12)))
    corrected = np.clip(proxy + common_factor * common + contrast_factor * centered, 0.0, 100.0)
    return dict(zip(mids, map(float, corrected))), True


# ------------------------------------------------------------------ Phase 1: Stage 8A + 8B + 8D Evaluation
def run_phase_eval(out_dir: Path):
    print('[Phase 1] Running Stage 8A (Pre-Eval Gate) + 8B (Adaptive G/(G+25)) + 8D (Hard Selection)...', flush=True)
    t_start = time.time()
    cache_dir = out_dir / '_tmp_cache'
    paths = read(ROOT / 'configs/paths.json')
    specs = _load_specs_map()

    all_summary = []
    all_paired = []
    gate_diag_rows = []
    gate_grid_rows = []
    budget_safety_rows = []
    sel_summary = []
    sel_paired = []

    methods_main = [
        'Unweighted',
        'Controlled_M',
        'Controlled_J',
        'DirectCal',
        'Fixed_0.75_Unw',
        'Fixed_0.75_M',
        'Fixed_0.75_J',
        'Adapt_c25_Unw',
        'Adapt_c25_M',
        'Adapt_c25_J',
        'Adapt_c15_J',
        'Adapt_c40_J',
        'Gated_Fixed_0.75',
        'Unified_Gated_Adapt_c25',
        'Gate_FlipOnly_Adapt',
        'Gate_RhoOnly_Adapt',
    ]

    grid_flips = [1.5, 2.0, 3.0]
    grid_rhos = [0.60, 0.70, 0.80, 0.90]

    def _eval_task_bundle(
        task_label: str,
        bank_type: str,
        case: str,
        budgets: list[int],
        models: list[str],
        target_ap: dict[str, float],
        per_budget_records: dict[int, list[dict]],
        cal_packs: dict | None,
        cal_pack_dir: Path | None,
        source_packs: dict | None,
        panel: list[int],
        cal_corr_kw: dict,
    ):
        """Evaluate all methods, gate diagnostics, threshold grid, and hard selection metrics for one task-bank pair."""
        # Reference Source Unweighted AP (constant across designs)
        first_b = budgets[0]
        source_unw_ap = per_budget_records[first_b][0]['ap_unw']
        mids_sorted = sorted(models)

        # Precompute exact group-bootstrap covariance ONCE per (budget, rep) using pre-sliced single-process bootstrap
        cov_map: dict[tuple[int, int], np.ndarray | None] = {}
        if cal_packs is not None:
            t_cov = time.time()
            n_jobs = 0
            for B in budgets:
                for item in per_budget_records[B]:
                    if bool(item['direct_ok']):
                        n_jobs += 1
                        cov_map[(B, int(item['rep']))] = _compute_design_cov_fast(
                            cal_packs, mids_sorted, item['ix'], item['groups'], panel,
                            int(item['seed']), int(cal_corr_kw['draws']),
                            int(cal_corr_kw['minimum_groups']), int(cal_corr_kw['minimum_valid_draws']),
                        )
            if n_jobs:
                print(f'  [BOOT-COV] {task_label}: {n_jobs} designs x {cal_corr_kw["draws"]} draws in {time.time() - t_cov:.1f}s (fast pre-sliced)', flush=True)
                # Strict bitwise equivalence check on the first valid design
                first_valid_key = next((k for k, v in cov_map.items() if v is not None), None)
                if first_valid_key is not None:
                    fb, frep = first_valid_key
                    fitem = next(x for x in per_budget_records[fb] if int(x['rep']) == frep)
                    _, ref_ap, _ = cal_residual_shrinkage_adaptive(
                        cal_packs, fitem['direct_full'], fitem['ap_j'], fitem['ix'], fitem['groups'],
                        panel, int(fitem['seed']),
                        draws=cal_corr_kw['draws'], minimum_groups=cal_corr_kw['minimum_groups'],
                        minimum_valid_draws=cal_corr_kw['minimum_valid_draws'],
                        common_shift_shrinkage=cal_corr_kw['common_shift_shrinkage'], c0=25.0, max_ceiling=1.0,
                    )
                    ng0 = len(np.unique(np.asarray(fitem['groups'], str)))
                    fast_ap, _ = _apply_shrinkage_from_cov(
                        mids_sorted, fitem['direct_full'], fitem['ap_j'], cov_map[first_valid_key],
                        max_shrinkage=float(ng0) / (25.0 + max(ng0, 1)),
                        common_shift_shrinkage=cal_corr_kw['common_shift_shrinkage'],
                    )
                    max_err = max(abs(ref_ap[m] - fast_ap[m]) for m in mids_sorted)
                    assert max_err < 1e-11, f'Shared-cov mismatch {max_err} on {task_label}'

        for B in budgets:
            recs_b = per_budget_records[B]
            n_des = len(recs_b)
            metrics_m = {m: [] for m in methods_main}
            # Availability & gate trackers
            s1_j_ok_list = []
            s2_corr_ok_list = []
            dc_ok_list = []
            gate_pass_list = []
            gate_reasons = {}
            flip_list = []
            rho_list = []
            gmax_list = []
            ng_list = []

            # Sensitivity grid accumulators
            grid_gaps = {(tf, tr): [] for tf in grid_flips for tr in grid_rhos}
            grid_pass = {(tf, tr): [] for tf in grid_flips for tr in grid_rhos}

            for item in recs_b:
                seed = int(item['seed'])
                ix = item['ix']
                groups = item['groups']
                ng = len(np.unique(np.asarray(groups, str)))
                ng_list.append(ng)
                gmax_list.append(float(ng) / (25.0 + max(ng, 1)))

                ap_unw = item['ap_unw']
                ap_m = item['ap_m']
                ap_j = item['ap_j']
                direct_full = item['direct_full']
                d_ok = bool(item['direct_ok'])
                j_feas = bool(item['j_feasible'])

                s1_j_ok_list.append(j_feas)
                dc_ok_list.append(d_ok)

                # Observed-panel scores for Pre-Eval Gate Rule 2 (strictly Source + Cal, zero Eval!)
                dc_obs = item['cal_scores_obs']
                pj_obs = item['proxy_j_scores_obs']
                pu_obs = item['proxy_unw_scores_obs']

                use_j, gdiag = pre_eval_composition_alignment_gate(
                    source_small_count=item['src_sm'],
                    source_large_count=item['src_lg'],
                    cal_small_count=item['cal_sm'],
                    cal_large_count=item['cal_lg'],
                    j_feasible=j_feas,
                    cal_scores_obs=dc_obs,
                    proxy_j_scores_obs=pj_obs,
                    proxy_unw_scores_obs=pu_obs,
                    flip_threshold=2.0,
                    residual_ratio_threshold=0.70,
                )
                gate_pass_list.append(use_j)
                gate_reasons[gdiag['reason']] = gate_reasons.get(gdiag['reason'], 0) + 1
                flip_list.append(gdiag['flip_ratio_cal'])
                if np.isfinite(gdiag['rho_cal']):
                    rho_list.append(gdiag['rho_cal'])

                # Gate ablations: FlipOnly and RhoOnly
                use_j_flip_only = bool(gdiag['rule1_pass'])
                use_j_rho_only = bool(j_feas and gdiag['rule2_evaluable'] and gdiag['rule2_pass'])

                # Stage 2 shrinkage estimators from shared exact 128-draw group-bootstrap covariance
                cov = cov_map.get((B, int(item['rep'])), None) if (cal_packs is not None and d_ok) else None
                if cov is not None:
                    css = bool(cal_corr_kw['common_shift_shrinkage'])
                    gmax_25 = float(ng) / (25.0 + max(ng, 1))
                    gmax_15 = float(ng) / (15.0 + max(ng, 1))
                    gmax_40 = float(ng) / (40.0 + max(ng, 1))
                    fix_u, _ = _apply_shrinkage_from_cov(mids_sorted, direct_full, ap_unw, cov, max_shrinkage=0.75, common_shift_shrinkage=css)
                    fix_m, _ = _apply_shrinkage_from_cov(mids_sorted, direct_full, ap_m, cov, max_shrinkage=0.75, common_shift_shrinkage=css)
                    fix_j, _ = _apply_shrinkage_from_cov(mids_sorted, direct_full, ap_j, cov, max_shrinkage=0.75, common_shift_shrinkage=css)
                    adp_u, _ = _apply_shrinkage_from_cov(mids_sorted, direct_full, ap_unw, cov, max_shrinkage=gmax_25, common_shift_shrinkage=css)
                    adp_m, _ = _apply_shrinkage_from_cov(mids_sorted, direct_full, ap_m, cov, max_shrinkage=gmax_25, common_shift_shrinkage=css)
                    adp_j, s2_ok = _apply_shrinkage_from_cov(mids_sorted, direct_full, ap_j, cov, max_shrinkage=gmax_25, common_shift_shrinkage=css)
                    adp_c15_j, _ = _apply_shrinkage_from_cov(mids_sorted, direct_full, ap_j, cov, max_shrinkage=gmax_15, common_shift_shrinkage=css)
                    adp_c40_j, _ = _apply_shrinkage_from_cov(mids_sorted, direct_full, ap_j, cov, max_shrinkage=gmax_40, common_shift_shrinkage=css)
                else:
                    # Either DirectCal is non-finite on full panel OR UAVDT (ng=12 < 20): Stage 2 deterministically falls back to anchor
                    fix_u, fix_m, fix_j = ap_unw, ap_m, ap_j
                    adp_u, adp_m, adp_j = ap_unw, ap_m, ap_j
                    adp_c15_j, adp_c40_j = ap_j, ap_j
                    s2_ok = False
                s2_corr_ok_list.append(s2_ok)

                ap_by_m = {
                    'Unweighted': ap_unw,
                    'Controlled_M': ap_m,
                    'Controlled_J': ap_j,
                    'DirectCal': direct_full if d_ok else ap_unw,
                    'Fixed_0.75_Unw': fix_u,
                    'Fixed_0.75_M': fix_m,
                    'Fixed_0.75_J': fix_j,
                    'Adapt_c25_Unw': adp_u,
                    'Adapt_c25_M': adp_m,
                    'Adapt_c25_J': adp_j,
                    'Adapt_c15_J': adp_c15_j,
                    'Adapt_c40_J': adp_c40_j,
                    'Gated_Fixed_0.75': fix_j if use_j else fix_u,
                    'Unified_Gated_Adapt_c25': adp_j if use_j else adp_u,
                    'Gate_FlipOnly_Adapt': adp_j if use_j_flip_only else adp_u,
                    'Gate_RhoOnly_Adapt': adp_j if use_j_rho_only else adp_u,
                }

                for mname in methods_main:
                    sm_dict = _compute_selection_metrics(ap_by_m[mname], target_ap, source_unw_ap, models)
                    metrics_m[mname].append(sm_dict)

                # Sensitivity grid over (tau_flip, tau_rho)
                gap_adp_j = metrics_m['Adapt_c25_J'][-1]['Gap']
                gap_adp_u = metrics_m['Adapt_c25_Unw'][-1]['Gap']
                for tf in grid_flips:
                    for tr in grid_rhos:
                        pass_ij = bool(
                            j_feas
                            and (gdiag['flip_ratio_cal'] >= tf)
                            and gdiag['rule2_evaluable']
                            and (gdiag['rho_cal'] <= tr)
                        )
                        grid_pass[(tf, tr)].append(pass_ij)
                        grid_gaps[(tf, tr)].append(gap_adp_j if pass_ij else gap_adp_u)

            # Aggregate summary rows
            s1_rate = float(np.mean(s1_j_ok_list))
            s2_rate = float(np.mean(s2_corr_ok_list))
            dc_rate = float(np.mean(dc_ok_list))
            g_rate = float(np.mean(gate_pass_list))

            gate_diag_rows.append({
                'task': task_label, 'bank_type': bank_type, 'case': case, 'budget': B, 'n_designs': n_des,
                'Stage1_J_avail_rate': s1_rate,
                'Stage2_Corr_avail_rate': s2_rate,
                'DirectCal_avail_rate': dc_rate,
                'Gate_use_J_rate': g_rate,
                'Gate_route_Unw_rate': 1.0 - g_rate,
                'median_n_groups': float(np.median(ng_list)),
                'mean_adaptive_gamma_max': float(np.mean(gmax_list)),
                'flip_cal_q10': float(np.quantile(flip_list, 0.1)),
                'flip_cal_median': float(np.median(flip_list)),
                'flip_cal_q90': float(np.quantile(flip_list, 0.9)),
                'rho_cal_q10': float(np.quantile(rho_list, 0.1)) if rho_list else float('nan'),
                'rho_cal_median': float(np.median(rho_list)) if rho_list else float('nan'),
                'rho_cal_q90': float(np.quantile(rho_list, 0.9)) if rho_list else float('nan'),
                'reason_counts_json': json.dumps(gate_reasons, sort_keys=True),
            })

            for mname in methods_main:
                df_m = pd.DataFrame(metrics_m[mname])
                row = {
                    'task': task_label, 'bank_type': bank_type, 'case': case, 'budget': B,
                    'n_models': len(models), 'n_designs': n_des, 'method': mname,
                    'Stage1_J_avail_rate': s1_rate,
                    'Stage2_Corr_avail_rate': s2_rate,
                    'DirectCal_avail_rate': dc_rate,
                    'Gate_use_J_rate': g_rate,
                    'Gap_mean': float(df_m['Gap'].mean()),
                    'Gap_SD': float(df_m['Gap'].std(ddof=1)) if n_des > 1 else 0.0,
                    'Top1_Regret_mean': float(df_m['Top1_Regret'].mean()),
                    'Top1_Hit_rate': float(df_m['Top1_Hit'].mean()),
                    'Top2_Hit_rate': float(df_m['Top2_Hit'].mean()),
                    'Top3_Hit_rate': float(df_m['Top3_Hit'].mean()),
                    'Kendall_tau_b_mean': float(df_m['Kendall_tau_b'].mean()),
                    'Pairwise_Flip_Error': float(df_m['Pairwise_Flip_Error'].mean()),
                    'Hard2_Flip_Error': float(df_m['Hard2_Flip_Error'].mean()),
                    'Hard2_Regret': float(df_m['Hard2_Regret'].mean()),
                    'Hard3_Flip_Error': float(df_m['Hard3_Flip_Error'].mean()),
                    'Hard3_Regret': float(df_m['Hard3_Regret'].mean()),
                    'RankFlip_Recovery_Rate': float(df_m['RankFlip_Recovery_Rate'].mean()),
                    'RankFlip_Regret': float(df_m['RankFlip_Regret'].mean()),
                    'n_hard2_pairs': int(df_m['n_hard2_pairs'].iloc[0]),
                    'n_hard3_pairs': int(df_m['n_hard3_pairs'].iloc[0]),
                    'n_rankflip_pairs': int(df_m['n_rankflip_pairs'].iloc[0]),
                }
                all_summary.append(row)
                sel_summary.append(row)

            # Key paired contrasts (Gap + Top1_Regret + Hard3_Flip_Error + Kendall_tau_b)
            contrasts = [
                ('Unified_Gated_Adapt_c25', 'DirectCal'),
                ('Unified_Gated_Adapt_c25', 'Fixed_0.75_J'),
                ('Unified_Gated_Adapt_c25', 'Adapt_c25_J'),
                ('Unified_Gated_Adapt_c25', 'Adapt_c25_Unw'),
                ('Unified_Gated_Adapt_c25', 'Unweighted'),
                ('Adapt_c25_J', 'DirectCal'),
                ('Adapt_c25_J', 'Fixed_0.75_J'),
                ('Adapt_c25_J', 'Adapt_c25_M'),
                ('Adapt_c25_J', 'Adapt_c25_Unw'),
                ('Gated_Fixed_0.75', 'Fixed_0.75_J'),
                ('Unified_Gated_Adapt_c25', 'Gated_Fixed_0.75'),
                ('Gate_FlipOnly_Adapt', 'DirectCal'),
                ('Gate_RhoOnly_Adapt', 'DirectCal'),
            ]
            for a_m, b_m in contrasts:
                df_a = pd.DataFrame(metrics_m[a_m])
                df_b = pd.DataFrame(metrics_m[b_m])
                for met in ('Gap', 'Top1_Regret', 'Top1_Hit', 'Kendall_tau_b', 'Hard3_Flip_Error', 'RankFlip_Recovery_Rate'):
                    st = _paired(df_a[met].values, df_b[met].values)
                    prow = {
                        'task': task_label, 'bank_type': bank_type, 'case': case, 'budget': B,
                        'contrast': f'{a_m} - {b_m}', 'metric': met, 'n_designs': st['n'],
                        'point_difference': st['diff'], 'ci_lo': st['ci_lo'], 'ci_hi': st['ci_hi'],
                        'p_nominal': st['p'],
                    }
                    all_paired.append(prow)
                    if met in ('Top1_Regret', 'Top1_Hit', 'Kendall_tau_b', 'Hard3_Flip_Error', 'RankFlip_Recovery_Rate'):
                        sel_paired.append(prow)

            # Budget-safety table row (compact view of Fixed 0.75 vs Adapt c25 vs Unified Gated vs DirectCal)
            dc_g = [x['Gap'] for x in metrics_m['DirectCal']]
            f75_g = [x['Gap'] for x in metrics_m['Fixed_0.75_J']]
            adp_g = [x['Gap'] for x in metrics_m['Adapt_c25_J']]
            uni_g = [x['Gap'] for x in metrics_m['Unified_Gated_Adapt_c25']]
            p_f75_dc = _paired(f75_g, dc_g)
            p_adp_dc = _paired(adp_g, dc_g)
            p_uni_dc = _paired(uni_g, dc_g)
            p_uni_f75 = _paired(uni_g, f75_g)
            budget_safety_rows.append({
                'task': task_label, 'bank_type': bank_type, 'case': case, 'budget': B, 'n_designs': n_des,
                'DirectCal_Gap': float(np.mean(dc_g)),
                'Fixed_0.75_J_Gap': float(np.mean(f75_g)),
                'Adapt_c25_J_Gap': float(np.mean(adp_g)),
                'Unified_Gated_Adapt_Gap': float(np.mean(uni_g)),
                'Fixed75_minus_DC': p_f75_dc['diff'], 'Fixed75_minus_DC_p': p_f75_dc['p'],
                'Adapt25_minus_DC': p_adp_dc['diff'], 'Adapt25_minus_DC_p': p_adp_dc['p'],
                'Unified_minus_DC': p_uni_dc['diff'], 'Unified_minus_DC_ci_lo': p_uni_dc['ci_lo'],
                'Unified_minus_DC_ci_hi': p_uni_dc['ci_hi'], 'Unified_minus_DC_p': p_uni_dc['p'],
                'Unified_minus_Fixed75': p_uni_f75['diff'], 'Unified_minus_Fixed75_p': p_uni_f75['p'],
                'Gate_use_J_rate': g_rate,
            })

            # Sensitivity grid rows
            for tf in grid_flips:
                for tr in grid_rhos:
                    g_vals = grid_gaps[(tf, tr)]
                    st_dc = _paired(g_vals, dc_g)
                    st_aj = _paired(g_vals, adp_g)
                    gate_grid_rows.append({
                        'task': task_label, 'bank_type': bank_type, 'case': case, 'budget': B,
                        'tau_flip': tf, 'tau_rho': tr,
                        'Gate_use_J_rate': float(np.mean(grid_pass[(tf, tr)])),
                        'Gap_mean': float(np.mean(g_vals)),
                        'diff_vs_DirectCal': st_dc['diff'], 'p_vs_DirectCal': st_dc['p'],
                        'diff_vs_AdaptJ': st_aj['diff'], 'p_vs_AdaptJ': st_aj['p'],
                    })

    # ---------- Part A: All 10 Archived Tasks ----------
    for task_label, run_name, case, bank_type, cal_raw_tag in ARCHIVED_TASKS:
        print(f'[Phase 1] Evaluating {task_label} ({run_name}/{case})...', flush=True)
        rdir = RUNS / run_name
        proto = read(rdir / 'protocol.json')['contract']['config']
        case_cfg = proto['cases'][case]
        panel = case_cfg['panel']
        inf_conf = proto['inference']
        scale_edges = tuple(proto['feature_schema']['scale_edges'])
        primary_reg = proto['primary_regime']
        reg_cfg = deepcopy(proto['regimes'][primary_reg])
        cal_corr_kw = {
            'draws': int(proto.get('cal_correction', {}).get('draws', 128)),
            'minimum_groups': int(proto.get('cal_correction', {}).get('minimum_groups', 20)),
            'minimum_valid_draws': int(proto.get('cal_correction', {}).get('minimum_valid_draws', 20)),
            'common_shift_shrinkage': bool(proto.get('cal_correction', {}).get('common_shift_shrinkage', True)),
        }

        ds_src = read(rdir / 'datasets' / case / 'Source.json.gz')
        ds_cal = read(rdir / 'datasets' / case / 'Cal.json.gz')
        src_sm_arr, src_lg_arr = _per_image_scale_counts(ds_src, panel)
        cal_sm_arr, cal_lg_arr = _per_image_scale_counts(ds_cal, panel)
        src_sm_tot, src_lg_tot = int(src_sm_arr.sum()), int(src_lg_arr.sum())
        f_src = build_features(ds_src, proto['feature_schema'], panel, proto['feature_mode'])
        f_cal = build_features(ds_cal, proto['feature_schema'], panel, proto['feature_mode'])
        n_cal_pool = len(ds_cal['images'])

        ma = pd.read_csv(rdir / 'tables' / case / 'MODEL_AP.csv')
        wd = pd.read_csv(rdir / 'tables' / case / 'WEIGHT_DIAGNOSTICS.csv')
        models = sorted(ma['model'].unique().tolist())
        budgets = sorted(int(b) for b in ma['budget'].unique())
        recs_all = load_designs(rdir, case)['records']

        # Target AP map from archived MODEL_AP.csv (exact!)
        t_series = ma.groupby('model')['target_AP'].first()
        target_ap = {m: float(t_series[m]) for m in models}

        # Build Cal matched packs (and Source matched packs only if needed for observed-panel Gate Rule 2 on missing-class draws)
        cal_packs = None
        src_packs = None
        if cal_raw_tag is not None:
            cal_mapping = case_cfg['target_prediction_map']
            cal_packs = {
                m: _get_or_build_pack(
                    cache_dir, cal_raw_tag, f'{task_label}_cal', ds_cal, specs[m], paths, inf_conf,
                    cal_mapping, panel, scale_edges
                )
                for m in models
            }

        per_budget_records: dict[int, list[dict]] = {}
        for B in budgets:
            sub_recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == B]
            sub_ma = ma[(ma['budget'] == B) & (ma['regime'] == primary_reg)]
            sub_wd = wd[(wd['budget'] == B) & (wd['regime'] == primary_reg) & (wd['method'] == 'Controlled_J')]
            if sub_ma.empty:
                sub_ma = ma[ma['budget'] == B]
                sub_wd = wd[(wd['budget'] == B) & (wd['method'] == 'Controlled_J')]
            j_fb_by_rep = dict(zip(sub_wd['rep'].astype(int), (sub_wd['fallback'].astype(str) == 'none')))

            b_list = []
            max_dc_diff = 0.0
            for rec in sub_recs:
                rep = int(rec['rep'])
                ix = np.asarray(rec['indices'], int)
                sub_cal = feat_take(f_cal, ix)
                wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)
                g_rep = sub_ma[sub_ma['rep'] == rep]
                piv = g_rep.pivot(index='model', columns='method', values='proxy_AP')

                ap_unw = {m: float(piv.loc[m, 'Unweighted']) for m in models}
                ap_m = {m: float(piv.loc[m, 'Controlled_M']) for m in models}
                ap_j = {m: float(piv.loc[m, 'Controlled_J']) for m in models}
                j_feas = bool(j_fb_by_rep.get(rep, False))

                if cal_packs is not None:
                    direct_full = _ap_map(cal_packs, wcal, panel)
                    d_ok = all(np.isfinite(list(direct_full.values())))
                    # Automatic integrity check against archived DirectCal when evaluable
                    if d_ok and 'DirectCal' in piv.columns:
                        arch_dc = {m: float(piv.loc[m, 'DirectCal']) for m in models}
                        if not np.allclose([arch_dc[m] for m in models], [ap_unw[m] for m in models], atol=1e-9):
                            max_dc_diff = max(max_dc_diff, max(abs(direct_full[m] - arch_dc[m]) for m in models))
                else:
                    # UAVDT: use archived DirectCal directly
                    arch_dc = {m: float(piv.loc[m, 'DirectCal']) for m in models}
                    d_ok = not np.allclose([arch_dc[m] for m in models], [ap_unw[m] for m in models], atol=1e-9)
                    direct_full = arch_dc

                # Observed-panel scores for Gate Rule 2 (strictly Source + Cal!)
                if d_ok:
                    cal_obs, pj_obs, pu_obs = direct_full, ap_j, ap_unw
                elif cal_packs is not None and case.startswith('coco_'):
                    # Rare-class missing in B=64/128 Cal draw: evaluate Rule 2 on the observed Cal classes!
                    obs_panel = _observed_panel_in_cal(cal_packs, wcal, panel)
                    if obs_panel:
                        if src_packs is None:
                            src_mapping = case_cfg['source_map']
                            src_packs = {
                                m: _get_or_build_pack(
                                    cache_dir, 'shared_coco_source', f'{task_label}_src', ds_src, specs[m],
                                    paths, inf_conf, src_mapping, panel, scale_edges
                                )
                                for m in models
                            }
                        cands, _, _ = fit_candidates(f_src, sub_cal, reg_cfg, seed=rec['seed'],
                                                     include_ess_ablation=False, include_extended=False)
                        wj = cands['Controlled_J']['weights']
                        w_unw = np.ones(len(f_src['ids']), float)
                        cal_obs = _ap_map(cal_packs, wcal, obs_panel)
                        pj_obs = _ap_map(src_packs, wj, obs_panel)
                        pu_obs = _ap_map(src_packs, w_unw, obs_panel)
                    else:
                        cal_obs = pj_obs = pu_obs = None
                else:
                    cal_obs = pj_obs = pu_obs = None

                b_list.append({
                    'rep': rep,
                    'seed': int(rec['seed']),
                    'ix': ix,
                    'groups': sub_cal['groups'],
                    'src_sm': src_sm_tot,
                    'src_lg': src_lg_tot,
                    'cal_sm': int(cal_sm_arr[ix].sum()),
                    'cal_lg': int(cal_lg_arr[ix].sum()),
                    'ap_unw': ap_unw,
                    'ap_m': ap_m,
                    'ap_j': ap_j,
                    'direct_full': direct_full,
                    'direct_ok': d_ok,
                    'j_feasible': j_feas,
                    'cal_scores_obs': cal_obs,
                    'proxy_j_scores_obs': pj_obs,
                    'proxy_unw_scores_obs': pu_obs,
                })
            if max_dc_diff > 1e-2:
                print(f'  [WARN] {task_label} B={B}: DirectCal max diff vs archive = {max_dc_diff:.4f}', flush=True)
            else:
                print(f'  [OK] {task_label} B={B}: n={len(b_list)}, DirectCal max diff={max_dc_diff:.5f}', flush=True)
            per_budget_records[B] = b_list

        _eval_task_bundle(
            task_label, bank_type, case, budgets, models, target_ap,
            per_budget_records, cal_packs,
            (cache_dir / 'packs' / f'{task_label}_cal') if cal_packs is not None else None,
            src_packs, panel, cal_corr_kw,
        )

    # ---------- Part B: S02 9-Family Zero-Resolution-Duplication Heterogeneous Bank (ExDark & VOC) ----------
    s2 = RUNS / 'stage2_multidomain_12m_20261203_221600'
    s2_conf = read(s2 / 'protocol.json')['contract']['config']
    uns6 = [sp['id'] for sp in read(ROOT / 'configs/models_unseen_stage3.json')['coco']]
    fam9_models = sorted(STAGE2_I800_IDS + uns6)
    s2_inf = s2_conf['inference']
    s2_se = tuple(s2_conf['feature_schema']['scale_edges'])
    s2_reg = deepcopy(s2_conf['regimes'][s2_conf['primary_regime']])
    s2_corr_kw = {
        'draws': int(s2_conf.get('cal_correction', {}).get('draws', 128)),
        'minimum_groups': int(s2_conf.get('cal_correction', {}).get('minimum_groups', 20)),
        'minimum_valid_draws': int(s2_conf.get('cal_correction', {}).get('minimum_valid_draws', 20)),
        'common_shift_shrinkage': bool(s2_conf.get('cal_correction', {}).get('common_shift_shrinkage', True)),
    }

    for task_label, case, cal_raw_tag, eval_raw_tag in (
        ('Stage5A_9Fam_ExDark', 'coco_exdark', 'exdark_cal', 'exdark_eval'),
        ('Stage5A_9Fam_VOC', 'coco_voc2007', 'voc_cal', 'voc_eval'),
    ):
        print(f'[Phase 1] Evaluating {task_label} (9-family zero-res-dup bank)...', flush=True)
        case_cfg = s2_conf['cases'][case]
        panel = case_cfg['panel']
        ds_src = read(s2 / 'datasets' / case / 'Source.json.gz')
        ds_cal = read(s2 / 'datasets' / case / 'Cal.json.gz')
        ds_ev = read(s2 / 'datasets' / case / 'Eval.json.gz')
        src_sm_arr, src_lg_arr = _per_image_scale_counts(ds_src, panel)
        cal_sm_arr, cal_lg_arr = _per_image_scale_counts(ds_cal, panel)
        src_sm_tot, src_lg_tot = int(src_sm_arr.sum()), int(src_lg_arr.sum())
        f_src = build_features(ds_src, s2_conf['feature_schema'], panel, s2_conf['feature_mode'])
        f_cal = build_features(ds_cal, s2_conf['feature_schema'], panel, s2_conf['feature_mode'])
        n_cal_pool = len(ds_cal['images'])
        w_src_unw = np.ones(len(f_src['ids']), float)

        src_packs = {
            m: _get_or_build_pack(
                cache_dir, 'shared_coco_source', f'fam9_{case}_src', ds_src, specs[m],
                paths, s2_inf, case_cfg['source_map'], panel, s2_se
            )
            for m in fam9_models
        }
        cal_packs = {
            m: _get_or_build_pack(
                cache_dir, cal_raw_tag, f'fam9_{case}_cal', ds_cal, specs[m],
                paths, s2_inf, case_cfg['target_prediction_map'], panel, s2_se
            )
            for m in fam9_models
        }
        # Target Eval AP: reuse Stage 2 MODEL_AP.csv for the 3 i800 models + exact eval packs for the 6 unseen models
        s2_ma = pd.read_csv(s2 / 'tables' / case / 'MODEL_AP.csv')
        s2_t = s2_ma.groupby('model')['target_AP'].first()
        target_ap = {m: float(s2_t[m]) for m in STAGE2_I800_IDS}
        w_ev = np.ones(len(ds_ev['images']), float)
        for m in uns6:
            ep = _get_or_build_pack(
                cache_dir, eval_raw_tag, f'fam9_{case}_eval', ds_ev, specs[m],
                paths, s2_inf, case_cfg['target_prediction_map'], panel, s2_se
            )
            target_ap[m] = float(weighted_ap(ep, w_ev, area='all', panel=panel)['ap'])

        ap_unw_9 = _ap_map(src_packs, w_src_unw, panel)
        recs_all = load_designs(s2, case)['records']
        budgets = [64, 128, 256, 512]
        per_budget_records = {}
        for B in budgets:
            sub_recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == B]
            b_list = []
            for rec in sub_recs:
                ix = np.asarray(rec['indices'], int)
                sub_cal = feat_take(f_cal, ix)
                wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)
                cands, _, _ = fit_candidates(f_src, sub_cal, s2_reg, seed=rec['seed'],
                                             include_ess_ablation=False, include_extended=False)
                wm = cands['Controlled_M']['weights']
                wj = cands['Controlled_J']['weights']
                j_feas = cands['Controlled_J'].get('fallback') == 'none'
                ap_m = _ap_map(src_packs, wm, panel)
                ap_j = _ap_map(src_packs, wj, panel)
                direct_full = _ap_map(cal_packs, wcal, panel)
                d_ok = all(np.isfinite(list(direct_full.values())))
                if d_ok:
                    cal_obs, pj_obs, pu_obs = direct_full, ap_j, ap_unw_9
                else:
                    obs_panel = _observed_panel_in_cal(cal_packs, wcal, panel)
                    if obs_panel:
                        cal_obs = _ap_map(cal_packs, wcal, obs_panel)
                        pj_obs = _ap_map(src_packs, wj, obs_panel)
                        pu_obs = _ap_map(src_packs, w_src_unw, obs_panel)
                    else:
                        cal_obs = pj_obs = pu_obs = None
                b_list.append({
                    'rep': int(rec['rep']),
                    'seed': int(rec['seed']),
                    'ix': ix,
                    'groups': sub_cal['groups'],
                    'src_sm': src_sm_tot,
                    'src_lg': src_lg_tot,
                    'cal_sm': int(cal_sm_arr[ix].sum()),
                    'cal_lg': int(cal_lg_arr[ix].sum()),
                    'ap_unw': ap_unw_9,
                    'ap_m': ap_m,
                    'ap_j': ap_j,
                    'direct_full': direct_full,
                    'direct_ok': d_ok,
                    'j_feasible': j_feas,
                    'cal_scores_obs': cal_obs,
                    'proxy_j_scores_obs': pj_obs,
                    'proxy_unw_scores_obs': pu_obs,
                })
            per_budget_records[B] = b_list
            print(f'  [OK] {task_label} B={B}: n={len(b_list)}', flush=True)

        _eval_task_bundle(
            task_label, '9fam_heterogeneous', case, budgets, fam9_models, target_ap,
            per_budget_records, cal_packs, cache_dir / 'packs' / f'fam9_{case}_cal',
            src_packs, panel, s2_corr_kw,
        )

    write_csv(out_dir / 'STAGE8_UNIFIED_ALL_TASKS_SUMMARY.csv', all_summary)
    write_csv(out_dir / 'STAGE8_UNIFIED_ALL_TASKS_PAIRED.csv', all_paired)
    write_csv(out_dir / 'STAGE8A_PRE_EVAL_GATE_DIAGNOSTICS.csv', gate_diag_rows)
    write_csv(out_dir / 'STAGE8A_GATE_SENSITIVITY_GRID.csv', gate_grid_rows)
    write_csv(out_dir / 'STAGE8B_ADAPTIVE_BUDGET_SAFETY.csv', budget_safety_rows)
    write_csv(out_dir / 'STAGE8D_HARD_SELECTION_SUMMARY.csv', sel_summary)
    write_csv(out_dir / 'STAGE8D_HARD_SELECTION_PAIRED.csv', sel_paired)
    print(f'[Phase 1] Complete in {(time.time() - t_start) / 60.0:.1f} min!', flush=True)


# ------------------------------------------------------------------ Phase 2: Stage 8C Controlled Mechanism
def run_phase_mechanism(out_dir: Path):
    print('[Phase 2] Running Stage 8C Controlled 2x2 Appearance vs. Composition Shift Mechanism...', flush=True)
    t_start = time.time()
    cache_dir = out_dir / '_tmp_cache'
    paths = read(ROOT / 'configs/paths.json')
    specs = _load_specs_map()

    s2 = RUNS / 'stage2_multidomain_12m_20261203_221600'
    s2_conf = read(s2 / 'protocol.json')['contract']['config']
    case_cfg = s2_conf['cases']['coco_exdark']
    panel = case_cfg['panel']
    inf_conf = s2_conf['inference']
    scale_edges = tuple(s2_conf['feature_schema']['scale_edges'])
    reg_cfg = deepcopy(s2_conf['regimes'][s2_conf['primary_regime']])

    pre12 = [sp['id'] for sp in read(ROOT / 'configs/models_pretrained_12m.json')['coco']]
    scr12 = [sp['id'] for sp in read(ROOT / 'configs/models_coco_from_scratch_12m.json')['coco']]
    banks = [('Pretrained_12m', pre12), ('FromScratch_12m', scr12)]

    sub_ds, stratum_map, override_maps = _build_stage8c_subset_and_images(cache_dir, paths)
    imgs_sorted = sorted(sub_ds['images'], key=lambda x: x['id'])
    n_imgs = len(imgs_sorted)
    img_ids = [int(im['id']) for im in imgs_sorted]
    strata_arr = np.array([stratum_map[iid] for iid in img_ids])

    # Build L0_Clean packs by subsetting raw shared_coco_source predictions to the exact 500 image IDs!
    ds_exdark_cal = read(s2 / 'datasets/coco_exdark/Cal.json.gz')
    f_sub = build_features(sub_ds, s2_conf['feature_schema'], panel, s2_conf['feature_mode'])
    f_ex_cal = build_features(ds_exdark_cal, s2_conf['feature_schema'], panel, s2_conf['feature_mode'])
    # Fit real Stage-1 Controlled_J weights transferring our 500-image COCO set to ExDark's joint composition!
    cands_ex, _, _ = fit_candidates(f_sub, f_ex_cal, reg_cfg, seed=20261209,
                                    include_ess_ablation=False, include_extended=False)
    w_unw = np.ones(n_imgs, float)
    w_m_ex = cands_ex['Controlled_M']['weights']
    w_j_ex = cands_ex['Controlled_J']['weights']
    j_ex_ok = cands_ex['Controlled_J'].get('fallback') == 'none'
    print(f'  [8C] ExDark composition weights on 500 COCO imgs: J_feasible={j_ex_ok}, '
          f'ESS_ratio={group_ess(w_j_ex, f_sub["groups"])["group_ESS_ratio"]:.3f}', flush=True)

    # Also build packs for all 24 models x 4 levels
    packs_by_lvl: dict[str, dict[str, dict]] = {lvl: {} for lvl, _, _, _ in DARK_LEVELS}
    for lvl_name, _, _, _ in DARK_LEVELS:
        for mid in pre12 + scr12:
            pack_path = cache_dir / 'packs' / f'stage8c_{lvl_name}' / f'{mid}.npz'
            if pack_path.is_file():
                packs_by_lvl[lvl_name][mid] = load_pack(pack_path)
                continue
            if lvl_name == 'L0_Clean':
                # Slice cached shared_coco_source raw predictions directly to sub_ds image_ids
                raw_full = _infer_raw_cached(cache_dir / 'raw', 'shared_coco_source', sub_ds, specs[mid], paths, inf_conf)
                id_set = set(img_ids)
                keep_pos = [i for i, iid in enumerate(raw_full['image_ids']) if int(iid) in id_set]
                boxes, scores, cats, offs = [], [], [], [0]
                for i in keep_pos:
                    s0, s1 = int(raw_full['offsets'][i]), int(raw_full['offsets'][i + 1])
                    boxes.append(raw_full['bbox'][s0:s1])
                    scores.append(raw_full['score'][s0:s1])
                    cats.append(raw_full['category'][s0:s1])
                    offs.append(offs[-1] + (s1 - s0))
                raw = {
                    'image_ids': np.array([int(raw_full['image_ids'][i]) for i in keep_pos], np.int64),
                    'offsets': np.array(offs, np.int64),
                    'bbox': np.concatenate(boxes, axis=0) if boxes else np.zeros((0, 4), np.float32),
                    'score': np.concatenate(scores, axis=0) if scores else np.zeros((0,), np.float32),
                    'category': np.concatenate(cats, axis=0) if cats else np.zeros((0,), np.int32),
                }
            else:
                raw = _infer_raw_cached(
                    cache_dir / 'raw', f'stage8c_{lvl_name}', sub_ds, specs[mid], paths, inf_conf,
                    image_override_map=override_maps[lvl_name],
                )
            preds = raw_to_predictions(raw, case_cfg['source_map'], panel)
            pk = match(
                sub_ds, preds, max_det=inf_conf['max_det'], score_floor=inf_conf['score_floor'],
                ignore_mode=inf_conf['ignore_mode'], input_size=specs[mid]['input_size'],
                scale_edges=scale_edges, architecture=specs[mid]['architecture'],
            )
            save_npz(pack_path, **pk)
            packs_by_lvl[lvl_name][mid] = pk

    overall_rows = []
    stratum_rows = []
    factorial_rows = []
    per_model_rows = []

    strata_names = ['LowN_Small', 'LowN_Large', 'HighN_Small', 'HighN_Large']

    for bank_name, model_ids in banks:
        task = [{'id': bank_name, 'type': 'complete_bank', 'candidates': model_ids}]
        # L0 clean baseline APs
        ap_l0_unw = _ap_map({m: packs_by_lvl['L0_Clean'][m] for m in model_ids}, w_unw, panel)
        ap_l0_m = _ap_map({m: packs_by_lvl['L0_Clean'][m] for m in model_ids}, w_m_ex, panel)
        ap_l0_j = _ap_map({m: packs_by_lvl['L0_Clean'][m] for m in model_ids}, w_j_ex, panel)

        # Stratum-level APs on L0_Clean (using observed classes inside each stratum)
        ap_l0_strata = {}
        stratum_panels = {}
        for st in strata_names:
            wst = (strata_arr == st).astype(float)
            obs_p = _observed_panel_in_cal({m: packs_by_lvl['L0_Clean'][m] for m in model_ids}, wst, panel)
            stratum_panels[st] = obs_p
            ap_l0_strata[st] = _ap_map({m: packs_by_lvl['L0_Clean'][m] for m in model_ids}, wst, obs_p)

        for lvl_name, gain, gamma, noise_std in DARK_LEVELS:
            pks = {m: packs_by_lvl[lvl_name][m] for m in model_ids}
            ap_lk_unw = _ap_map(pks, w_unw, panel)
            ap_lk_ex_comp = _ap_map(pks, w_j_ex, panel)  # Target = Darkened images + ExDark composition!

            for m in model_ids:
                per_model_rows.append({
                    'bank': bank_name, 'model': m, 'architecture': specs[m]['architecture'],
                    'input_size': specs[m]['input_size'], 'level': lvl_name,
                    'gain': gain, 'gamma': gamma, 'noise_std': noise_std,
                    'AP_source_comp': ap_lk_unw[m],
                    'AP_drop_from_L0': ap_lk_unw[m] - ap_l0_unw[m],
                    'AP_exdark_comp': ap_lk_ex_comp[m],
                })

            # Pure appearance shift (TV_composition = 0.0000): compare L0_Clean vs Lk_Dark on IDENTICAL images/boxes
            u_pure_app, _ = bank_utility(ap_l0_unw, ap_lk_unw, task)
            drops = np.array([ap_lk_unw[m] - ap_l0_unw[m] for m in model_ids], float)
            overall_rows.append({
                'bank': bank_name, 'level': lvl_name, 'gain': gain, 'gamma': gamma, 'noise_std': noise_std,
                'TV_composition': 0.0,
                'mean_AP': float(np.mean(list(ap_lk_unw.values()))),
                'mean_AP_drop_from_L0': float(np.mean(drops)),
                'SD_AP_drop_across_models': float(np.std(drops, ddof=1)),
                'pure_appearance_Gap_from_L0': float(u_pure_app['Gap']),
                'pure_appearance_CenteredRMS': float(u_pure_app['CenteredRMS']),
                'pure_appearance_Kendall_tau_b': float(u_pure_app['Kendall_tau_b']),
                'pure_appearance_Top1_Regret': float(u_pure_app['Regret']),
            })

            # Stratum-conditional invariance drift P(AP | N, S) under pure appearance shift
            for st in strata_names:
                wst = (strata_arr == st).astype(float)
                obs_p = stratum_panels[st]
                ap_st_lk = _ap_map(pks, wst, obs_p)
                u_st, _ = bank_utility(ap_l0_strata[st], ap_st_lk, task)
                st_drops = np.array([ap_st_lk[m] - ap_l0_strata[st][m] for m in model_ids], float)
                stratum_rows.append({
                    'bank': bank_name, 'level': lvl_name, 'stratum': st,
                    'n_images': int(np.sum(wst)), 'n_obs_classes': len(obs_p),
                    'mean_AP_L0': float(np.mean(list(ap_l0_strata[st].values()))),
                    'mean_AP_Lk': float(np.mean(list(ap_st_lk.values()))),
                    'mean_AP_drop': float(np.mean(st_drops)),
                    'SD_AP_drop_across_models': float(np.std(st_drops, ddof=1)),
                    'conditional_invariance_Gap_drift': float(u_st['Gap']),
                    'conditional_invariance_CenteredRMS': float(u_st['CenteredRMS']),
                    'conditional_invariance_Kendall_tau_b': float(u_st['Kendall_tau_b']),
                })

            # 2x2 Factorial Replay: Target = (lvl_name, Comp) evaluated by Source-L0 {Unweighted, M, J}
            for comp_tag, target_dict in (
                ('Source_Comp', ap_lk_unw),
                ('ExDark_Comp', ap_lk_ex_comp),
            ):
                u_u, _ = bank_utility(ap_l0_unw, target_dict, task)
                u_m, _ = bank_utility(ap_l0_m, target_dict, task)
                u_j, _ = bank_utility(ap_l0_j, target_dict, task)
                factorial_rows.append({
                    'bank': bank_name, 'target_appearance': lvl_name, 'target_composition': comp_tag,
                    'Unweighted_Gap': float(u_u['Gap']),
                    'Controlled_M_Gap': float(u_m['Gap']),
                    'Controlled_J_Gap': float(u_j['Gap']),
                    'J_minus_Unw_Gap': float(u_j['Gap'] - u_u['Gap']),
                    'J_minus_M_Gap': float(u_j['Gap'] - u_m['Gap']),
                    'Unweighted_Kendall_tau_b': float(u_u['Kendall_tau_b']),
                    'Controlled_J_Kendall_tau_b': float(u_j['Kendall_tau_b']),
                })

    write_csv(out_dir / 'STAGE8C_APPEARANCE_VS_COMPOSITION_OVERALL.csv', overall_rows)
    write_csv(out_dir / 'STAGE8C_STRATUM_CONDITIONAL_DRIFT.csv', stratum_rows)
    write_csv(out_dir / 'STAGE8C_FACTORIAL_2X2_REPLAY.csv', factorial_rows)
    write_csv(out_dir / 'STAGE8C_PER_MODEL_DARK_AP.csv', per_model_rows)
    print(f'[Phase 2] Stage 8C Complete in {time.time() - t_start:.1f}s!', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Stage 8 Unified Protocol & Mechanism Experiments')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--phase', choices=('all', 'cache', 'eval', 'mechanism'), default='all')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.phase in ('all', 'cache'):
        run_phase_cache(args.out)
    if args.phase in ('all', 'eval'):
        run_phase_eval(args.out)
    if args.phase in ('all', 'mechanism'):
        run_phase_mechanism(args.out)
    write_json(
        args.out / 'STAGE8_RUN_META.json',
        {
            'completed_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'phase': args.phase,
            'elapsed_minutes': round((time.time() - t0) / 60.0, 2),
        },
    )
    print(f'[Stage 8] DONE in {(time.time() - t0) / 60.0:.2f} min -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
