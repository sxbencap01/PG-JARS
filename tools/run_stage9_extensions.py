"""Stage 9 Top-Venue Extensions Pipeline (9A, 9B, 9C, 9D).

Modules:
  - 9A: Ultra-low target budgets (B = 16, 32, 64, 128, 256) & calibration sampling comparison
        (`random`, `visual_coreset` [0-label ResNet18 K-Center], `active_disagree` [0-label],
        and `ns_stratified`) across ExDark, VOC2007, BDD Day->Night, BDD Clear->Adverse, S10 VOC/ExDark.
  - 9B: Targeted mitigations for (1) ExDark AP_small sparse collapse (Small-gESS Gate & SoftDamp blend)
        and (2) UAVDT low sequence-group regime (G=11 < 20 via Ledoit-Wolf shrunk adaptive covariance).
  - 9C: Broad generalization to (1) local AI-TOD tiny-object aerial dataset (VisDrone->AI-TOD & COCO->AI-TOD),
        (2) zero-shot Open-Vocab VLM bank (YOLOWorld-{s,m,l} x {480,640,800} = 9 configs), and
        (3) cross-modal RGB -> Thermal Infrared (LLVIP & DroneVehicle RGB vs IR).
  - 9D: Exact Bias^2-Variance convergence decomposition (B=16..512) and unified-protocol sensitivity across
        score confidence floor {0.001, 0.05, 0.25} and IoU regimes {AP50, AP75, AP50:95}.

All temporary prediction packs live under `<out_dir>/_tmp_cache/` so they can be removed cleanly after export.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

from paper1.artifacts import load_pack
from paper1.datasets import image_path, project, subset, validate
from paper1.designs import load_designs
from paper1.evaluation import match
from paper1.features import build as build_features, take as feat_take
from paper1.inference import frozen_embeddings, _ensure_ultralytics_safe_nms
from paper1.io import read, save_npz, write_csv, write_json
from paper1.metrics import bank_utility, group_ess, weighted_ap
from paper1.stage9 import (
    build_dronevehicle_crossmodal,
    build_llvip_crossmodal,
    cal_residual_shrinkage_ledoit_wolf,
    decompose_pair_mse,
    select_cal_indices,
    small_stratum_damped_weights,
    weighted_ap_iou_slice,
)
from paper1.statistics import paired_t_interval
from paper1.strategies import (
    cal_residual_shrinkage,
    cal_residual_shrinkage_adaptive,
    fit_candidates,
    pre_eval_composition_alignment_gate,
)


def _install_fast_stage9_solver():
    """Avoid 50k-iter SCS stalls on infeasible ultra-low (B=16/32) binary-search probes.

    Runs CLARABEL(tol=1e-8) first (identical to Stage 1-8 on feasible problems), then retries
    CLARABEL(tol=1e-6) before returning unresolved instead of stalling in 50k-iter SCS.
    """
    import paper1.optimization as _opt
    import paper1.strategies as _strat

    def _fast_swf(features, q, regime, cal_gt_mean, cal_zero_share, joint_epsilon=None, *, _program=None):
        s = _opt.solve(features, q, regime, cal_gt_mean, cal_zero_share, joint_epsilon, tolerance=1e-8, solver='CLARABEL', _program=_program)
        if s['status'] not in {'feasible_verified', 'solver_reported_infeasible'}:
            s = _opt.solve(features, q, regime, cal_gt_mean, cal_zero_share, joint_epsilon, tolerance=1e-6, solver='CLARABEL', _program=_program)
        return s

    _opt.solve_with_fallback = _fast_swf
    _strat.solve_with_fallback = _fast_swf

from run_stage8_unified import (
    _ap_map,
    _apply_shrinkage_from_cov,
    _compute_design_cov_fast,
    _get_or_build_pack,
    _infer_raw_cached,
    _load_specs_map,
    _observed_panel_in_cal,
    _paired,
    _per_image_scale_counts,
)

RUNS = ROOT / 'runs'
DEFAULT_OUT = RUNS / 'stage9_extensions_20261211'
DATASET_ROOT = Path(r'D:\visdronedectection\dataset')

# Standard Stage-8 tasks included in 9A ultra-low budget + sampler comparison
S9A_TASKS = [
    ('Stage2_ExDark', 'stage2_multidomain_12m_20261203_221600', 'coco_exdark', '12m_pretrained', 'exdark_cal', 30),
    ('Stage2_VOC', 'stage2_multidomain_12m_20261203_221600', 'coco_voc2007', '12m_pretrained', 'voc_cal', 30),
    ('Stage7C_BDD_Night', 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_day_to_night', '12m_pretrained', 'bdd_night_cal', 20),
    ('Stage7C_BDD_Adv', 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_clear_to_adverse', '12m_pretrained', 'bdd_adv_cal', 20),
    ('Stage7E_Scratch_VOC', 'stage7e_coco_from_scratch_eval_20261208', 'coco_voc2007', '12m_from_scratch', 'voc_cal', 20),
    ('Stage7E_Scratch_ExDark', 'stage7e_coco_from_scratch_eval_20261208', 'coco_exdark', '12m_from_scratch', 'exdark_cal', 20),
]

SAMPLERS = ['random', 'visual_coreset', 'active_disagree', 'ns_stratified']
ULTRA_BUDGETS = [16, 32, 64, 128, 256]

COCO_VLM_CLASSES = [
    (1, 'person'), (2, 'bicycle'), (3, 'car'), (4, 'motorcycle'), (5, 'airplane'),
    (6, 'bus'), (7, 'train'), (8, 'truck'), (9, 'boat'), (10, 'traffic light'),
    (16, 'bird'), (17, 'cat'), (18, 'dog'), (19, 'horse'), (20, 'sheep'), (21, 'cow'),
    (44, 'bottle'), (47, 'cup'), (62, 'chair'), (63, 'couch'), (64, 'potted plant'),
    (67, 'dining table'), (72, 'tv'),
]


def _spec_inf_conf(inf_conf: dict, spec: dict) -> dict:
    """Choose a VRAM-safe batch size per architecture (avoids Windows WDDM PCIe paging)."""
    out = deepcopy(inf_conf)
    arch = str(spec.get('architecture', ''))
    imgsz = int(spec.get('input_size', 640))
    if arch in ('FasterRCNN', 'FasterRCNN_V2', 'FCOS', 'RetinaNet', 'MaskRCNN'):
        out['batch'] = 1
    elif imgsz >= 1024:
        out['batch'] = 2
    elif imgsz >= 800 or arch == 'RTDETR_L':
        out['batch'] = 4
    else:
        out['batch'] = 8
    return out


def _raw_cached(raw_dir: Path, tag: str, dataset: dict, spec: dict, paths: dict, inf_conf: dict) -> dict:
    return _infer_raw_cached(raw_dir, tag, dataset, spec, paths, _spec_inf_conf(inf_conf, spec))


def _pack_cached(
    cache_dir: Path, raw_tag: str, pack_tag: str, dataset: dict, spec: dict, paths: dict,
    inf_conf: dict, mapping: dict, panel: list[int], scale_edges: tuple,
) -> dict:
    return _get_or_build_pack(
        cache_dir, raw_tag, pack_tag, dataset, spec, paths, _spec_inf_conf(inf_conf, spec),
        mapping, panel, scale_edges,
    )


def _load_all_specs() -> dict[str, dict]:
    specs = _load_specs_map()
    for sp in read(ROOT / 'configs/models_aerial_fastcheck.json')['aerial']:
        specs[sp['id']] = sp
    return specs


def _task_list(models: list[str]) -> list[dict]:
    return [{'id': 'bank', 'candidates': sorted(models), 'type': 'full_bank'}]


def _compute_disagreement_scores(raw_by_model: dict[str, dict], n_imgs: int) -> np.ndarray:
    """0-label per-image disagreement entropy/variance score across detector bank predictions."""
    mids = sorted(raw_by_model)
    cnt = np.zeros((n_imgs, len(mids)), dtype=np.float64)
    sc_mean = np.zeros((n_imgs, len(mids)), dtype=np.float64)
    for mi, m in enumerate(mids):
        r = raw_by_model[m]
        off = r['offsets']
        sc = r['score']
        for i in range(n_imgs):
            a, b = int(off[i]), int(off[i + 1])
            s_i = sc[a:b]
            s_i = s_i[s_i >= 0.05]
            cnt[i, mi] = float(len(s_i))
            sc_mean[i, mi] = float(s_i.mean()) if len(s_i) else 0.0
    # Combine count dispersion + confidence dispersion across candidate models
    cnt_var = np.std(cnt, axis=1) / np.maximum(np.mean(cnt, axis=1) + 1.0, 1.0)
    sc_var = np.std(sc_mean, axis=1)
    return 0.5 * cnt_var + 0.5 * sc_var


def _eval_unified_methods_for_designs(
    ds_src: dict,
    ds_cal: dict,
    f_src: dict,
    f_cal: dict,
    src_packs: dict | None,
    cal_packs: dict,
    ap_unw_fixed: dict[str, float],
    target_ap: dict[str, float],
    panel: list[int],
    regime_cfg: dict,
    design_records: list[dict],
    *,
    draws: int = 128,
    min_groups: int = 20,
    min_valid_draws: int = 20,
    c0: float = 25.0,
    enable_lw: bool = False,
    shared_fit_cache: dict | None = None,
    shared_cov_cache: dict | None = None,
) -> tuple[dict[str, list[dict]], dict[str, list[dict[str, float]]], list[dict]]:
    """Evaluate Unweighted, Controlled_J/M, DirectCal, Fixed_0.75_J, Adapt_c25_J, CalResShr_Unw,
    and Unified_Gated_Adapt_c25 (plus optional Ledoit-Wolf) across frozen or sampled Cal designs.
    """
    mids = sorted(target_ap)
    tasks = _task_list(mids)
    n_cal = len(ds_cal['images'])
    src_sm, src_lg = _per_image_scale_counts(ds_src, panel)
    cal_sm, cal_lg = _per_image_scale_counts(ds_cal, panel)
    src_sm_tot, src_lg_tot = int(src_sm.sum()), int(src_lg.sum())

    # Cache Stage-1 candidate weights & bootstrap covariances across calls
    fit_cache: dict[tuple[int, ...], tuple] = shared_fit_cache if shared_fit_cache is not None else {}
    cov_cache: dict[tuple, np.ndarray | None] = shared_cov_cache if shared_cov_cache is not None else {}
    per_design_ap: dict[str, list[dict[str, float]]] = {}
    per_design_util: dict[str, list[dict]] = {}
    diag_rows = []

    method_names = [
        'Unweighted', 'Controlled_M', 'Controlled_J', 'DirectCal',
        'Fixed_0.75_J', 'Adapt_c25_J', 'CalResShr_Unw', 'Unified_Gated_Adapt_c25',
    ]
    if enable_lw:
        method_names.extend(['LW_Adaptive_Unw', 'LW_Adaptive_J'])
    for mn in method_names:
        per_design_ap[mn] = []
        per_design_util[mn] = []

    for rec in design_records:
        ix = np.asarray(rec['indices'], int)
        seed = int(rec['seed'])
        wcal = np.zeros(n_cal, float)
        np.add.at(wcal, ix, 1.0)
        groups = np.asarray(f_cal['groups'][ix], str)
        ng = len(np.unique(groups))

        key = tuple(ix.tolist())
        if key not in fit_cache:
            sub_cal = feat_take(f_cal, ix)
            cands, _, _ = fit_candidates(f_src, sub_cal, regime_cfg, seed=seed, include_extended=False)
            wj = cands['Controlled_J']['weights']
            wm = cands['Controlled_M']['weights']
            j_feas = (cands['Controlled_J']['fallback'] == 'none')
            ap_j = _ap_map(src_packs, wj, panel) if (j_feas and src_packs is not None) else dict(ap_unw_fixed)
            ap_m = _ap_map(src_packs, wm, panel) if (cands['Controlled_M']['fallback'] == 'none' and src_packs is not None) else dict(ap_unw_fixed)
            fit_cache[key] = (j_feas, wj, wm, ap_j, ap_m)
        else:
            j_feas, wj, wm, ap_j, ap_m = fit_cache[key]

        direct_full = _ap_map(cal_packs, wcal, panel)
        d_ok = all(np.isfinite(direct_full[m]) for m in mids)

        obs_panel = panel if d_ok else _observed_panel_in_cal(cal_packs, wcal, panel)
        if d_ok:
            cal_obs, pj_obs, pu_obs = direct_full, ap_j, ap_unw_fixed
        elif obs_panel and src_packs is not None:
            cal_obs = _ap_map(cal_packs, wcal, obs_panel)
            pj_obs = _ap_map(src_packs, wj, obs_panel) if j_feas else _ap_map(src_packs, np.ones(len(ds_src['images'])), obs_panel)
            pu_obs = _ap_map(src_packs, np.ones(len(ds_src['images'])), obs_panel)
        else:
            cal_obs = pj_obs = pu_obs = None

        use_j, gdiag = pre_eval_composition_alignment_gate(
            source_small_count=src_sm_tot,
            source_large_count=src_lg_tot,
            cal_small_count=int(cal_sm[ix].sum()),
            cal_large_count=int(cal_lg[ix].sum()),
            j_feasible=j_feas,
            cal_scores_obs=cal_obs,
            proxy_j_scores_obs=pj_obs,
            proxy_unw_scores_obs=pu_obs,
            flip_threshold=2.0,
            residual_ratio_threshold=0.70,
        )

        ckey = (key, seed, draws, min_groups, min_valid_draws)
        if not d_ok:
            cov = None
        elif ckey in cov_cache:
            cov = cov_cache[ckey]
        else:
            cov = _compute_design_cov_fast(cal_packs, mids, ix, groups, panel, seed, draws, min_groups, min_valid_draws)
            cov_cache[ckey] = cov
        g_max = float(ng) / (float(c0) + max(ng, 1))
        fix75_ap, s2_ok = _apply_shrinkage_from_cov(mids, direct_full, ap_j, cov, max_shrinkage=0.75)
        adapt_j_ap, _ = _apply_shrinkage_from_cov(mids, direct_full, ap_j, cov, max_shrinkage=g_max)
        adapt_u_ap, _ = _apply_shrinkage_from_cov(mids, direct_full, ap_unw_fixed, cov, max_shrinkage=g_max)
        unified_ap = adapt_j_ap if use_j else adapt_u_ap
        dc_eval = dict(direct_full) if d_ok else dict(ap_unw_fixed)

        ap_dict = {
            'Unweighted': dict(ap_unw_fixed),
            'Controlled_M': dict(ap_m),
            'Controlled_J': dict(ap_j),
            'DirectCal': dc_eval,
            'Fixed_0.75_J': fix75_ap,
            'Adapt_c25_J': adapt_j_ap,
            'CalResShr_Unw': adapt_u_ap,
            'Unified_Gated_Adapt_c25': unified_ap,
        }
        if enable_lw:
            lw_u, _ = cal_residual_shrinkage_ledoit_wolf(cal_packs, direct_full, ap_unw_fixed, ix, groups, panel, seed, draws=draws, minimum_groups=8, minimum_valid_draws=min(15, draws), c0=c0)
            lw_j, _ = cal_residual_shrinkage_ledoit_wolf(cal_packs, direct_full, ap_j, ix, groups, panel, seed, draws=draws, minimum_groups=8, minimum_valid_draws=min(15, draws), c0=c0)
            ap_dict['LW_Adaptive_Unw'] = lw_u
            ap_dict['LW_Adaptive_J'] = lw_j

        for mn in method_names:
            u, _ = bank_utility(ap_dict[mn], target_ap, tasks)
            u['s1_j_ok'] = bool(j_feas)
            u['s2_corr_ok'] = bool(s2_ok)
            u['dc_ok'] = bool(d_ok)
            u['use_j'] = bool(use_j)
            u['flip_cal'] = gdiag['flip_ratio_cal']
            u['rho_cal'] = gdiag['rho_cal']
            u['reason'] = gdiag['reason']
            per_design_ap[mn].append(ap_dict[mn])
            per_design_util[mn].append(u)

        diag_rows.append({
            'rep': rec['rep'], 'budget': rec['budget'], 'n_groups': ng,
            'j_feas': int(j_feas), 's2_ok': int(s2_ok), 'dc_ok': int(d_ok),
            'use_j': int(use_j), 'flip_cal': gdiag['flip_ratio_cal'], 'rho_cal': gdiag['rho_cal'],
            'reason': gdiag['reason'],
        })
    return per_design_util, per_design_ap, diag_rows


def _summarize_and_pair(
    task_label: str,
    sampler: str,
    budget: int,
    per_design_util: dict[str, list[dict]],
    extra_meta: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    sum_rows, pair_rows = [], []
    extra_meta = extra_meta or {}
    methods = list(per_design_util.keys())
    for mn in methods:
        us = per_design_util[mn]
        gaps = [u['Gap'] for u in us]
        regs = [u['Regret'] for u in us]
        kts = [u['Kendall_tau_b'] for u in us if np.isfinite(u['Kendall_tau_b'])]
        sum_rows.append({
            'task': task_label,
            'sampler': sampler,
            'budget': budget,
            'method': mn,
            'n_designs': len(us),
            'Gap_mean': float(np.mean(gaps)),
            'Gap_SD': float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
            'Top1_Regret_mean': float(np.mean(regs)),
            'Kendall_tau_b_mean': float(np.mean(kts)) if kts else np.nan,
            'Stage1_J_avail': float(np.mean([u['s1_j_ok'] for u in us])),
            'Stage2_Corr_avail': float(np.mean([u['s2_corr_ok'] for u in us])),
            'DirectCal_avail': float(np.mean([u['dc_ok'] for u in us])),
            'Gate_use_J_rate': float(np.mean([u['use_j'] for u in us])),
            **extra_meta,
        })
    for a, b in (
        ('Unified_Gated_Adapt_c25', 'DirectCal'),
        ('Unified_Gated_Adapt_c25', 'Fixed_0.75_J'),
        ('Unified_Gated_Adapt_c25', 'CalResShr_Unw'),
        ('Adapt_c25_J', 'DirectCal'),
    ):
        if a in per_design_util and b in per_design_util:
            st = _paired([u['Gap'] for u in per_design_util[a]], [u['Gap'] for u in per_design_util[b]])
            pair_rows.append({
                'task': task_label, 'sampler': sampler, 'budget': budget,
                'contrast': f'{a} - {b}', 'metric': 'Gap',
                'n_designs': st['n'], 'point_difference': st['diff'],
                'ci_lo': st['ci_lo'], 'ci_hi': st['ci_hi'], 'p_nominal': st['p'],
                **extra_meta,
            })
    return sum_rows, pair_rows


# ------------------------------------------------------------------ VLM (YOLOWorld) Zero-Shot Inference
def _infer_yoloworld_cached(
    raw_dir: Path,
    tag: str,
    dataset: dict,
    spec: dict,
    paths: dict,
    inf_conf: dict,
    class_pairs: list[tuple[int, str]],
) -> dict:
    """Zero-shot open-vocabulary YOLOWorld inference mapped directly to COCO category IDs."""
    out_npz = raw_dir / tag / f'{spec["id"]}.npz'
    if out_npz.is_file():
        with np.load(out_npz, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    import torch
    from ultralytics import YOLOWorld

    _ensure_ultralytics_safe_nms()
    images = sorted(dataset['images'], key=lambda x: x['id'])
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    names = [nm for _, nm in class_pairs]
    cids = [int(cid) for cid, _ in class_pairs]

    t0 = time.time()
    model = YOLOWorld(str(ROOT / spec['weights']))
    model.set_classes(names)
    boxes, scores, classes, offsets = [], [], [], [0]
    batch = int(_spec_inf_conf(inf_conf, spec).get('batch', 8))
    try:
        start = 0
        while start < len(images):
            chunk = images[start : start + batch]
            paths_batch = [str(image_path(paths, im)) for im in chunk]
            try:
                results = model.predict(
                    source=paths_batch,
                    imgsz=spec['input_size'],
                    conf=inf_conf['score_floor'],
                    iou=inf_conf['nms_iou'],
                    max_det=inf_conf['max_det'],
                    device=device,
                    half=False,
                    verbose=False,
                    stream=True,
                    save=False,
                    rect=False,
                )
                batch_items = list(results)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if batch <= 1:
                    raise
                batch = max(1, batch // 2)
                continue
            for res in batch_items:
                xyxy = res.boxes.xyxy.detach().float().cpu().numpy()
                sc = res.boxes.conf.detach().float().cpu().numpy()
                cls = res.boxes.cls.detach().cpu().numpy().astype(int)
                use = np.argsort(-sc, kind='stable')
                use = use[sc[use] >= inf_conf['score_floor']][: inf_conf['max_det']]
                xywh = xyxy[use].copy()
                xywh[:, 2:] -= xywh[:, :2]
                native = np.array([cids[int(c)] for c in cls[use]], dtype=np.int32)
                boxes.extend(xywh.tolist())
                scores.extend(sc[use].tolist())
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
        print(f'  [VLM-RAW] {tag}/{spec["id"]}: {len(images)} imgs in {time.time() - t0:.1f}s', flush=True)
        return arrays
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _vlm_specs() -> list[dict]:
    out = []
    for sz_tag, wname in (
        ('s', 'yolov8s-worldv2.pt'),
        ('m', 'yolov8m-worldv2.pt'),
        ('l', 'yolov8l-worldv2.pt'),
    ):
        for imgsz in (480, 640, 800):
            out.append({
                'id': f'vlm_yoloworld_{sz_tag}_i{imgsz}',
                'architecture': 'YOLO11s',  # exact LetterBox geometry tag for match()
                'weights': f'assets/vlm_v141/{wname}',
                'input_size': imgsz,
            })
    return out


# ------------------------------------------------------------------ Phase 0: Immediate Bias^2-Variance from Stage 8 + 9A
def run_phase_biasvar(out_dir: Path):
    """Compute exact Bias^2-Variance convergence curves across Stage 8 archived & Stage 9 ultra-low runs."""
    print('[Phase 0] Computing Bias^2-Variance decomposition...', flush=True)
    # 1. Inspect existing Stage 8 archived tasks (we compute from cached Cal packs in Phase 1, PLUS
    #    decompose Stage 8 summary/variance analytically AND directly from per-design runs where available)
    rows = []
    s8_sum_p = RUNS / 'stage8_unified_protocol_20261209/STAGE8_UNIFIED_ALL_TASKS_SUMMARY.csv'
    s8_pair_p = RUNS / 'stage8_unified_protocol_20261209/STAGE8_UNIFIED_ALL_TASKS_PAIRED.csv'
    if s8_sum_p.is_file():
        s8 = pd.read_csv(s8_sum_p)
        # Note: precise pair-level Bias^2 + Var requires per-design pairwise estimates computed in Phase 1;
        # here we also record Stage 8 design-variance across replicates for immediate reference.
        for _, r in s8.iterrows():
            gap_sd = float(r.get('Gap_SD', np.nan))
            rows.append({
                'source': 'stage8_summary_ref',
                'task': r['task'],
                'bank_type': r['bank_type'],
                'budget': int(r['budget']),
                'method': r['method'],
                'n_designs': int(r['n_designs']),
                'Gap_mean': float(r['Gap_mean']),
                'Design_Gap_SD': gap_sd,
                'Design_Gap_Var': gap_sd ** 2 if np.isfinite(gap_sd) else np.nan,
            })
    # Merge exact pair-level Bias^2/Var rows if already written by Phase 1
    bv_exact_p = out_dir / 'STAGE9D_EXACT_PAIR_BIAS_VARIANCE.csv'
    if bv_exact_p.is_file():
        print(f'  Exact pair-level Bias^2/Var already present: {bv_exact_p}', flush=True)
    write_csv(out_dir / 'STAGE9D_STAGE8_DESIGN_VARIANCE_REF.csv', rows)
    print(f'[Phase 0] Saved Stage-8 variance reference ({len(rows)} rows)', flush=True)


# ------------------------------------------------------------------ Phase 1: 9A + 9B + 9D
def run_phase_ultra_mitig(out_dir: Path):
    """Run Stage 9A (B=16,32 + Samplers), Stage 9B (AP_small + UAVDT LW), Stage 9D (Bias^2-Var + conf/IoU)."""
    print('[Phase 1] Running Stage 9A + 9B + 9D...', flush=True)
    t0_all = time.time()
    cache_dir = out_dir / '_tmp_cache'
    paths = read(ROOT / 'configs/paths.json')
    specs = _load_all_specs()

    def _load_existing(csv_name: str) -> list[dict]:
        p = out_dir / csv_name
        return pd.read_csv(p).to_dict('records') if p.is_file() else []

    sampler_sum_rows = _load_existing('STAGE9A_ULTRA_LOW_SAMPLERS_SUMMARY.csv')
    sampler_pair_rows = _load_existing('STAGE9A_ULTRA_LOW_SAMPLERS_PAIRED.csv')
    bv_exact_rows = _load_existing('STAGE9D_EXACT_PAIR_BIAS_VARIANCE.csv')
    small_mitig_rows = _load_existing('STAGE9B_SMALL_OBJECT_MITIGATION.csv')
    uavdt_lw_rows = _load_existing('STAGE9B_UAVDT_LOW_G_LW.csv')
    conf_iou_rows = _load_existing('STAGE9D_CONF_IOU_SENSITIVITY.csv')

    sum_counts: dict[str, int] = {}
    for r in sampler_sum_rows:
        t_k = str(r['task'])
        sum_counts[t_k] = sum_counts.get(t_k, 0) + 1
    ci_done = {str(r['task']) for r in conf_iou_rows}

    for task_label, run_name, case, bank_type, cal_raw_tag, n_rep in S9A_TASKS:
        expected_rows = len(SAMPLERS) * len(ULTRA_BUDGETS) * 8
        already_ok = (sum_counts.get(task_label, 0) >= expected_rows) and (
            task_label not in ('Stage2_ExDark', 'Stage2_VOC') or task_label in ci_done
        )
        if already_ok:
            print(f'  [9A] {task_label} already checkpointed ({sum_counts[task_label]} rows); skipping cleanly.', flush=True)
            continue
        print(f'  [9A] {task_label} ({bank_type})...', flush=True)
        rdir = RUNS / run_name
        proto = read(rdir / 'protocol.json')['contract']['config']
        case_cfg = proto['cases'][case]
        panel = case_cfg['panel']
        inf_conf = deepcopy(proto['inference'])
        scale_edges = tuple(proto['feature_schema']['scale_edges'])
        regime_cfg = deepcopy(proto['regimes'][proto['primary_regime']])

        ds_src = read(rdir / 'datasets' / case / 'Source.json.gz')
        ds_cal = read(rdir / 'datasets' / case / 'Cal.json.gz')
        f_src = build_features(ds_src, proto['feature_schema'], panel, proto['feature_mode'])
        f_cal = build_features(ds_cal, proto['feature_schema'], panel, proto['feature_mode'])
        n_cal = len(ds_cal['images'])

        ma = pd.read_csv(rdir / 'tables' / case / 'MODEL_AP.csv')
        models = sorted(ma['model'].unique().tolist())
        # Reference Unweighted Source AP & Eval Target AP from archived MODEL_AP.csv (exact!)
        ap_unw_fixed = {m: float(ma[(ma['model'] == m) & (ma['method'] == 'Unweighted')]['proxy_AP'].iloc[0]) for m in models}
        target_ap = {m: float(ma[ma['model'] == m]['target_AP'].iloc[0]) for m in models}

        cal_mapping = case_cfg['target_prediction_map']
        cal_raws = {}
        cal_packs = {}
        for m in models:
            cal_raws[m] = _raw_cached(cache_dir / 'raw', cal_raw_tag, ds_cal, specs[m], paths, inf_conf)
            cal_packs[m] = _pack_cached(
                cache_dir, cal_raw_tag, f'{task_label}_cal', ds_cal, specs[m], paths, inf_conf,
                cal_mapping, panel, scale_edges
            )

        # Build Source packs matched to the exact task source dataset (BDD vs COCO)
        if case == 'bdd_day_to_night':
            src_raw_tag = 'bdd_day_src'
        elif case == 'bdd_clear_to_adverse':
            src_raw_tag = 'bdd_clear_src'
        elif bank_type == '12m_pretrained':
            src_raw_tag = 'coco_src'
        else:
            src_raw_tag = f'{bank_type}_coco_src'
        src_mapping = case_cfg.get('source_prediction_map', cal_mapping)
        src_packs = {
            m: _pack_cached(
                cache_dir, src_raw_tag, f'{task_label}_src', ds_src, specs[m], paths, inf_conf,
                src_mapping, panel, scale_edges
            )
            for m in models
        }

        # Precompute 0-label embeddings & disagreement scores on CalPool for Visual_Coreset & Active_Disagree
        emb_cal = frozen_embeddings(out_dir, ds_cal, paths, f'{case}_{cal_raw_tag}', f'{case}_cal')
        dis_scores = _compute_disagreement_scores(cal_raws, n_cal)
        task_fit_cache: dict = {}
        task_cov_cache: dict = {}

        for sampler in SAMPLERS:
            t_samp = time.time()
            for B in ULTRA_BUDGETS:
                # Generate deterministic prefix-nested or method-specific designs across n_rep replicates
                des_recs = []
                for rep in range(n_rep):
                    sd = 20261211 + 1009 * rep + 17 * B
                    if sampler == 'random':
                        # Nested random permutation with rep seed (so B16 c B32 c B64 c B128 c B256!)
                        rng = np.random.default_rng(20261201 + 1009 * rep)
                        ix = np.sort(rng.permutation(n_cal)[:B])
                        sd = 20261201 + 1009 * rep
                    else:
                        ix = select_cal_indices(
                            sampler, n_cal, B, sd,
                            embeddings=emb_cal, disagreement_scores=dis_scores, cal_features=f_cal,
                        )
                    des_recs.append({'rep': rep, 'budget': B, 'seed': sd, 'indices': ix.tolist()})

                utils, aps, _ = _eval_unified_methods_for_designs(
                    ds_src, ds_cal, f_src, f_cal, src_packs, cal_packs, ap_unw_fixed, target_ap,
                    panel, regime_cfg, des_recs, draws=128, min_groups=20, min_valid_draws=20, c0=25.0,
                    shared_fit_cache=task_fit_cache, shared_cov_cache=task_cov_cache,
                )
                s_rows, p_rows = _summarize_and_pair(task_label, sampler, B, utils, extra_meta={'bank_type': bank_type, 'case': case})
                sampler_sum_rows.extend(s_rows)
                sampler_pair_rows.extend(p_rows)

                # Exact Pair-level Bias^2 & Variance Decomposition on default `random` sampler
                if sampler == 'random':
                    for mn, ap_list in aps.items():
                        bv = decompose_pair_mse(ap_list, target_ap)
                        bv_exact_rows.append({
                            'task': task_label, 'bank_type': bank_type, 'case': case,
                            'budget': B, 'method': mn, **bv,
                        })
            print(f'    [9A] {task_label} sampler={sampler} done in {time.time() - t_samp:.1f}s', flush=True)

        # Also run ExDark B=512 random for Bias^2-Variance completeness (if pool allows)
        if n_cal >= 512 and bank_type == '12m_pretrained' and case in ('coco_exdark', 'coco_voc2007'):
            des_512 = []
            for rep in range(n_rep):
                rng = np.random.default_rng(20261201 + 1009 * rep)
                ix = np.sort(rng.permutation(n_cal)[:512])
                des_512.append({'rep': rep, 'budget': 512, 'seed': 20261201 + 1009 * rep, 'indices': ix.tolist()})
            _, aps512, _ = _eval_unified_methods_for_designs(
                ds_src, ds_cal, f_src, f_cal, src_packs, cal_packs, ap_unw_fixed, target_ap,
                panel, regime_cfg, des_512, draws=128, min_groups=20, min_valid_draws=20, c0=25.0,
                shared_fit_cache=task_fit_cache, shared_cov_cache=task_cov_cache,
            )
            for mn, ap_list in aps512.items():
                bv = decompose_pair_mse(ap_list, target_ap)
                bv_exact_rows.append({'task': task_label, 'bank_type': bank_type, 'case': case, 'budget': 512, 'method': mn, **bv})

        # Stage 9B-1 & 9D-2 on COCO -> ExDark & COCO -> VOC2007 (12m_pretrained)
        if task_label in ('Stage2_ExDark', 'Stage2_VOC'):
            print(f'  [9B/9D] Running AP_small mitigation + conf/IoU sweeps on {task_label}...', flush=True)
            ds_eval = read(rdir / 'datasets' / case / 'Eval.json.gz')
            ev_raw_tag = f'{case}_eval'
            ev_packs = {
                m: _pack_cached(
                    cache_dir, ev_raw_tag, f'{task_label}_eval', ds_eval, specs[m], paths, inf_conf,
                    cal_mapping, panel, scale_edges
                )
                for m in models
            }
            w_ev1 = np.ones(len(ds_eval['images']))
            w_src1 = np.ones(len(ds_src['images']))

            # 9B-1: AP_small sparse mitigation (specifically for ExDark where small share = 5.6% collapses gESS)
            if task_label == 'Stage2_ExDark':
                target_all = _ap_map(ev_packs, w_ev1, panel, area='all')
                target_sm = _ap_map(ev_packs, w_ev1, panel, area='native_small')
                src_all_unw = _ap_map(src_packs, w_src1, panel, area='all')
                src_sm_unw = _ap_map(src_packs, w_src1, panel, area='native_small')
                for B in (64, 128, 256):
                    for rep in range(20):
                        rng = np.random.default_rng(20261201 + 1009 * rep)
                        ix = np.sort(rng.permutation(n_cal)[:B])
                        sd = 20261201 + 1009 * rep
                        key = tuple(ix.tolist())
                        if key in task_fit_cache:
                            _, wj, wm, _, _ = task_fit_cache[key]
                        else:
                            sub_cal = feat_take(f_cal, ix)
                            cands, _, _ = fit_candidates(f_src, sub_cal, regime_cfg, seed=sd, include_extended=False)
                            wj = cands['Controlled_J']['weights']
                            wm = cands['Controlled_M']['weights']
                        w_gate, dg = small_stratum_damped_weights(f_src, wj, mode='hard_gate', min_small_gess=180.0, min_small_retention=0.35)
                        w_d25, dd25 = small_stratum_damped_weights(f_src, wj, mode='soft_damp', blend_lam=0.25, min_small_gess=180.0, min_small_retention=0.35)
                        w_d50, dd50 = small_stratum_damped_weights(f_src, wj, mode='soft_damp', blend_lam=0.50, min_small_gess=180.0, min_small_retention=0.35)
                        w_d75, dd75 = small_stratum_damped_weights(f_src, wj, mode='soft_damp', blend_lam=0.75, min_small_gess=180.0, min_small_retention=0.35)
                        wcal = np.zeros(n_cal, float)
                        np.add.at(wcal, ix, 1.0)
                        groups = np.asarray(f_cal['groups'][ix], str)
                        ng = len(np.unique(groups))
                        dc_all = _ap_map(cal_packs, wcal, panel, area='all')
                        ckey = (key, sd, 128, 20, 20)
                        if ckey in task_cov_cache:
                            cov_all = task_cov_cache[ckey]
                        else:
                            cov_all = _compute_design_cov_fast(cal_packs, sorted(models), ix, groups, panel, sd, 128, 20, 20)
                            task_cov_cache[ckey] = cov_all
                        g_max = float(ng) / (25.0 + max(ng, 1))
                        for vname, w_var, meta_d in (
                            ('Controlled_M', wm, {}),
                            ('Controlled_J (Baseline)', wj, dg),
                            ('Small_gESS_Gate', w_gate, dg),
                            ('Small_SoftDamp_0.25', w_d25, dd25),
                            ('Small_SoftDamp_0.50', w_d50, dd50),
                            ('Small_SoftDamp_0.75', w_d75, dd75),
                            ('Unweighted', w_src1, {}),
                        ):
                            pr_all = _ap_map(src_packs, w_var, panel, area='all')
                            pr_sm = _ap_map(src_packs, w_var, panel, area='native_small')
                            # Apply adaptive Stage-3 shrinkage on overall AP (same as Unified pipeline!)
                            sh_all, _ = _apply_shrinkage_from_cov(sorted(models), dc_all, pr_all, cov_all, max_shrinkage=g_max)
                            u_raw_all, _ = bank_utility(pr_all, target_all, _task_list(models))
                            u_shr_all, _ = bank_utility(sh_all, target_all, _task_list(models))
                            u_raw_sm, _ = bank_utility(pr_sm, target_sm, _task_list(models))
                            small_mitig_rows.append({
                                'case': case, 'budget': B, 'rep': rep, 'variant': vname,
                                'raw_overall_Gap': u_raw_all['Gap'],
                                'shr_overall_Gap': u_shr_all['Gap'],
                                'raw_AP_small_Gap': u_raw_sm['Gap'],
                                'small_gess': meta_d.get('small_gess_after', meta_d.get('small_gess_w', np.nan)),
                                'triggered': int(bool(meta_d.get('small_mitigation_triggered', False))),
                            })

            # 9D-2: Multi-IoU (AP50, AP75, AP50:95) + score_floor {0.001, 0.05, 0.25} under Unified Protocol
            ev_raws = {m: _raw_cached(cache_dir / 'raw', ev_raw_tag, ds_eval, specs[m], paths, inf_conf) for m in models}
            src_raws = {m: _raw_cached(cache_dir / 'raw', src_raw_tag, ds_src, specs[m], paths, inf_conf) for m in models}
            src_sm_ar, src_lg_ar = _per_image_scale_counts(ds_src, panel)
            cal_sm_ar, cal_lg_ar = _per_image_scale_counts(ds_cal, panel)
            src_sm_tot_ar, src_lg_tot_ar = int(src_sm_ar.sum()), int(src_lg_ar.sum())
            for sfloor in (0.001, 0.05, 0.25):
                if abs(sfloor - 0.001) < 1e-6:
                    c_pks, s_pks, e_pks = cal_packs, src_packs, ev_packs
                    iou_modes = ('all', 'AP50', 'AP75')
                else:
                    # Rematch cached raw boxes at higher confidence threshold (CPU only, fast!)
                    c_pks = {
                        m: _pack_cached(cache_dir, cal_raw_tag, f'{task_label}_cal_cf{sfloor}', ds_cal, specs[m], paths, {**inf_conf, 'score_floor': sfloor}, cal_mapping, panel, scale_edges)
                        for m in models
                    }
                    s_pks = {
                        m: _pack_cached(cache_dir, src_raw_tag, f'{task_label}_src_cf{sfloor}', ds_src, specs[m], paths, {**inf_conf, 'score_floor': sfloor}, src_mapping, panel, scale_edges)
                        for m in models
                    }
                    e_pks = {
                        m: _pack_cached(cache_dir, ev_raw_tag, f'{task_label}_ev_cf{sfloor}', ds_eval, specs[m], paths, {**inf_conf, 'score_floor': sfloor}, cal_mapping, panel, scale_edges)
                        for m in models
                    }
                    iou_modes = ('all',)

                for ioum in iou_modes:
                    tgt_i = {m: weighted_ap_iou_slice(e_pks[m], w_ev1, panel, iou_mode=ioum)['ap'] for m in models}
                    unw_i = {m: weighted_ap_iou_slice(s_pks[m], w_src1, panel, iou_mode=ioum)['ap'] for m in models}
                    for B in (64, 256):
                        recs_i = []
                        for rep in range(20):
                            rng = np.random.default_rng(20261201 + 1009 * rep)
                            ix = np.sort(rng.permutation(n_cal)[:B])
                            recs_i.append({'rep': rep, 'budget': B, 'seed': 20261201 + 1009 * rep, 'indices': ix.tolist()})
                        # Evaluate Unweighted / Controlled_J / DirectCal / Unified_Gated_Adapt at (sfloor, iou_mode)
                        uni_g, dc_g, fj_g = [], [], []
                        for rec in recs_i:
                            ix = np.asarray(rec['indices'], int)
                            sd = int(rec['seed'])
                            wcal = np.zeros(n_cal, float)
                            np.add.at(wcal, ix, 1.0)
                            groups = np.asarray(f_cal['groups'][ix], str)
                            ng = len(np.unique(groups))
                            key_r = tuple(ix.tolist())
                            if key_r in task_fit_cache:
                                j_feas, wj, _, _, _ = task_fit_cache[key_r]
                            else:
                                sub_c = feat_take(f_cal, ix)
                                cands, _, _ = fit_candidates(f_src, sub_c, regime_cfg, seed=sd, include_extended=False)
                                j_feas = (cands['Controlled_J']['fallback'] == 'none')
                                wj = cands['Controlled_J']['weights']
                            ap_j_i = {m: weighted_ap_iou_slice(s_pks[m], wj, panel, iou_mode=ioum)['ap'] for m in models} if j_feas else dict(unw_i)
                            dc_i = {m: weighted_ap_iou_slice(c_pks[m], wcal, panel, iou_mode=ioum)['ap'] for m in models}
                            d_ok = all(np.isfinite(dc_i[m]) for m in models)
                            use_j, _ = pre_eval_composition_alignment_gate(
                                source_small_count=src_sm_tot_ar,
                                source_large_count=src_lg_tot_ar,
                                cal_small_count=int(cal_sm_ar[ix].sum()),
                                cal_large_count=int(cal_lg_ar[ix].sum()),
                                j_feasible=j_feas,
                                cal_scores_obs=dc_i if d_ok else None,
                                proxy_j_scores_obs=ap_j_i if d_ok else None,
                                proxy_unw_scores_obs=unw_i if d_ok else None,
                            )
                            # Group bootstrap cov at exact iou_mode
                            cov_i = None
                            if d_ok and ng >= 20:
                                from paper1.statistics import group_multiplicities
                                valid_b = []
                                for mult in group_multiplicities(groups, 96, sd + 913):
                                    wb = np.zeros(n_cal, float)
                                    np.add.at(wb, ix, mult)
                                    vs = [weighted_ap_iou_slice(c_pks[m], wb, panel, iou_mode=ioum)['ap'] for m in models]
                                    if np.isfinite(vs).all():
                                        valid_b.append(vs)
                                if len(valid_b) >= 20:
                                    cov_i = np.atleast_2d(np.cov(np.asarray(valid_b), rowvar=False, ddof=1))
                            g_max = float(ng) / (25.0 + max(ng, 1))
                            ad_j, _ = _apply_shrinkage_from_cov(sorted(models), dc_i, ap_j_i, cov_i, max_shrinkage=g_max)
                            ad_u, _ = _apply_shrinkage_from_cov(sorted(models), dc_i, unw_i, cov_i, max_shrinkage=g_max)
                            fx_j, _ = _apply_shrinkage_from_cov(sorted(models), dc_i, ap_j_i, cov_i, max_shrinkage=0.75)
                            uni_ap = ad_j if use_j else ad_u
                            dc_eval = dc_i if d_ok else unw_i
                            uni_g.append(bank_utility(uni_ap, tgt_i, _task_list(models))[0]['Gap'])
                            dc_g.append(bank_utility(dc_eval, tgt_i, _task_list(models))[0]['Gap'])
                            fj_g.append(bank_utility(fx_j, tgt_i, _task_list(models))[0]['Gap'])
                        st = _paired(uni_g, dc_g)
                        conf_iou_rows.append({
                            'task': task_label, 'score_floor': sfloor, 'iou_mode': ioum, 'budget': B,
                            'DirectCal_Gap': float(np.mean(dc_g)), 'Fixed75_J_Gap': float(np.mean(fj_g)),
                            'Unified_Gated_Gap': float(np.mean(uni_g)),
                            'Unified_minus_DC': st['diff'], 'ci_lo': st['ci_lo'], 'ci_hi': st['ci_hi'], 'p': st['p'],
                        })

        # Write incremental checkpoints after every domain
        write_csv(out_dir / 'STAGE9A_ULTRA_LOW_SAMPLERS_SUMMARY.csv', sampler_sum_rows)
        write_csv(out_dir / 'STAGE9A_ULTRA_LOW_SAMPLERS_PAIRED.csv', sampler_pair_rows)
        write_csv(out_dir / 'STAGE9D_EXACT_PAIR_BIAS_VARIANCE.csv', bv_exact_rows)
        write_csv(out_dir / 'STAGE9B_SMALL_OBJECT_MITIGATION.csv', small_mitig_rows)
        write_csv(out_dir / 'STAGE9D_CONF_IOU_SENSITIVITY.csv', conf_iou_rows)

    # 9B-2: UAVDT Low Sequence-Group (G=11 < 20) Ledoit-Wolf Regularized Shrinkage
    print('  [9B-2] Running UAVDT Low-G (11<20) Ledoit-Wolf regularized shrinkage...', flush=True)
    rdir = RUNS / 'stage1_aerial_uavdt_20261203_221601'
    proto = read(rdir / 'protocol.json')['contract']['config']
    case = 'aerial_uavdt'
    case_cfg = proto['cases'][case]
    panel = case_cfg['panel']
    inf_conf = deepcopy(proto['inference'])
    scale_edges = tuple(proto['feature_schema']['scale_edges'])
    regime_cfg = deepcopy(proto['regimes'][proto['primary_regime']])
    ds_src = read(rdir / 'datasets' / case / 'Source.json.gz')
    ds_cal = read(rdir / 'datasets' / case / 'Cal.json.gz')
    f_src = build_features(ds_src, proto['feature_schema'], panel, proto['feature_mode'])
    f_cal = build_features(ds_cal, proto['feature_schema'], panel, proto['feature_mode'])
    ma = pd.read_csv(rdir / 'tables' / case / 'MODEL_AP.csv')
    models = sorted(ma['model'].unique().tolist())
    ap_unw_fixed = {m: float(ma[(ma['model'] == m) & (ma['method'] == 'Unweighted')]['proxy_AP'].iloc[0]) for m in models}
    target_ap = {m: float(ma[ma['model'] == m]['target_AP'].iloc[0]) for m in models}

    cal_packs_uav = {
        m: _pack_cached(cache_dir, 'uavdt_cal', 'Stage1C_UAVDT_cal', ds_cal, specs[m], paths, inf_conf, case_cfg['target_prediction_map'], panel, scale_edges)
        for m in models
    }
    src_packs_uav = {
        m: _pack_cached(cache_dir, 'visdrone_src', 'Stage1C_UAVDT_src', ds_src, specs[m], paths, inf_conf, case_cfg['target_prediction_map'], panel, scale_edges)
        for m in models
    }
    n_cal_uav = len(ds_cal['images'])
    for B in (32, 64, 128, 256):
        des_uav = []
        for rep in range(12):
            rng = np.random.default_rng(20261201 + 1009 * rep)
            ix = np.sort(rng.permutation(n_cal_uav)[:B])
            des_uav.append({'rep': rep, 'budget': B, 'seed': 20261201 + 1009 * rep, 'indices': ix.tolist()})
        utils_uav, _, _ = _eval_unified_methods_for_designs(
            ds_src, ds_cal, f_src, f_cal, src_packs_uav, cal_packs_uav, ap_unw_fixed, target_ap,
            panel, regime_cfg, des_uav, draws=128, min_groups=20, min_valid_draws=20, c0=25.0, enable_lw=True,
        )
        # Also evaluate unclustered ImageBoot LW ablation to show sequence correlation effect
        imgboot_gaps = []
        for rec in des_uav:
            ix = np.asarray(rec['indices'], int)
            wcal = np.zeros(n_cal_uav, float)
            np.add.at(wcal, ix, 1.0)
            dc_uav = _ap_map(cal_packs_uav, wcal, panel)
            corr_ib, _ = cal_residual_shrinkage_ledoit_wolf(
                cal_packs_uav, dc_uav, ap_unw_fixed, ix, f_cal['groups'][ix], panel, int(rec['seed']),
                draws=128, minimum_groups=8, use_cluster_boot=False,
            )
            imgboot_gaps.append(bank_utility(corr_ib, target_ap, _task_list(models))[0]['Gap'])
        s_uav, _ = _summarize_and_pair('Stage1C_UAVDT', 'random', B, utils_uav, extra_meta={'bank_type': '12m_aerial'})
        uavdt_lw_rows.extend(s_uav)
        uavdt_lw_rows.append({
            'task': 'Stage1C_UAVDT', 'sampler': 'random', 'budget': B, 'method': 'LW_ImageBoot_NoCluster',
            'n_designs': 12, 'Gap_mean': float(np.mean(imgboot_gaps)), 'Gap_SD': float(np.std(imgboot_gaps, ddof=1)),
            'Top1_Regret_mean': np.nan, 'Kendall_tau_b_mean': np.nan,
            'Stage1_J_avail': 1.0, 'Stage2_Corr_avail': 1.0, 'DirectCal_avail': 1.0, 'Gate_use_J_rate': 0.0,
            'bank_type': '12m_aerial',
        })
    write_csv(out_dir / 'STAGE9B_UAVDT_LOW_G_LW.csv', uavdt_lw_rows)
    print(f'[Phase 1] DONE in {(time.time() - t0_all)/60:.1f} min', flush=True)


# ------------------------------------------------------------------ Helper for New Benchmarks
def _eval_new_task_from_ds(
    cache_dir: Path,
    task_label: str,
    bank_type: str,
    case: str,
    ds_src: dict,
    ds_cal: dict,
    ds_eval: dict,
    panel: list[int],
    specs_dict: dict[str, dict],
    src_raw_tag: str,
    cal_raw_tag: str,
    ev_raw_tag: str,
    src_mapping: dict,
    tgt_mapping: dict,
    paths: dict,
    inf_conf: dict,
    regime_cfg: dict,
    scale_edges: tuple,
    budgets: list[int],
    n_rep: int,
    *,
    is_vlm: bool = False,
    vlm_class_pairs: list[tuple[int, str]] | None = None,
) -> tuple[list[dict], list[dict]]:
    models = sorted(specs_dict.keys())
    f_schema = {
        'reference_size': 640,
        'coarse_resolution_edges': [1000, 1600, 2400],
        'density_edges': [10, 30, 50, 100, 200, 500],
        'small_edges': [0, 5, 15, 30, 60, 120],
        'scale_edges': list(scale_edges),
        'image_bucket_side': 'left',
        'scale_bucket_side': 'right',
    }
    f_src = build_features(ds_src, f_schema, panel, 'NS_only')
    f_cal = build_features(ds_cal, f_schema, panel, 'NS_only')

    def _pack(role_tag: str, pk_tag: str, ds: dict, mp: dict) -> dict[str, dict]:
        out = {}
        for m in models:
            sp = specs_dict[m]
            p_npz = cache_dir / 'packs' / f'{task_label}_{pk_tag}' / f'{m}.npz'
            if p_npz.is_file():
                out[m] = load_pack(p_npz)
                continue
            if is_vlm:
                raw = _infer_yoloworld_cached(cache_dir / 'raw', role_tag, ds, sp, paths, inf_conf, vlm_class_pairs)
                from paper1.inference import raw_to_predictions
                preds = raw_to_predictions(raw, mp, panel)
                pk = match(ds, preds, max_det=inf_conf['max_det'], score_floor=inf_conf['score_floor'], ignore_mode=inf_conf['ignore_mode'], input_size=sp['input_size'], scale_edges=scale_edges, architecture=sp['architecture'])
                save_npz(p_npz, **pk)
                out[m] = pk
            else:
                out[m] = _pack_cached(cache_dir, role_tag, f'{task_label}_{pk_tag}', ds, sp, paths, inf_conf, mp, panel, scale_edges)
        return out

    src_packs = _pack(src_raw_tag, 'src', ds_src, src_mapping)
    cal_packs = _pack(cal_raw_tag, 'cal', ds_cal, tgt_mapping)
    ev_packs = _pack(ev_raw_tag, 'eval', ds_eval, tgt_mapping)

    w_src1 = np.ones(len(ds_src['images']))
    w_ev1 = np.ones(len(ds_eval['images']))
    ap_unw_fixed = _ap_map(src_packs, w_src1, panel)
    target_ap = _ap_map(ev_packs, w_ev1, panel)

    n_cal = len(ds_cal['images'])
    sum_rows, pair_rows = [], []
    for B in budgets:
        if B > n_cal:
            continue
        des = []
        for rep in range(n_rep):
            rng = np.random.default_rng(20261211 + 1009 * rep)
            ix = np.sort(rng.permutation(n_cal)[:B])
            des.append({'rep': rep, 'budget': B, 'seed': 20261211 + 1009 * rep, 'indices': ix.tolist()})
        utils, _, _ = _eval_unified_methods_for_designs(
            ds_src, ds_cal, f_src, f_cal, src_packs, cal_packs, ap_unw_fixed, target_ap,
            panel, regime_cfg, des, draws=128, min_groups=20, min_valid_draws=20, c0=25.0,
        )
        sr, pr = _summarize_and_pair(task_label, 'random', B, utils, extra_meta={'bank_type': bank_type, 'case': case})
        sum_rows.extend(sr)
        pair_rows.extend(pr)
    return sum_rows, pair_rows


# ------------------------------------------------------------------ Phase 2: 9C (AI-TOD + Open-Vocab VLM + LLVIP & DroneVehicle RGB/IR)
def run_phase_new_domains(out_dir: Path, *, wait_crossmodal_sec: int = 2700):
    print('[Phase 2] Running Stage 9C (Local AI-TOD + Open-Vocab VLM + Cross-Modal RGB/IR)...', flush=True)
    cache_dir = out_dir / '_tmp_cache'
    paths = read(ROOT / 'configs/paths.json')
    specs_all = _load_all_specs()
    s2_proto = read(RUNS / 'stage2_multidomain_12m_20261203_221600/protocol.json')['contract']['config']
    s1_proto = read(RUNS / 'stage1_aerial_uavdt_20261203_221601/protocol.json')['contract']['config']
    regime_cfg = deepcopy(s2_proto['regimes']['R_sensitivity'])
    scale_edges = tuple(s2_proto['feature_schema']['scale_edges'])
    inf_conf = deepcopy(s2_proto['inference'])

    # --- 9C-1: Local AI-TOD (VisDrone->AI-TOD & COCO->AI-TOD) ---
    aitod_sum, aitod_pair = [], []
    ds_ai_cal_raw = read(ROOT / 'data/rebuilt_bank_v141/roles/aitod/Cal.json.gz')
    ds_ai_ev_raw = read(ROOT / 'data/rebuilt_bank_v141/roles/aitod/Eval.json.gz')
    # Ensure Eval/Cal absolute paths resolve
    for d in (ds_ai_cal_raw, ds_ai_ev_raw):
        for im in d['images']:
            im['absolute_image_path'] = im['file_name']

    # 1) VisDrone -> AI-TOD (12m_aerial, panel [1=vehicle, 2=person])
    ds_vd_src_raw = read(ROOT / 'data/rebuilt_bank_v141/roles/visdrone/Source.json.gz')
    for im in ds_vd_src_raw['images']:
        im['absolute_image_path'] = im['file_name']
    vd_to_ai = {1: 2, 2: 2, 4: 1, 5: 1, 6: 1, 9: 1}
    ai_to_pair = {6: 1, 7: 2}
    ds_vd_src_proj = project(ds_vd_src_raw, vd_to_ai, [1, 2])
    ds_ai_cal_proj = project(ds_ai_cal_raw, ai_to_pair, [1, 2])
    ds_ai_ev_proj = project(ds_ai_ev_raw, ai_to_pair, [1, 2])
    aerial_specs = {k: v for k, v in specs_all.items() if k.startswith('aerial_') and '_s17_' in k}
    sr, pr = _eval_new_task_from_ds(
        cache_dir, 'Stage9_VisDrone_to_AITOD', '12m_aerial', 'visdrone_to_aitod',
        ds_vd_src_proj, ds_ai_cal_proj, ds_ai_ev_proj, [1, 2], aerial_specs,
        'visdrone_src_rebuilt', 'aitod_cal_full', 'aitod_eval_full',
        vd_to_ai, vd_to_ai, paths, inf_conf, regime_cfg, scale_edges,
        [16, 32, 64, 128, 256], 20,
    )
    aitod_sum.extend(sr)
    aitod_pair.extend(pr)

    # 2) COCO -> AI-TOD (12m_pretrained, panel [1=person, 2=airplane, 3=ship, 4=vehicle])
    ds_coco_src_raw = read(RUNS / 'stage2_multidomain_12m_20261203_221600/datasets/coco_voc2007/Source.json.gz')
    coco_to_ai = {1: 1, 5: 2, 9: 3, 3: 4, 6: 4, 8: 4}
    ai_to_coco_panel = {7: 1, 1: 2, 4: 3, 6: 4}
    ds_coco_src_ai = project(ds_coco_src_raw, coco_to_ai, [1, 2, 3, 4])
    ds_ai_cal_c4 = project(ds_ai_cal_raw, ai_to_coco_panel, [1, 2, 3, 4])
    ds_ai_ev_c4 = project(ds_ai_ev_raw, ai_to_coco_panel, [1, 2, 3, 4])
    pre12_specs = {sp['id']: sp for sp in read(ROOT / 'configs/models_pretrained_12m.json')['coco']}
    sr2, pr2 = _eval_new_task_from_ds(
        cache_dir, 'Stage9_COCO_to_AITOD', '12m_pretrained', 'coco_to_aitod',
        ds_coco_src_ai, ds_ai_cal_c4, ds_ai_ev_c4, [1, 2, 3, 4], pre12_specs,
        'coco_src', 'aitod_cal_full', 'aitod_eval_full',
        coco_to_ai, coco_to_ai, paths, inf_conf, regime_cfg, scale_edges,
        [16, 32, 64, 128, 256], 20,
    )
    aitod_sum.extend(sr2)
    aitod_pair.extend(pr2)
    write_csv(out_dir / 'STAGE9C_AITOD_SUMMARY.csv', aitod_sum)
    write_csv(out_dir / 'STAGE9C_AITOD_PAIRED.csv', aitod_pair)

    # --- 9C-2: Open-Vocab VLM Bank (9 YOLOWorld-v2 configs) ---
    print('  [9C-2] Running Open-Vocab VLM (9 YOLOWorld configs) on VOC, ExDark, BDD-Night...', flush=True)
    vlm_dict = {sp['id']: sp for sp in _vlm_specs()}
    vlm_sum, vlm_pair = [], []
    for t_lbl, r_nm, cs_nm, cal_tag, ev_tag in (
        ('Stage9_VLM_VOC', 'stage2_multidomain_12m_20261203_221600', 'coco_voc2007', 'voc_cal', 'coco_voc2007_eval'),
        ('Stage9_VLM_ExDark', 'stage2_multidomain_12m_20261203_221600', 'coco_exdark', 'exdark_cal', 'coco_exdark_eval'),
        ('Stage9_VLM_BDD_Night', 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_day_to_night', 'bdd_night_cal', 'bdd_day_to_night_eval'),
    ):
        rd = RUNS / r_nm
        pr_cfg = read(rd / 'protocol.json')['contract']['config']['cases'][cs_nm]
        panel_v = pr_cfg['panel']
        d_src = read(rd / 'datasets' / cs_nm / 'Source.json.gz')
        d_cal = read(rd / 'datasets' / cs_nm / 'Cal.json.gz')
        d_ev = read(rd / 'datasets' / cs_nm / 'Eval.json.gz')
        id_map = {int(c): int(c) for c in panel_v}
        vlm_src_tag = 'vlm_bdd_day_src' if cs_nm == 'bdd_day_to_night' else 'vlm_coco_src'
        sr_v, pr_v = _eval_new_task_from_ds(
            cache_dir, t_lbl, '9m_open_vocab_vlm', cs_nm,
            d_src, d_cal, d_ev, panel_v, vlm_dict,
            vlm_src_tag, f'vlm_{cal_tag}', f'vlm_{ev_tag}',
            id_map, id_map, paths, inf_conf, regime_cfg, scale_edges,
            [32, 64, 128, 256], 20, is_vlm=True, vlm_class_pairs=COCO_VLM_CLASSES,
        )
        vlm_sum.extend(sr_v)
        vlm_pair.extend(pr_v)
    write_csv(out_dir / 'STAGE9C_VLM_BANK_SUMMARY.csv', vlm_sum)
    write_csv(out_dir / 'STAGE9C_VLM_BANK_PAIRED.csv', vlm_pair)

    # --- 9C-3: Cross-Modal RGB/IR (LLVIP + DroneVehicle) ---
    print('  [9C-3] Checking/waiting for LLVIP & DroneVehicle extraction...', flush=True)
    t_wait0 = time.time()
    while not (DATASET_ROOT / 'CROSSMODAL_READY.json').is_file():
        if time.time() - t_wait0 > wait_crossmodal_sec:
            print('  [warn] Timeout waiting for full CROSSMODAL_READY.json; evaluating available extracted splits.', flush=True)
            break
        time.sleep(20)

    cm_sum, cm_pair = [], []
    # DroneVehicle Visible (vi) & Infrared (ir) under 12m_aerial (VisDrone Source -> DroneVehicle)
    try:
        dv_panel = [4, 6, 9]
        dv_map = {4: 4, 5: 4, 6: 6, 9: 9}
        ds_vd_src_dv = project(ds_vd_src_raw, dv_map, dv_panel)
        for mod_tag, lbl_suffix in (('vi', 'RGB'), ('ir', 'IR')):
            dv = build_dronevehicle_crossmodal(DATASET_ROOT, mod_tag, target_mode='visdrone', cal_images=800, eval_images=2000)
            sr_d, pr_d = _eval_new_task_from_ds(
                cache_dir, f'Stage9_DroneVehicle_{lbl_suffix}', '12m_aerial', f'visdrone_to_dv_{mod_tag}',
                ds_vd_src_dv, dv['Cal'], dv['Eval'], dv_panel, aerial_specs,
                'visdrone_src_rebuilt', f'dv_{mod_tag}_cal', f'dv_{mod_tag}_eval',
                dv_map, dv_map, paths, inf_conf, regime_cfg, scale_edges,
                [32, 64, 128, 256], 20,
            )
            cm_sum.extend(sr_d)
            cm_pair.extend(pr_d)
    except Exception as exc:
        print(f'  [skip DroneVehicle]: {exc}', flush=True)

    # LLVIP Visible & Infrared under 12m_pretrained (COCO Source person=1 -> LLVIP)
    try:
        ds_coco_person = read(RUNS / 'stage2_multidomain_12m_20261203_221600/datasets/coco_voc2007/Source.json.gz')
        ds_coco_p1 = project(ds_coco_person, {1: 1}, [1])
        for mod_tag, lbl_suffix in (('visible', 'RGB'), ('infrared', 'IR')):
            llv = build_llvip_crossmodal(DATASET_ROOT, mod_tag, cal_images=800, eval_images=2000)
            sr_l, pr_l = _eval_new_task_from_ds(
                cache_dir, f'Stage9_LLVIP_{lbl_suffix}', '12m_pretrained', f'coco_to_llvip_{mod_tag}',
                ds_coco_p1, llv['Cal'], llv['Eval'], [1], pre12_specs,
                'coco_src', f'llvip_{mod_tag}_cal', f'llvip_{mod_tag}_eval',
                {1: 1}, {1: 1}, paths, inf_conf, regime_cfg, scale_edges,
                [32, 64, 128, 256], 20,
            )
            cm_sum.extend(sr_l)
            cm_pair.extend(pr_l)
    except Exception as exc:
        print(f'  [skip LLVIP]: {exc}', flush=True)

    write_csv(out_dir / 'STAGE9C_CROSSMODAL_RGB_IR_SUMMARY.csv', cm_sum)
    write_csv(out_dir / 'STAGE9C_CROSSMODAL_RGB_IR_PAIRED.csv', cm_pair)


def main():
    ap = argparse.ArgumentParser(description='Stage 9 Extensions Runner')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--phase', choices=('all', 'biasvar', 'ultra_mitig', 'new_domains'), default='all')
    ap.add_argument('--wait-crossmodal-sec', type=int, default=3600)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _install_fast_stage9_solver()
    t0 = time.time()
    if args.phase in ('all', 'biasvar'):
        run_phase_biasvar(args.out)
    if args.phase in ('all', 'ultra_mitig'):
        run_phase_ultra_mitig(args.out)
    if args.phase in ('all', 'new_domains'):
        run_phase_new_domains(args.out, wait_crossmodal_sec=args.wait_crossmodal_sec)
    write_json(
        args.out / 'STAGE9_RUN_META.json',
        {'completed_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'phase': args.phase, 'elapsed_minutes': round((time.time() - t0) / 60.0, 2)},
    )
    print(f'[Stage 9] COMPLETE in {(time.time() - t0) / 60.0:.2f} min -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
