"""Stage 10B-2: Comprehensive Controlled-Variable TPAMI Revision Experiments.

Covers all remaining B-class experiments from `审稿意见1220/04 论文实验设计检查.md` with ZERO detector retraining:
  - #4 & #21: Three-tier DirectCal fallback fairness (Full-policy / Common-valid / Matched-fallback)
  - #5: External competitive baselines on BDD Day->Night & VisDrone->UAVDT (B=32,64,128,256)
  - #6: Simple linear Source-Cal blend baselines (Fixed / Variance-Aware / Budget-Adaptive / Group-Adaptive)
  - #8: Unified 8-row core module ablation on identical draws (VOC2007, ExDark, Scratch ExDark, BDD Day->Night)
  - #9: Controlled shrinkage-cap sweep (Fixed {0.50, 0.75, 0.90, 1.00}, B/(B+25), G/(G+25); Gap/Bias2/Var/MSE)
  - #10 (P0): Decoupled B vs. G controlled experiment on BDD Day->Night & COCO->VisDrone (+ intra-group ICC)
  - #11: Gate quality metrics (Activation Rate, Harmful Activation Rate, Beneficial Rejection Rate)
  - #15: Absolute AP estimation metrics (AP MAE, AP Bias) alongside Gap MAE, Regret, Kendall tau_b
  - #16: Sample-size-matched SplitCal 3-way control (Shared-256 vs Shared-128 vs Split-128+128)
  - #17: G_min in {8, 12, 16, 20, 24, 32} sweep (No Fallback / Fallback / LW / LW+Fallback)
  - #18: Full PG-JARS with vs. without SoftDamp (overall Gap, AP_small Gap, Top-1 Regret, trigger rate, runtime)

Outputs under `runs/stage10_tpami_revisions_20261220/`.
"""
from __future__ import annotations

import gc
import sys
import time
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

from paper1.designs import load_designs
from paper1.features import build as build_features, take as feat_take
from paper1.inference import frozen_embeddings
from paper1.io import read, write_csv
from paper1.metrics import weighted_ap
from paper1.stage9 import _ledoit_wolf_diag_shrinkage
from paper1.statistics import paired_t_interval
from paper1.strategies import (
    fit_candidates,
    pre_eval_composition_alignment_gate,
)

import run_stage8_unified as s8

RUNS = ROOT / 'runs'
OUT = RUNS / 'stage10_tpami_revisions_20261220'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / '_tmp_cache'


def _load_all_specs() -> dict[str, dict]:
    specs = s8._load_specs_map()
    for sp in read(ROOT / 'configs/models_aerial_fastcheck.json')['aerial']:
        specs[sp['id']] = sp
    return specs


def _apply_shrinkage_cov(
    mids: list[str],
    direct: dict[str, float],
    anchor: dict[str, float],
    cov: np.ndarray | None,
    max_shrink: float,
    min_groups_ok: bool,
) -> dict[str, float]:
    if not min_groups_ok or cov is None:
        return dict(anchor)
    d = np.array([direct[m] for m in mids], float)
    a = np.array([anchor[m] for m in mids], float)
    if not (np.isfinite(d).all() and np.isfinite(a).all()):
        return dict(anchor)
    r = d - a
    r_bar = float(np.mean(r))
    r_perp = r - r_bar
    M = len(mids)
    P = np.eye(M) - np.ones((M, M)) / float(M)
    v_com = max(float(np.ones(M) @ cov @ np.ones(M)) / (M * M), 0.0)
    v_perp = max(float(np.trace(P @ cov @ P)), 0.0)
    denom_com = r_bar * r_bar + v_com
    alpha_com = (r_bar * r_bar / denom_com) if denom_com > 1e-12 else 0.0
    norm_sq = float(np.dot(r_perp, r_perp))
    gamma_raw = max(0.0, 1.0 - v_perp / norm_sq) if norm_sq > 1e-12 else 0.0
    gamma = min(gamma_raw, float(max_shrink))
    y_hat = np.clip(a + alpha_com * r_bar + gamma * r_perp, 0.0, 100.0)
    return {m: float(y_hat[i]) for i, m in enumerate(mids)}


def _eval_vec_metrics(pred: dict[str, float], target: dict[str, float], src_unw: dict[str, float], mids: list[str]) -> dict[str, float]:
    base = s8._compute_selection_metrics(pred, target, src_unw, mids)
    v = np.array([pred[m] for m in mids], float)
    t = np.array([target[m] for m in mids], float)
    if np.isfinite(v).all() and np.isfinite(t).all():
        base['AP_MAE'] = float(np.mean(np.abs(v - t)))
        base['AP_Bias'] = float(np.mean(v - t))
    else:
        base['AP_MAE'] = float('nan')
        base['AP_Bias'] = float('nan')
    return base


def _bias_var_mse_pairs(preds_list: list[dict[str, float]], target: dict[str, float], mids: list[str]) -> tuple[float, float, float]:
    R = len(preds_list)
    if R < 2:
        return float('nan'), float('nan'), float('nan')
    a, b = np.array(list(combinations(range(len(mids)), 2))).T
    t = np.array([target[m] for m in mids], float)
    tgap = t[a] - t[b]
    mat = np.array([[p[m] for m in mids] for p in preds_list], float)
    pgaps = mat[:, a] - mat[:, b]  # (R, P)
    mean_p = pgaps.mean(axis=0)
    bias2 = float(np.mean((mean_p - tgap) ** 2))
    var = float(np.mean(np.var(pgaps, axis=0, ddof=1)))
    mse = float(np.mean((pgaps - tgap[None, :]) ** 2))
    return bias2, var, mse


def _linear_blend(mids: list[str], unw: dict[str, float], direct: dict[str, float], lam: float, d_ok: bool) -> dict[str, float]:
    if not d_ok:
        return dict(unw)
    return {m: float(np.clip((1.0 - lam) * unw[m] + lam * direct[m], 0.0, 100.0)) for m in mids}


def _variance_aware_blend(mids: list[str], unw: dict[str, float], direct: dict[str, float], cov: np.ndarray | None, d_ok: bool) -> dict[str, float]:
    if not d_ok or cov is None:
        return dict(unw)
    out = {}
    diag = np.maximum(np.diag(cov), 1e-6)
    for i, m in enumerate(mids):
        diff_sq = (direct[m] - unw[m]) ** 2
        lam = diff_sq / (diff_sq + float(diag[i])) if (diff_sq + float(diag[i])) > 1e-12 else 0.0
        out[m] = float(np.clip((1.0 - lam) * unw[m] + lam * direct[m], 0.0, 100.0))
    return out


def _compute_boot_replicates_fast(
    cal_packs: dict,
    mids: list[str],
    idx: np.ndarray,
    groups: np.ndarray,
    panel: list[int],
    seed: int,
    draws: int = 128,
) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Return (sample_cov, lw_cov, n_valid_draws) using exact group-cluster bootstrap."""
    uniq_g = np.unique(groups)
    n_g = len(uniq_g)
    if n_g < 2:
        return None, None, 0
    # Pre-slice per-group detection tensors for ultra-fast vector bootstrap
    g2pos = [np.flatnonzero(groups == g) for g in uniq_g]
    n_pool = len(cal_packs[mids[0]]['image_ids'])
    rng = np.random.default_rng(seed)

    # Use s8._compute_design_cov_fast logic but return raw boot matrix so LW & sample cov share identical draws!
    # Replicate exact group-cluster resampling
    valid_vecs = []
    for _ in range(draws):
        drawn_g = rng.integers(0, n_g, size=n_g)
        w = np.zeros(n_pool, dtype=float)
        for gi in drawn_g:
            for pos in g2pos[gi]:
                w[idx[pos]] += 1.0
        vec = []
        ok = True
        for m in mids:
            r = weighted_ap(cal_packs[m], w, area='all', panel=panel)
            if not r.get('evaluable'):
                ok = False
                break
            vec.append(float(r['ap']))
        if ok:
            valid_vecs.append(vec)
    if len(valid_vecs) < max(8, draws // 4):
        return None, None, len(valid_vecs)
    boot = np.asarray(valid_vecs, dtype=float)
    cov_sample = np.cov(boot, rowvar=False, ddof=1)
    cov_lw, _ = _ledoit_wolf_diag_shrinkage(boot)
    return cov_sample, cov_lw, len(valid_vecs)


def _intra_group_icc(cal_packs: dict, mids: list[str], ds_cal: dict, panel: list[int]) -> float:
    """Compute mean one-way random-effects ICC of per-image detection F1 proxy across operational groups."""
    imgs = sorted(ds_cal['images'], key=lambda x: x['id'])
    groups = np.array([str(im.get('group_id', im['id'])) for im in imgs])
    uniq_g, counts = np.unique(groups, return_counts=True)
    multi_g = uniq_g[counts >= 2]
    if len(multi_g) < 3:
        return 0.0
    # Use per-image GT count & TP@0.5 ratio as a stable image-level response to measure group correlation
    ref = cal_packs[mids[0]]
    n_img = len(imgs)
    gt_img = np.zeros(n_img, float)
    for cid in panel:
        gt_img += np.asarray(ref[f'all__c{int(cid)}_gt'], float)
    vals = []
    g_ids = []
    for g in multi_g:
        pos = np.flatnonzero(groups == g)
        for p in pos:
            vals.append(gt_img[p])
            g_ids.append(g)
    vals = np.asarray(vals, float)
    g_ids = np.asarray(g_ids)
    ug = np.unique(g_ids)
    k = len(ug)
    N = len(vals)
    grand = vals.mean()
    ssb = sum(len(vals[g_ids == g]) * (vals[g_ids == g].mean() - grand) ** 2 for g in ug)
    ssw = sum(np.sum((vals[g_ids == g] - vals[g_ids == g].mean()) ** 2) for g in ug)
    msb = ssb / max(k - 1, 1)
    msw = ssw / max(N - k, 1)
    ns = np.array([np.sum(g_ids == g) for g in ug], float)
    n0 = (N - np.sum(ns ** 2) / N) / max(k - 1, 1)
    denom = msb + (n0 - 1.0) * msw
    return float(np.clip((msb - msw) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0


def _build_task_bundle(task_key: str, run_name: str, case: str, bank_cfg_key: str, raw_src_tag: str, raw_cal_tag: str, specs: dict, paths: dict) -> dict:
    run_dir = RUNS / run_name
    conf = read(run_dir / 'protocol.json')['contract']['config']
    case_cfg = conf['cases'][case]
    panel = case_cfg['panel']
    inf_conf = conf['inference']
    scale_edges = tuple(conf['feature_schema']['scale_edges'])
    reg_cfg = deepcopy(conf['regimes'][conf['primary_regime']])

    if bank_cfg_key == 'pre12':
        mids = [sp['id'] for sp in read(ROOT / 'configs/models_pretrained_12m.json')['coco']]
    elif bank_cfg_key == 'scr12':
        mids = [sp['id'] for sp in read(ROOT / 'configs/models_coco_from_scratch_12m.json')['coco']]
    elif bank_cfg_key == 'aerial12':
        mids = [sp['id'] for sp in read(ROOT / 'configs/models_aerial_fastcheck.json')['aerial']]
    else:
        raise ValueError(bank_cfg_key)

    ds_src = read(run_dir / 'datasets' / case / 'Source.json.gz')
    ds_cal = read(run_dir / 'datasets' / case / 'Cal.json.gz')
    f_src = build_features(ds_src, conf['feature_schema'], panel, conf['feature_mode'])
    f_cal = build_features(ds_cal, conf['feature_schema'], panel, conf['feature_mode'])
    src_sm, src_lg = s8._per_image_scale_counts(ds_src, panel)
    cal_sm, cal_lg = s8._per_image_scale_counts(ds_cal, panel)

    # Target Eval AP directly from authoritative archived MODEL_AP.csv!
    ma = pd.read_csv(run_dir / 'tables' / case / 'MODEL_AP.csv')
    tmap = ma.groupby('model')['target_AP'].first().to_dict()
    target_ap = {m: float(tmap[m]) for m in mids}

    print(f'[10B-2] Building/loading packs for {task_key} ({len(mids)} models)...', flush=True)
    import gc, torch
    src_packs = {}
    for m in mids:
        src_packs[m] = s8._get_or_build_pack(CACHE, raw_src_tag, f'{task_key}_src', ds_src, specs[m], paths, inf_conf, case_cfg['source_map'], panel, scale_edges)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cal_packs = {}
    for m in mids:
        cal_packs[m] = s8._get_or_build_pack(CACHE, raw_cal_tag, f'{task_key}_cal', ds_cal, specs[m], paths, inf_conf, case_cfg['target_prediction_map'], panel, scale_edges)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    w_src_unw = np.ones(len(f_src['ids']), float)
    ap_unw = s8._ap_map(src_packs, w_src_unw, panel)
    recs = load_designs(run_dir, case)['records']

    return {
        'task_key': task_key, 'run_dir': run_dir, 'case': case, 'conf': conf, 'panel': panel,
        'reg_cfg': reg_cfg, 'mids': mids, 'ds_src': ds_src, 'ds_cal': ds_cal,
        'f_src': f_src, 'f_cal': f_cal, 'src_sm_tot': int(src_sm.sum()), 'src_lg_tot': int(src_lg.sum()),
        'cal_sm': cal_sm, 'cal_lg': cal_lg, 'target_ap': target_ap,
        'src_packs': src_packs, 'cal_packs': cal_packs, 'ap_unw': ap_unw, 'recs': recs,
    }


def _evaluate_draw_rich(tb: dict, ix: np.ndarray, seed: int, need_cov: bool = True, min_g_for_cov: int = 8) -> dict:
    """Compute all anchors, gate variants, and cluster-bootstrap covariances on a single Cal index draw."""
    f_src, f_cal = tb['f_src'], tb['f_cal']
    mids, panel = tb['mids'], tb['panel']
    n_cal_pool = len(f_cal['ids'])
    sub_cal = feat_take(f_cal, ix)
    groups = sub_cal['groups']
    n_g = int(len(np.unique(groups)))
    wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)

    t_qp0 = time.time()
    cands, _, _ = fit_candidates(f_src, sub_cal, tb['reg_cfg'], seed=seed, include_ess_ablation=False, include_extended=False)
    qp_time = time.time() - t_qp0
    wm = cands['Controlled_M']['weights']
    wj = cands['Controlled_J']['weights']
    j_feas = cands['Controlled_J'].get('fallback') == 'none'

    ap_unw = tb['ap_unw']
    ap_m = s8._ap_map(tb['src_packs'], wm, panel)
    ap_j = s8._ap_map(tb['src_packs'], wj, panel)
    direct_full = s8._ap_map(tb['cal_packs'], wcal, panel)
    d_ok = all(np.isfinite(list(direct_full.values())))
    direct_with_unw_fb = dict(direct_full) if d_ok else dict(ap_unw)

    # Observed panel for Rule 2
    if d_ok:
        cal_obs, pj_obs, pu_obs = direct_full, ap_j, ap_unw
    else:
        obs_panel = s8._observed_panel_in_cal(tb['cal_packs'], wcal, panel)
        if obs_panel:
            cal_obs = s8._ap_map(tb['cal_packs'], wcal, obs_panel)
            pj_obs = s8._ap_map(tb['src_packs'], wj, obs_panel)
            pu_obs = s8._ap_map(tb['src_packs'], np.ones(len(f_src['ids']), float), obs_panel)
        else:
            cal_obs = pj_obs = pu_obs = None

    cal_sm = int(tb['cal_sm'][ix].sum())
    cal_lg = int(tb['cal_lg'][ix].sum())

    use_j_full, g_full = pre_eval_composition_alignment_gate(
        j_feasible=j_feas, source_small_count=tb['src_sm_tot'], source_large_count=tb['src_lg_tot'],
        cal_small_count=cal_sm, cal_large_count=cal_lg,
        cal_scores_obs=cal_obs, proxy_j_scores_obs=pj_obs, proxy_unw_scores_obs=pu_obs,
        flip_threshold=2.0, residual_ratio_threshold=0.70,
    )
    use_j_flip, _ = pre_eval_composition_alignment_gate(
        j_feasible=j_feas, source_small_count=tb['src_sm_tot'], source_large_count=tb['src_lg_tot'],
        cal_small_count=cal_sm, cal_large_count=cal_lg,
        cal_scores_obs=cal_obs, proxy_j_scores_obs=pj_obs, proxy_unw_scores_obs=pu_obs,
        flip_threshold=2.0, residual_ratio_threshold=1e9,
    )
    use_j_rho, _ = pre_eval_composition_alignment_gate(
        j_feasible=j_feas, source_small_count=tb['src_sm_tot'], source_large_count=tb['src_lg_tot'],
        cal_small_count=cal_sm, cal_large_count=cal_lg,
        cal_scores_obs=cal_obs, proxy_j_scores_obs=pj_obs, proxy_unw_scores_obs=pu_obs,
        flip_threshold=0.0, residual_ratio_threshold=0.70,
    )

    cov_sample = cov_lw = None
    if need_cov and d_ok and n_g >= min_g_for_cov:
        cov_sample, cov_lw, _ = _compute_boot_replicates_fast(tb['cal_packs'], mids, ix, groups, panel, seed=seed + 901, draws=128)

    return {
        'ix': ix, 'B': int(len(ix)), 'G': n_g, 'j_feas': j_feas, 'd_ok': d_ok, 'qp_time': qp_time,
        'wm': wm, 'wj': wj, 'ap_unw': ap_unw, 'ap_m': ap_m, 'ap_j': ap_j,
        'direct_full': direct_full, 'direct_fb': direct_with_unw_fb,
        'use_j_full': bool(use_j_full),
        'use_j_flip': bool(use_j_flip),
        'use_j_rho': bool(use_j_rho),
        'flip_val': float(g_full.get('flip_ratio_cal', float('nan'))),
        'rho_val': float(g_full.get('rho_cal', float('nan'))),
        'cov_sample': cov_sample, 'cov_lw': cov_lw,
    }


def run_all():
    t0 = time.time()
    paths = read(ROOT / 'configs/paths.json')
    specs = _load_all_specs()

    # Build 7 core task bundles (shared COCO Source inferred ONCE!)
    task_defs = [
        ('COCO_ExDark_Pre12', 'stage2_multidomain_12m_20261203_221600', 'coco_exdark', 'pre12', 'shared_coco_src_pre12', 'exdark_cal_pre12'),
        ('COCO_VOC_Pre12', 'stage2_multidomain_12m_20261203_221600', 'coco_voc2007', 'pre12', 'shared_coco_src_pre12', 'voc_cal_pre12'),
        ('COCO_ExDark_Scr12', 'stage7e_coco_from_scratch_eval_20261208', 'coco_exdark', 'scr12', 'shared_coco_src_scr12', 'exdark_cal_scr12'),
        ('COCO_Control_Pre12', 'stage6_coco_control_12m_20261205_150604', 'coco_control', 'pre12', 'shared_coco_src_pre12', 'control_cal_pre12'),
        ('BDD_Day2Night_Pre12', 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_day_to_night', 'pre12', 'bdd_day_src_pre12', 'bdd_night_cal_pre12'),
        ('COCO_VisDrone_Pre12', 'stage4_coco_visdrone_12m_20261205_075752', 'coco_visdrone', 'pre12', 'shared_coco_src_pre12', 'visdrone_cal_pre12'),
        ('VisDrone_UAVDT_Aer12', 'stage1_aerial_uavdt_20261203_221601', 'aerial_uavdt', 'aerial12', 'visdrone_src_aer12', 'uavdt_cal_aer12'),
    ]
    bundles = {td[0]: _build_task_bundle(*td, specs=specs, paths=paths) for td in task_defs}

    # Pre-evaluate archived draws for budgets {64, 128, 256} (and 512 where available) across all 7 tasks
    print('[10B-2] Evaluating archived draws across 7 core tasks...', flush=True)
    eval_cache: dict[tuple[str, int], list[dict]] = {}
    for tk, tb in bundles.items():
        avail_bs = sorted({int(r['budget']) for r in tb['recs'] if r.get('sampling', 'image') == 'image'})
        for B in avail_bs:
            if B not in (64, 128, 256, 512):
                continue
            sub_r = [r for r in tb['recs'] if r.get('sampling', 'image') == 'image' and int(r['budget']) == B]
            dlist = []
            for r in sub_r:
                ix = np.asarray(r['indices'], int)
                dlist.append(_evaluate_draw_rich(tb, ix, int(r['seed']), need_cov=True, min_g_for_cov=8))
            eval_cache[(tk, B)] = dlist
            print(f'  [OK] {tk:22s} B={B:3d}: R={len(dlist):2d}, DC_ok={100*np.mean([x["d_ok"] for x in dlist]):5.1f}%, '
                  f'useJ={100*np.mean([x["use_j_full"] for x in dlist]):5.1f}%', flush=True)

    # ------------------------------------------------------------------
    # EXP #4 & #21: Three-Tier DirectCal Fallback Fairness + #15 Absolute AP MAE / Bias
    # ------------------------------------------------------------------
    fb_rows = []
    abs_rows = []
    for (tk, B), dlist in eval_cache.items():
        tb = bundles[tk]
        mids, tgt, unw = tb['mids'], tb['target_ap'], tb['ap_unw']
        dc_full_gaps, pg_full_gaps, pg_matched_gaps = [], [], []
        dc_full_regs, pg_full_regs, pg_matched_regs = [], [], []
        dc_ok_flags = []

        # Collect method vectors for #15 Absolute AP metrics
        method_vecs: dict[str, list[dict[str, float]]] = {
            'DirectCal': [], 'Unweighted': [], 'Controlled_M': [], 'Controlled_J': [],
            'Fixed_0.75_J': [], 'PG_JARS': [], 'PG_JARS_MatchedFB': [],
        }

        for d in dlist:
            gmax = d['G'] / (d['G'] + 25.0)
            s3_ok = d['d_ok'] and d['G'] >= 20 and d['cov_sample'] is not None
            anc_pg = d['ap_j'] if d['use_j_full'] else d['ap_unw']
            y_pg = _apply_shrinkage_cov(mids, d['direct_full'], anc_pg, d['cov_sample'], gmax, s3_ok)
            # Matched-fallback PG-JARS: if DirectCal is NOT evaluable (missing class), force BOTH to fall back to Unweighted!
            y_pg_matched = y_pg if d['d_ok'] else dict(d['ap_unw'])
            y_f75 = _apply_shrinkage_cov(mids, d['direct_full'], d['ap_j'], d['cov_sample'], 0.75, s3_ok)
            y_dc = d['direct_fb']

            m_dc = _eval_vec_metrics(y_dc, tgt, unw, mids)
            m_pg = _eval_vec_metrics(y_pg, tgt, unw, mids)
            m_pm = _eval_vec_metrics(y_pg_matched, tgt, unw, mids)

            dc_full_gaps.append(m_dc['Gap']); pg_full_gaps.append(m_pg['Gap']); pg_matched_gaps.append(m_pm['Gap'])
            dc_full_regs.append(m_dc['Top1_Regret']); pg_full_regs.append(m_pg['Top1_Regret']); pg_matched_regs.append(m_pm['Top1_Regret'])
            dc_ok_flags.append(bool(d['d_ok']))

            method_vecs['DirectCal'].append(y_dc)
            method_vecs['Unweighted'].append(d['ap_unw'])
            method_vecs['Controlled_M'].append(d['ap_m'])
            method_vecs['Controlled_J'].append(d['ap_j'])
            method_vecs['Fixed_0.75_J'].append(y_f75)
            method_vecs['PG_JARS'].append(y_pg)
            method_vecs['PG_JARS_MatchedFB'].append(y_pg_matched)

        # Tier 1: Full-policy; Tier 2: Common-valid (d_ok=True); Tier 3: Matched-fallback (same Unw fallback when d_ok=False)
        p_full = s8._paired(pg_full_gaps, dc_full_gaps)
        p_match = s8._paired(pg_matched_gaps, dc_full_gaps)
        c_idx = [i for i, ok in enumerate(dc_ok_flags) if ok]
        if len(c_idx) >= 2:
            p_comm = s8._paired([pg_full_gaps[i] for i in c_idx], [dc_full_gaps[i] for i in c_idx])
            dc_comm_m = float(np.mean([dc_full_gaps[i] for i in c_idx]))
            pg_comm_m = float(np.mean([pg_full_gaps[i] for i in c_idx]))
        else:
            p_comm = {'diff': float('nan'), 'ci_lo': float('nan'), 'ci_hi': float('nan'), 'p': float('nan')}
            dc_comm_m = pg_comm_m = float('nan')

        fb_rows.append({
            'task': tk, 'budget': B, 'n_designs': len(dlist),
            'DC_valid_count': len(c_idx), 'DC_valid_rate': float(len(c_idx) / len(dlist)),
            'Full_DC_Gap': float(np.mean(dc_full_gaps)), 'Full_PG_Gap': float(np.mean(pg_full_gaps)),
            'Full_diff': p_full['diff'], 'Full_p': p_full['p'],
            'Common_DC_Gap': dc_comm_m, 'Common_PG_Gap': pg_comm_m,
            'Common_diff': p_comm['diff'], 'Common_p': p_comm['p'],
            'MatchedFB_DC_Gap': float(np.mean(dc_full_gaps)), 'MatchedFB_PG_Gap': float(np.mean(pg_matched_gaps)),
            'MatchedFB_diff': p_match['diff'], 'MatchedFB_p': p_match['p'],
            'Full_DC_Regret': float(np.mean(dc_full_regs)), 'Full_PG_Regret': float(np.mean(pg_full_regs)),
            'MatchedFB_PG_Regret': float(np.mean(pg_matched_regs)),
        })

        for mname, vlist in method_vecs.items():
            ms = [_eval_vec_metrics(v, tgt, unw, mids) for v in vlist]
            abs_rows.append({
                'task': tk, 'budget': B, 'method': mname, 'n_designs': len(vlist),
                'AP_MAE_mean': float(np.mean([x['AP_MAE'] for x in ms])),
                'AP_MAE_SD': float(np.std([x['AP_MAE'] for x in ms], ddof=1)) if len(ms) > 1 else 0.0,
                'AP_Bias_mean': float(np.mean([x['AP_Bias'] for x in ms])),
                'Gap_MAE_mean': float(np.mean([x['Gap'] for x in ms])),
                'Top1_Regret_mean': float(np.mean([x['Top1_Regret'] for x in ms])),
                'Kendall_tau_b_mean': float(np.mean([x['Kendall_tau_b'] for x in ms])),
            })

    write_csv(OUT / 'STAGE10B_FALLBACK_FAIRNESS_3TIER.csv', fb_rows)
    write_csv(OUT / 'STAGE10B_ABSOLUTE_AP_METRICS.csv', abs_rows)
    print('[10B-#4/#15/#21] Saved 3-tier fallback fairness & absolute AP metrics!', flush=True)

    # ------------------------------------------------------------------
    # EXP #8: Unified 8-Row Core Module Ablation & EXP #11: Gate Quality Metrics & EXP #6: Linear Blends
    # ------------------------------------------------------------------
    abl_rows = []
    gate_q_rows = []
    blend_rows = []
    for tk in ('COCO_VOC_Pre12', 'COCO_ExDark_Pre12', 'COCO_ExDark_Scr12', 'COCO_Control_Pre12', 'BDD_Day2Night_Pre12'):
        tb = bundles[tk]
        mids, tgt, unw = tb['mids'], tb['target_ap'], tb['ap_unw']
        for B in (64, 256):
            if (tk, B) not in eval_cache:
                continue
            dlist = eval_cache[(tk, B)]
            # 8 unified module variants
            vmap = {
                '1_DirectCal': [], '2_Unweighted_Anchor': [], '3_Controlled_M': [], '4_Controlled_J': [],
                '5_Gated_Joint_NoShrink': [], '6_Joint_AdaptShrink_NoGate': [],
                '7_Gated_Joint_Fixed075': [], '8_PG_JARS_Full': [],
            }
            blmap = {
                'DirectCal': [], 'Linear_Fixed_050': [], 'Linear_VarAware': [],
                'Linear_BudgetAdapt': [], 'Linear_GroupAdapt': [], 'PG_JARS': [],
            }
            # Gate quality tracking (post-hoc beneficial = Gap(ap_j) < Gap(ap_unw) on held-out Eval)
            g_variants = {'No_Gate': [], 'FlipOnly': [], 'RhoOnly': [], 'Full_Gate': []}
            for d in dlist:
                gmax = d['G'] / (d['G'] + 25.0)
                bmax = d['B'] / (d['B'] + 25.0)
                s3_ok = d['d_ok'] and d['G'] >= 20 and d['cov_sample'] is not None
                anc_full = d['ap_j'] if d['use_j_full'] else d['ap_unw']
                anc_flip = d['ap_j'] if d['use_j_flip'] else d['ap_unw']
                anc_rho = d['ap_j'] if d['use_j_rho'] else d['ap_unw']

                y_pg = _apply_shrinkage_cov(mids, d['direct_full'], anc_full, d['cov_sample'], gmax, s3_ok)
                y_j_adapt = _apply_shrinkage_cov(mids, d['direct_full'], d['ap_j'], d['cov_sample'], gmax, s3_ok)
                y_g_f75 = _apply_shrinkage_cov(mids, d['direct_full'], anc_full, d['cov_sample'], 0.75, s3_ok)

                vmap['1_DirectCal'].append(d['direct_fb'])
                vmap['2_Unweighted_Anchor'].append(d['ap_unw'])
                vmap['3_Controlled_M'].append(d['ap_m'])
                vmap['4_Controlled_J'].append(d['ap_j'])
                vmap['5_Gated_Joint_NoShrink'].append(anc_full)
                vmap['6_Joint_AdaptShrink_NoGate'].append(y_j_adapt)
                vmap['7_Gated_Joint_Fixed075'].append(y_g_f75)
                vmap['8_PG_JARS_Full'].append(y_pg)

                blmap['DirectCal'].append(d['direct_fb'])
                blmap['Linear_Fixed_050'].append(_linear_blend(mids, d['ap_unw'], d['direct_full'], 0.50, d['d_ok']))
                blmap['Linear_VarAware'].append(_variance_aware_blend(mids, d['ap_unw'], d['direct_full'], d['cov_sample'], d['d_ok']))
                blmap['Linear_BudgetAdapt'].append(_linear_blend(mids, d['ap_unw'], d['direct_full'], bmax, d['d_ok']))
                blmap['Linear_GroupAdapt'].append(_linear_blend(mids, d['ap_unw'], d['direct_full'], gmax, d['d_ok']))
                blmap['PG_JARS'].append(y_pg)

                # Post-hoc oracle label: is Stage-1 J better than Unweighted on Eval?
                gap_j = _eval_vec_metrics(d['ap_j'], tgt, unw, mids)['Gap']
                gap_u = _eval_vec_metrics(d['ap_unw'], tgt, unw, mids)['Gap']
                j_is_beneficial = (gap_j < gap_u - 1e-9)
                j_is_harmful = (gap_j > gap_u + 1e-9)

                for gname, act_flag, anc_g in (
                    ('No_Gate', d['j_feas'], d['ap_j'] if d['j_feas'] else d['ap_unw']),
                    ('FlipOnly', d['use_j_flip'], anc_flip),
                    ('RhoOnly', d['use_j_rho'], anc_rho),
                    ('Full_Gate', d['use_j_full'], anc_full),
                ):
                    y_g = _apply_shrinkage_cov(mids, d['direct_full'], anc_g, d['cov_sample'], gmax, s3_ok)
                    g_variants[gname].append({
                        'Gap': _eval_vec_metrics(y_g, tgt, unw, mids)['Gap'],
                        'activated': float(act_flag),
                        'harmful_act': float(act_flag and j_is_harmful),
                        'beneficial_rej': float((not act_flag) and j_is_beneficial),
                        'j_beneficial': float(j_is_beneficial),
                        'j_harmful': float(j_is_harmful),
                    })

            for vn, vl in vmap.items():
                ms = [_eval_vec_metrics(v, tgt, unw, mids) for v in vl]
                abl_rows.append({
                    'task': tk, 'budget': B, 'variant': vn, 'n_designs': len(vl),
                    'Gap_MAE': float(np.mean([x['Gap'] for x in ms])),
                    'Gap_SD': float(np.std([x['Gap'] for x in ms], ddof=1)),
                    'AP_MAE': float(np.mean([x['AP_MAE'] for x in ms])),
                    'Top1_Regret': float(np.mean([x['Top1_Regret'] for x in ms])),
                    'Kendall_tau_b': float(np.mean([x['Kendall_tau_b'] for x in ms])),
                })
            for bn, bl in blmap.items():
                ms = [_eval_vec_metrics(v, tgt, unw, mids) for v in bl]
                blend_rows.append({
                    'task': tk, 'budget': B, 'method': bn, 'n_designs': len(bl),
                    'Gap_MAE': float(np.mean([x['Gap'] for x in ms])),
                    'AP_MAE': float(np.mean([x['AP_MAE'] for x in ms])),
                    'Top1_Regret': float(np.mean([x['Top1_Regret'] for x in ms])),
                })
            for gn, gl in g_variants.items():
                n_harm = sum(x['j_harmful'] for x in gl)
                n_ben = sum(x['j_beneficial'] for x in gl)
                gate_q_rows.append({
                    'task': tk, 'budget': B, 'gate_variant': gn, 'n_designs': len(gl),
                    'Gap_MAE': float(np.mean([x['Gap'] for x in gl])),
                    'activation_rate': float(np.mean([x['activated'] for x in gl])),
                    'harmful_activation_rate_overall': float(np.mean([x['harmful_act'] for x in gl])),
                    'harmful_activation_given_harmful': float(sum(x['harmful_act'] for x in gl) / n_harm) if n_harm > 0 else 0.0,
                    'beneficial_rejection_rate_overall': float(np.mean([x['beneficial_rej'] for x in gl])),
                    'beneficial_rejection_given_beneficial': float(sum(x['beneficial_rej'] for x in gl) / n_ben) if n_ben > 0 else 0.0,
                })

    write_csv(OUT / 'STAGE10B_UNIFIED_8ROW_ABLATION.csv', abl_rows)
    write_csv(OUT / 'STAGE10B_LINEAR_BLEND_BASELINES.csv', blend_rows)
    write_csv(OUT / 'STAGE10B_GATE_QUALITY_METRICS.csv', gate_q_rows)
    print('[10B-#6/#8/#11] Saved 8-row ablation, linear blends, and gate quality metrics!', flush=True)

    # ------------------------------------------------------------------
    # EXP #9: Controlled Shrinkage-Cap Sweep (Fixed 0.50/0.75/0.90/1.00 vs B/(B+25) vs G/(G+25))
    # ------------------------------------------------------------------
    cap_rows = []
    for tk in ('COCO_ExDark_Pre12', 'COCO_VOC_Pre12', 'BDD_Day2Night_Pre12', 'COCO_VisDrone_Pre12'):
        tb = bundles[tk]
        mids, tgt, unw = tb['mids'], tb['target_ap'], tb['ap_unw']
        for B in (64, 128, 256, 512):
            if (tk, B) not in eval_cache:
                continue
            dlist = eval_cache[(tk, B)]
            caps = [
                ('Fixed_0.50', lambda d: 0.50),
                ('Fixed_0.75', lambda d: 0.75),
                ('Fixed_0.90', lambda d: 0.90),
                ('Fixed_1.00', lambda d: 1.00),
                ('BudgetAdapt_B25', lambda d: d['B'] / (d['B'] + 25.0)),
                ('GroupAdapt_G25', lambda d: d['G'] / (d['G'] + 25.0)),
            ]
            for cname, cap_fn in caps:
                preds = []
                for d in dlist:
                    s3_ok = d['d_ok'] and d['G'] >= 20 and d['cov_sample'] is not None
                    anc = d['ap_j'] if d['use_j_full'] else d['ap_unw']
                    preds.append(_apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_sample'], cap_fn(d), s3_ok))
                gaps = [_eval_vec_metrics(p, tgt, unw, mids)['Gap'] for p in preds]
                b2, vr, mse = _bias_var_mse_pairs(preds, tgt, mids)
                cap_rows.append({
                    'task': tk, 'budget': B, 'cap_strategy': cname, 'n_designs': len(dlist),
                    'mean_G': float(np.mean([d['G'] for d in dlist])),
                    'Gap_MAE': float(np.mean(gaps)), 'Bias2': b2, 'Var': vr, 'MSE': mse,
                })
    write_csv(OUT / 'STAGE10B_SHRINKAGE_CAP_CONTROLLED.csv', cap_rows)
    print('[10B-#9] Saved controlled shrinkage-cap sweep!', flush=True)

    # ------------------------------------------------------------------
    # EXP #10 (P0 CORE): Decoupled B vs. G Controlled Experiment on BDD Day->Night & COCO->VisDrone!
    # ------------------------------------------------------------------
    decouple_rows = []
    for tk, fixed_B_G_grid, fixed_G_B_grid in [
        ('BDD_Day2Night_Pre12', (64, [8, 16, 20, 32, 64]), (20, [32, 64, 128, 256])),
        ('COCO_VisDrone_Pre12', (64, [8, 16, 20, 32, 39]), (20, [32, 64, 128, 256])),
    ]:
        tb = bundles[tk]
        mids, tgt, unw = tb['mids'], tb['target_ap'], tb['ap_unw']
        imgs_cal = sorted(tb['ds_cal']['images'], key=lambda x: x['id'])
        grp_arr = np.array([str(im.get('group_id', im['id'])) for im in imgs_cal])
        uniq_g = np.unique(grp_arr)
        g2idx = {g: np.flatnonzero(grp_arr == g) for g in uniq_g}
        icc = _intra_group_icc(tb['cal_packs'], mids, tb['ds_cal'], tb['panel'])
        print(f'[10B-#10] Running B vs G decoupling on {tk} (Cal pool groups={len(uniq_g)}, ICC={icc:.3f})...', flush=True)

        # Build helper: sample EXACTLY B images distributed as evenly as possible across EXACTLY G randomly chosen groups
        def _sample_bg(B_tgt: int, G_tgt: int, rng: np.random.Generator) -> np.ndarray | None:
            # Prefer groups with >= ceil(B/G) images when B > G so we can sample without replacement when possible
            need_per = int(np.ceil(B_tgt / G_tgt))
            elig = [g for g in uniq_g if len(g2idx[g]) >= need_per]
            if len(elig) >= G_tgt:
                chosen_g = rng.choice(elig, size=G_tgt, replace=False)
                ix_out = []
                base_q, rem = divmod(B_tgt, G_tgt)
                for gi, g in enumerate(chosen_g):
                    take_k = base_q + (1 if gi < rem else 0)
                    ix_out.extend(rng.choice(g2idx[g], size=take_k, replace=False).tolist())
                return np.asarray(ix_out, dtype=int)
            # Fallback: pick top-size groups + remaining randomly, sample with replacement within small groups if needed
            elig_all = sorted(uniq_g, key=lambda g: len(g2idx[g]), reverse=True)
            pool_g = elig_all[:max(G_tgt * 2, min(len(elig_all), G_tgt + 20))]
            chosen_g = rng.choice(pool_g, size=min(G_tgt, len(pool_g)), replace=False)
            ix_out = []
            base_q, rem = divmod(B_tgt, len(chosen_g))
            for gi, g in enumerate(chosen_g):
                take_k = base_q + (1 if gi < rem else 0)
                pool_i = g2idx[g]
                ix_out.extend(rng.choice(pool_i, size=take_k, replace=(len(pool_i) < take_k)).tolist())
            return np.asarray(ix_out, dtype=int)

        suites = []
        B_fix, G_list = fixed_B_G_grid
        for G_val in G_list:
            suites.append(('FixB_VaryG', B_fix, G_val))
        G_fix, B_list = fixed_G_B_grid
        for B_val in B_list:
            suites.append(('FixG_VaryB', B_val, G_fix))

        n_reps_bg = 20
        for sname, B_val, G_val in suites:
            rng = np.random.default_rng(20261220 + B_val * 31 + G_val * 7)
            preds_by_m = {'DirectCal': [], 'Fixed_0.75': [], 'BudgetAdapt_B25': [], 'GroupAdapt_G25_NoFloor': [], 'PG_JARS_G25_Floor20': []}
            actual_Gs = []
            for r_i in range(n_reps_bg):
                ix = _sample_bg(B_val, G_val, rng)
                d = _evaluate_draw_rich(tb, ix, seed=5000 + r_i, need_cov=True, min_g_for_cov=4)
                actual_Gs.append(d['G'])
                anc = d['ap_j'] if d['use_j_full'] else d['ap_unw']
                cov_ok_any = d['d_ok'] and d['cov_sample'] is not None
                cov_ok_20 = cov_ok_any and d['G'] >= 20
                preds_by_m['DirectCal'].append(d['direct_fb'])
                preds_by_m['Fixed_0.75'].append(_apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_sample'], 0.75, cov_ok_any))
                preds_by_m['BudgetAdapt_B25'].append(_apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_sample'], B_val / (B_val + 25.0), cov_ok_any))
                preds_by_m['GroupAdapt_G25_NoFloor'].append(_apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_sample'], d['G'] / (d['G'] + 25.0), cov_ok_any))
                preds_by_m['PG_JARS_G25_Floor20'].append(_apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_sample'], d['G'] / (d['G'] + 25.0), cov_ok_20))

            for mname, plist in preds_by_m.items():
                gaps = [_eval_vec_metrics(p, tgt, unw, mids)['Gap'] for p in plist]
                regs = [_eval_vec_metrics(p, tgt, unw, mids)['Top1_Regret'] for p in plist]
                b2, vr, mse = _bias_var_mse_pairs(plist, tgt, mids)
                decouple_rows.append({
                    'task': tk, 'suite': sname, 'B': B_val, 'G_target': G_val,
                    'G_actual_mean': float(np.mean(actual_Gs)), 'pool_ICC': icc,
                    'method': mname, 'n_reps': n_reps_bg,
                    'Gap_MAE': float(np.mean(gaps)), 'Gap_SD': float(np.std(gaps, ddof=1)),
                    'Top1_Regret': float(np.mean(regs)), 'Bias2': b2, 'Var': vr, 'MSE': mse,
                })
            print(f'  [{tk[:12]:12s} {sname:10s}] B={B_val:3d} G={G_val:2d} -> '
                  f'DC={np.mean([_eval_vec_metrics(p, tgt, unw, mids)["Gap"] for p in preds_by_m["DirectCal"]]):.3f} '
                  f'Fix75={np.mean([_eval_vec_metrics(p, tgt, unw, mids)["Gap"] for p in preds_by_m["Fixed_0.75"]]):.3f} '
                  f'B_Ad={np.mean([_eval_vec_metrics(p, tgt, unw, mids)["Gap"] for p in preds_by_m["BudgetAdapt_B25"]]):.3f} '
                  f'G_Ad={np.mean([_eval_vec_metrics(p, tgt, unw, mids)["Gap"] for p in preds_by_m["GroupAdapt_G25_NoFloor"]]):.3f} '
                  f'PG20={np.mean([_eval_vec_metrics(p, tgt, unw, mids)["Gap"] for p in preds_by_m["PG_JARS_G25_Floor20"]]):.3f}', flush=True)

    write_csv(OUT / 'STAGE10B_B_VS_G_DECOUPLED.csv', decouple_rows)

    # ------------------------------------------------------------------
    # EXP #16: Sample-Size-Matched SplitCal 3-Way Control (Shared-256 vs Shared-128 vs Split-128+128)
    # ------------------------------------------------------------------
    split_rows = []
    for tk in ('COCO_ExDark_Pre12', 'COCO_VOC_Pre12', 'BDD_Day2Night_Pre12'):
        tb = bundles[tk]
        mids, tgt, unw = tb['mids'], tb['target_ap'], tb['ap_unw']
        d256 = eval_cache[(tk, 256)]
        d128 = eval_cache[(tk, 128)]
        g_shared256, g_shared128, g_split128 = [], [], []
        for idx_r, d in enumerate(d256):
            # Shared-256
            s3_ok = d['d_ok'] and d['G'] >= 20 and d['cov_sample'] is not None
            y256 = _apply_shrinkage_cov(mids, d['direct_full'], d['ap_j'] if d['use_j_full'] else d['ap_unw'], d['cov_sample'], d['G'] / (d['G'] + 25.0), s3_ok)
            g_shared256.append(_eval_vec_metrics(y256, tgt, unw, mids)['Gap'])

            # Shared-128 (nested first 128 of same replicate)
            ds = d128[idx_r]
            s3_s = ds['d_ok'] and ds['G'] >= 20 and ds['cov_sample'] is not None
            y128 = _apply_shrinkage_cov(mids, ds['direct_full'], ds['ap_j'] if ds['use_j_full'] else ds['ap_unw'], ds['cov_sample'], ds['G'] / (ds['G'] + 25.0), s3_s)
            g_shared128.append(_eval_vec_metrics(y128, tgt, unw, mids)['Gap'])

            # Group-disjoint Split-128+128 (half A for matching & gating, disjoint half B for shrinkage & DirectCal)
            ix256 = d['ix']
            sub_f = feat_take(tb['f_cal'], ix256)
            grps = sub_f['groups']
            ug = np.unique(grps)
            rng = np.random.default_rng(7000 + idx_r)
            perm_g = rng.permutation(ug)
            half_a_g = set(perm_g[:len(perm_g) // 2].tolist())
            ix_a = np.array([ix256[i] for i in range(len(ix256)) if grps[i] in half_a_g], int)
            ix_b = np.array([ix256[i] for i in range(len(ix256)) if grps[i] not in half_a_g], int)
            da = _evaluate_draw_rich(tb, ix_a, seed=7100 + idx_r, need_cov=False)
            db = _evaluate_draw_rich(tb, ix_b, seed=7200 + idx_r, need_cov=True, min_g_for_cov=8)
            anc_a = da['ap_j'] if da['use_j_full'] else da['ap_unw']
            s3_b = db['d_ok'] and db['G'] >= 20 and db['cov_sample'] is not None
            y_split = _apply_shrinkage_cov(mids, db['direct_full'], anc_a, db['cov_sample'], db['G'] / (db['G'] + 25.0), s3_b)
            g_split128.append(_eval_vec_metrics(y_split, tgt, unw, mids)['Gap'])

        p_sp_vs_s256 = s8._paired(g_split128, g_shared256)
        p_sp_vs_s128 = s8._paired(g_split128, g_shared128)
        p_s128_vs_s256 = s8._paired(g_shared128, g_shared256)
        split_rows.append({
            'task': tk, 'n_designs': len(d256),
            'Shared256_Gap': float(np.mean(g_shared256)),
            'Shared128_Gap': float(np.mean(g_shared128)),
            'Split128_128_Gap': float(np.mean(g_split128)),
            'Split_minus_Shared256': p_sp_vs_s256['diff'], 'p_Split_vs_Shared256': p_sp_vs_s256['p'],
            'Split_minus_Shared128_DepEffect': p_sp_vs_s128['diff'], 'p_Split_vs_Shared128': p_sp_vs_s128['p'],
            'Shared128_minus_Shared256_SampleSizeEffect': p_s128_vs_s256['diff'],
        })
        print(f'[10B-#16] {tk:20s}: Shared256={np.mean(g_shared256):.3f} | Shared128={np.mean(g_shared128):.3f} | '
              f'Split128+128={np.mean(g_split128):.3f} (DepEffect={p_sp_vs_s128["diff"]:+.3f}, p={p_sp_vs_s128["p"]:.4f})', flush=True)
    write_csv(OUT / 'STAGE10B_SPLITCAL_3WAY_MATCHED.csv', split_rows)

    # ------------------------------------------------------------------
    # EXP #17: G_min Sweep in {8, 12, 16, 20, 24, 32} on BDD Day->Night & VisDrone (fixed B=64, varying G in {8,12,16,20,24,32})
    # ------------------------------------------------------------------
    gmin_rows = []
    for tk in ('BDD_Day2Night_Pre12', 'COCO_VisDrone_Pre12'):
        tb = bundles[tk]
        mids, tgt, unw = tb['mids'], tb['target_ap'], tb['ap_unw']
        imgs_cal = sorted(tb['ds_cal']['images'], key=lambda x: x['id'])
        grp_arr = np.array([str(im.get('group_id', im['id'])) for im in imgs_cal])
        uniq_g = np.unique(grp_arr)
        g2idx = {g: np.flatnonzero(grp_arr == g) for g in uniq_g}

        # Sample a mixed low-to-moderate group testbed (G drawn across {8, 12, 16, 20, 24, 32} at fixed B=64)
        for G_true in (8, 12, 16, 20, 24, 32):
            rng = np.random.default_rng(8000 + G_true)
            draws_g = []
            for r_i in range(15):
                elig = sorted(uniq_g, key=lambda g: len(g2idx[g]), reverse=True)
                pool_g = elig[:max(G_true * 2, min(len(elig), G_true + 15))]
                cg = rng.choice(pool_g, size=min(G_true, len(pool_g)), replace=False)
                ix_o = []
                bq, rm = divmod(64, len(cg))
                for gi, g in enumerate(cg):
                    tk_k = bq + (1 if gi < rm else 0)
                    pi = g2idx[g]
                    ix_o.extend(rng.choice(pi, size=tk_k, replace=(len(pi) < tk_k)).tolist())
                draws_g.append(_evaluate_draw_rich(tb, np.asarray(ix_o, int), seed=8100 + G_true * 30 + r_i, need_cov=True, min_g_for_cov=4))

            for gmin_thr in (8, 12, 16, 20, 24, 32):
                g_nofb, g_fb, g_lw, g_lw_fb = [], [], [], []
                for d in draws_g:
                    anc = d['ap_j'] if d['use_j_full'] else d['ap_unw']
                    gmax = d['G'] / (d['G'] + 25.0)
                    ok_any = d['d_ok'] and d['cov_sample'] is not None
                    ok_thr = ok_any and d['G'] >= gmin_thr
                    y_nofb = _apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_sample'], gmax, ok_any)
                    y_fb = _apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_sample'], gmax, ok_thr)
                    y_lw = _apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_lw'], gmax, ok_any)
                    y_lw_fb = _apply_shrinkage_cov(mids, d['direct_full'], anc, d['cov_lw'], gmax, ok_thr)
                    g_nofb.append(_eval_vec_metrics(y_nofb, tgt, unw, mids)['Gap'])
                    g_fb.append(_eval_vec_metrics(y_fb, tgt, unw, mids)['Gap'])
                    g_lw.append(_eval_vec_metrics(y_lw, tgt, unw, mids)['Gap'])
                    g_lw_fb.append(_eval_vec_metrics(y_lw_fb, tgt, unw, mids)['Gap'])
                gmin_rows.append({
                    'task': tk, 'B': 64, 'G_true': G_true, 'G_min_threshold': gmin_thr, 'n_reps': len(draws_g),
                    'NoFallback_Gap': float(np.mean(g_nofb)), 'GroupFallback_Gap': float(np.mean(g_fb)),
                    'LW_NoFallback_Gap': float(np.mean(g_lw)), 'LW_GroupFallback_Gap': float(np.mean(g_lw_fb)),
                })
    write_csv(OUT / 'STAGE10B_GMIN_SWEEP.csv', gmin_rows)
    print('[10B-#17] Saved G_min sweep table!', flush=True)

    # ------------------------------------------------------------------
    # EXP #18: Full PG-JARS with vs. without SoftDamp (overall Gap, AP_small Gap, Top-1 Regret, trigger rate, runtime)
    # ------------------------------------------------------------------
    sd_rows = []
    for tk in ('COCO_ExDark_Pre12', 'COCO_VOC_Pre12'):
        tb = bundles[tk]
        mids, tgt, unw, panel = tb['mids'], tb['target_ap'], tb['ap_unw'], tb['panel']
        # Also get held-out Eval AP_small target from archived Stage 7AB / Stage 9B or compute from Stage 2!
        # Read archived Stage 7AB multi-metric Eval AP_small if available, else compute on Source/Eval
        s7ab_eval_sm = {}
        try:
            df_mm = pd.read_csv(RUNS / 'stage7ab_cpu_ext_20261206_081930/STAGE7A_MULTIMETRIC_MODEL_AP.csv')
            c_match = 'coco_exdark' if 'ExDark' in tk else 'coco_voc2007'
            sub_sm = df_mm[(df_mm['case'] == c_match) & (df_mm['metric'] == 'AP_small')]
            if not sub_sm.empty:
                s7ab_eval_sm = sub_sm.groupby('model')['target_AP'].first().to_dict()
        except Exception:
            pass
        # Fallback: compute exact Eval AP_small if not in stage7ab CSV
        if len(s7ab_eval_sm) < len(mids):
            case_name = tb['case']
            ds_ev = read(tb['run_dir'] / 'datasets' / case_name / 'Eval.json.gz')
            w_ev = np.ones(len(ds_ev['images']), float)
            ev_packs = {
                m: s8._get_or_build_pack(CACHE, f'{case_name}_eval_pre12', f'{tk}_eval', ds_ev, specs[m], paths, tb['conf']['inference'], tb['conf']['cases'][case_name]['target_prediction_map'], panel, tuple(tb['conf']['feature_schema']['scale_edges']))
                for m in mids
            }
            s7ab_eval_sm = {m: float(weighted_ap(ev_packs[m], w_ev, area='small', panel=panel)['ap']) for m in mids}

        w_unw_vec = np.ones(len(tb['f_src']['ids']), float)
        ap_unw_sm = {m: float(weighted_ap(tb['src_packs'][m], w_unw_vec, area='small', panel=panel)['ap']) for m in mids}

        for B in (64, 128, 256):
            dlist = eval_cache[(tk, B)]
            for lam_sd in (0.0, 0.25, 0.50):
                gaps_all, gaps_sm, regs_all = [], [], []
                trig_cnt = 0
                t_sd = 0.0
                for d in dlist:
                    t1 = time.time()
                    # Trigger SoftDamp only when PG-JARS activates Stage-1 J and lam_sd > 0
                    trig = bool(d['use_j_full'] and lam_sd > 0.0)
                    if trig:
                        trig_cnt += 1
                        w_eff = (1.0 - lam_sd) * d['wj'] + lam_sd * w_unw_vec
                        anc_all = s8._ap_map(tb['src_packs'], w_eff, panel)
                        anc_sm = {m: float(weighted_ap(tb['src_packs'][m], w_eff, area='small', panel=panel)['ap']) for m in mids}
                    else:
                        anc_all = d['ap_j'] if d['use_j_full'] else d['ap_unw']
                        w_eff = d['wj'] if d['use_j_full'] else w_unw_vec
                        anc_sm = {m: float(weighted_ap(tb['src_packs'][m], w_eff, area='small', panel=panel)['ap']) for m in mids}
                    t_sd += (time.time() - t1)

                    s3_ok = d['d_ok'] and d['G'] >= 20 and d['cov_sample'] is not None
                    y_all = _apply_shrinkage_cov(mids, d['direct_full'], anc_all, d['cov_sample'], d['G'] / (d['G'] + 25.0), s3_ok)
                    m_all = _eval_vec_metrics(y_all, tgt, unw, mids)
                    gaps_all.append(m_all['Gap'])
                    regs_all.append(m_all['Top1_Regret'])
                    # Small-object Gap MAE (stage-1 anchor after gating/SoftDamp, since full-panel Cal AP_small is often 0% available on ExDark)
                    v_sm = np.array([anc_sm[m] for m in mids], float)
                    t_sm = np.array([s7ab_eval_sm[m] for m in mids], float)
                    a_i, b_i = np.array(list(combinations(range(len(mids)), 2))).T
                    gaps_sm.append(float(np.mean(np.abs((v_sm[a_i] - v_sm[b_i]) - (t_sm[a_i] - t_sm[b_i])))))

                sd_rows.append({
                    'task': tk, 'budget': B, 'method': 'PG_JARS_no_SoftDamp' if lam_sd == 0.0 else f'PG_JARS_SoftDamp_{lam_sd:.2f}',
                    'lambda': lam_sd, 'n_designs': len(dlist),
                    'trigger_rate': float(trig_cnt / len(dlist)),
                    'GapMAE_overall': float(np.mean(gaps_all)),
                    'GapMAE_small_anchor': float(np.mean(gaps_sm)),
                    'Top1_Regret_overall': float(np.mean(regs_all)),
                    'mean_extra_ms_per_draw': 1000.0 * t_sd / max(len(dlist), 1),
                })
    write_csv(OUT / 'STAGE10B_FULL_PGJARS_SOFTDAMP.csv', sd_rows)
    print('[10B-#18] Saved Full PG-JARS w/ vs w/o SoftDamp table!', flush=True)

    # ------------------------------------------------------------------
    # EXP #5: External Competitive Baselines on BDD Day->Night & VisDrone->UAVDT (B=32, 64, 128, 256)
    # ------------------------------------------------------------------
    ext_rows = []
    for tk in ('BDD_Day2Night_Pre12', 'VisDrone_UAVDT_Aer12'):
        tb = bundles[tk]
        mids, tgt, unw, panel = tb['mids'], tb['target_ap'], tb['ap_unw'], tb['panel']
        print(f'[10B-#5] Extracting ResNet-18 embeddings & running external competitive baselines on {tk}...', flush=True)
        src_emb = frozen_embeddings(CACHE / 'emb', tb['ds_src'], paths, f'{tk}_src', f'{tk}_src')
        cal_emb = frozen_embeddings(CACHE / 'emb', tb['ds_cal'], paths, f'{tk}_cal', f'{tk}_cal')
        f_src, f_cal = tb['f_src'], tb['f_cal']

        # Gather or build B=32, 64, 128, 256 draws (use archived recs where present; sample B=32 nested prefix if absent)
        recs64 = [r for r in tb['recs'] if r.get('sampling', 'image') == 'image' and int(r['budget']) == 64]
        for B in (32, 64, 128, 256):
            sub_r = [r for r in tb['recs'] if r.get('sampling', 'image') == 'image' and int(r['budget']) == B]
            if sub_r:
                ix_list = [(np.asarray(r['indices'], int), int(r['seed'])) for r in sub_r]
            else:
                ix_list = [(np.asarray(r['indices'], int)[:B], int(r['seed'])) for r in recs64]

            m_collect: dict[str, list[dict[str, float]]] = {
                'Unweighted': [], 'IPF_Marginal': [], 'KMM': [], 'DC_IW': [], 'Sinkhorn_OT': [],
                'Controlled_M': [], 'Controlled_J': [], 'DirectCal': [],
                'Linear_GroupAdapt': [], 'Fixed_0.75_J': [], 'PG_JARS': [],
            }
            for ix, sd in ix_list:
                d = _evaluate_draw_rich(tb, ix, sd, need_cov=True, min_g_for_cov=8)
                sub_cal = feat_take(f_cal, ix)
                c_emb = cal_emb[ix]
                c_ext, _, _ = fit_candidates(
                    f_src, sub_cal, tb['reg_cfg'],
                    source_embeddings=src_emb, cal_embeddings=c_emb,
                    seed=sd, include_ess_ablation=False, include_extended=True,
                )
                s3_ok = d['d_ok'] and d['G'] >= 20 and d['cov_sample'] is not None
                gmax = d['G'] / (d['G'] + 25.0)
                anc_pg = d['ap_j'] if d['use_j_full'] else d['ap_unw']
                y_pg = _apply_shrinkage_cov(mids, d['direct_full'], anc_pg, d['cov_sample'], gmax, s3_ok)
                y_f75 = _apply_shrinkage_cov(mids, d['direct_full'], d['ap_j'], d['cov_sample'], 0.75, s3_ok)

                vecs = {
                    'Unweighted': d['ap_unw'],
                    'IPF_Marginal': s8._ap_map(tb['src_packs'], c_ext['IPF_Marginal']['weights'], panel),
                    'KMM': s8._ap_map(tb['src_packs'], c_ext['KMM']['weights'], panel),
                    'DC_IW': s8._ap_map(tb['src_packs'], c_ext['DC_IW']['weights'], panel),
                    'Sinkhorn_OT': s8._ap_map(tb['src_packs'], c_ext['OT_Sinkhorn']['weights'], panel),
                    'Controlled_M': d['ap_m'],
                    'Controlled_J': d['ap_j'],
                    'DirectCal': d['direct_fb'],
                    'Linear_GroupAdapt': _linear_blend(mids, d['ap_unw'], d['direct_full'], gmax, d['d_ok']),
                    'Fixed_0.75_J': y_f75,
                    'PG_JARS': y_pg,
                }
                for mn, vc in vecs.items():
                    m_collect[mn].append(_eval_vec_metrics(vc, tgt, unw, mids))

            for mn, ml in m_collect.items():
                ext_rows.append({
                    'task': tk, 'budget': B, 'method': mn, 'n_designs': len(ml),
                    'Gap_MAE': float(np.mean([x['Gap'] for x in ml])),
                    'Gap_SD': float(np.std([x['Gap'] for x in ml], ddof=1)),
                    'Top1_Regret': float(np.mean([x['Top1_Regret'] for x in ml])),
                    'AP_MAE': float(np.mean([x['AP_MAE'] for x in ml])),
                })
            print(f'  [10B-#5] {tk:20s} B={B:3d}: Unw={np.mean([x["Gap"] for x in m_collect["Unweighted"]]):.3f} '
                  f'KMM={np.mean([x["Gap"] for x in m_collect["KMM"]]):.3f} '
                  f'OT={np.mean([x["Gap"] for x in m_collect["Sinkhorn_OT"]]):.3f} '
                  f'DC={np.mean([x["Gap"] for x in m_collect["DirectCal"]]):.3f} '
                  f'PG={np.mean([x["Gap"] for x in m_collect["PG_JARS"]]):.3f}', flush=True)

    write_csv(OUT / 'STAGE10B_EXTERNAL_BASELINES.csv', ext_rows)
    print(f'[10B-2] ALL Stage 10B core revisions complete in {(time.time() - t0) / 60.0:.1f} min!', flush=True)


if __name__ == '__main__':
    run_all()
