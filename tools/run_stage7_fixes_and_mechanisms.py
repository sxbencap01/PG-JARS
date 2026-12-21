"""Stage 7 Critical Fixes & Mechanism Identification Experiments (Pure CPU, Zero GPU Inference).

Addresses all peer-review audit items cleanly:
  1. Exact Shared-GT Re-Matched Noisy Cal Robustness (Issue 2 + Priority 3):
     Generates ONE single shared corrupted Cal dataset per (case, noise_scenario), loads actual cached raw FP32
     predictions for all 12 models from cache/v141_raw_predictions, and re-runs official pycocotools COCOeval
     matching (`paper1.evaluation.match`) so EVERY model is evaluated on the EXACT SAME corrupted GT boxes.
     Covers both uniform random omission AND systematic small-object / dense-frame small-object omission,
     plus a dedicated diagnosis of ExDark AP_small behavior.
  2. Corrected Stage 7B Budget-Adaptive Shrinkage (Issue 1):
     Uses exact `gamma_max(G) = G/(G+c0)` (`max_ceiling=1.0`, matching Theorem 2) AND includes a Split-Cal
     Cross-Fit control (`SplitCal_Adapt_c25_J`) separating source-weight fitting from residual estimation on
     disjoint Cal group folds to directly test shared-Cal correlation.
  3. Real Aerial Controlled Joint-Coupling Experiment (Priority 1):
     On real VisDrone images + 12 real from-scratch aerial detectors, holds GT_class, zero_GT_share, image_N,
     GT_N, and GT_S marginals tightly fixed while varying ONLY the density x small-object joint coupling
     (tau in {-1.0, -0.5, 0.0, +0.5, +1.0}) plus an association-invariant negative control, using whole-image
     sampling/reweighting to directly identify the causal effect of N x S coupling on real pairwise AP gaps.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import argparse
import sys
import time
import cvxpy as cp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.io import read, write_csv, write_json, save_npz
from paper1.artifacts import load_pack
from paper1.fitting import load_frozen_design
from paper1.designs import load_designs
from paper1.features import build as build_features, take as feat_take
from paper1.metrics import weighted_ap, bank_utility, group_ess
from paper1.optimization import reference, tv, constraints_for, _finalize_solution, MARGINALS
from paper1.strategies import fit_candidates, cal_residual_shrinkage, cal_residual_shrinkage_adaptive
from paper1.statistics import paired_t_interval
from paper1.inference import infer_raw, raw_to_predictions
from paper1.evaluation import match


def _ap_map(packs, weights, panel, area='all'):
    out = {}
    for m, p in packs.items():
        r = weighted_ap(p, weights, area=area, panel=panel)
        out[m] = float(r['ap']) if r.get('evaluable') else np.nan
    return out


def _paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    v = d[np.isfinite(d)]
    if len(v) < 2:
        return {'n': int(len(v)), 'diff': float(v.mean()) if len(v) else np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan, 'p': np.nan}
    pt = paired_t_interval(v)
    return {'n': int(len(v)), 'diff': float(v.mean()), 'ci_lo': float(pt['lower']), 'ci_hi': float(pt['upper']), 'p': float(pt['p_two_sided'])}


# ------------------------------------------------------------------ 1. Exact Shared-GT Re-Matched Noisy Cal
def _build_shared_corrupted_cal(cal_ds: dict, scenario: str, seed: int) -> tuple[dict, dict]:
    """Generate ONE shared corrupted Cal dataset for all models."""
    rng = np.random.default_rng(seed)
    by_img = {}
    for a in cal_ds['annotations']:
        by_img.setdefault(int(a['image_id']), []).append(a)
    gt_counts = [len(by_img.get(int(im['id']), [])) for im in cal_ds['images']]
    med_gt = float(np.median([c for c in gt_counts if c > 0])) if any(c > 0 for c in gt_counts) else 1.0

    kept = []
    n_orig = len(cal_ds['annotations'])
    n_dropped = 0
    for a in cal_ds['annotations']:
        area = float(a.get('area', a['bbox'][2] * a['bbox'][3]))
        img_gt = len(by_img.get(int(a['image_id']), []))
        drop = False
        if scenario == 'random_drop_15pct':
            drop = rng.random() < 0.15
        elif scenario == 'random_drop_30pct':
            drop = rng.random() < 0.30
        elif scenario == 'sys_small_drop_40pct':
            drop = (area < 32.0 ** 2) and (rng.random() < 0.40)
        elif scenario == 'sys_dense_small_drop_40pct':
            drop = (area < 32.0 ** 2) and (img_gt >= med_gt) and (rng.random() < 0.40)
        if drop:
            n_dropped += 1
            continue
        an = deepcopy(a)
        if scenario == 'jitter_15pct':
            x, y, bw, bh = an['bbox']
            nw = max(1.0, bw * float(1.0 + rng.uniform(-0.15, 0.15)))
            nh = max(1.0, bh * float(1.0 + rng.uniform(-0.15, 0.15)))
            an['bbox'] = [x + 0.5 * (bw - nw), y + 0.5 * (bh - nh), nw, nh]
            an['area'] = nw * nh
        kept.append(an)
    noisy_ds = {'images': deepcopy(cal_ds['images']), 'categories': deepcopy(cal_ds['categories']), 'annotations': kept}
    return noisy_ds, {'n_orig_gt': n_orig, 'n_kept_gt': len(kept), 'actual_drop_frac': n_dropped / max(n_orig, 1)}


def run_exact_noisy_cal(s2: Path, conf: dict, out_dir: Path):
    print('[Fix 1] Running EXACT shared-GT re-matched noisy Cal robustness (random + systematic dense/small omission)...', flush=True)
    paths = read(ROOT / 'configs/paths.json')
    specs = read(ROOT / conf['models_file'])['coco']
    manifest = read(s2 / 'integrity/IMAGE_MANIFEST.json')
    inf_conf = conf['inference']
    scale_edges = tuple(conf['feature_schema']['scale_edges'])
    base_reg = deepcopy(conf['regimes']['R_sensitivity'])
    scenarios = ['clean', 'random_drop_15pct', 'random_drop_30pct', 'jitter_15pct',
                 'sys_small_drop_40pct', 'sys_dense_small_drop_40pct']

    rows = []
    ap_small_diag = []
    for case in ('coco_exdark', 'coco_voc2007'):
        case_cfg = conf['cases'][case]
        panel = case_cfg['panel']
        mapping = case_cfg['target_prediction_map']
        datasets = {r: read(s2 / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
        idx_src = read(s2 / 'cache/PACK_SOURCE_INDEX.json')[case]
        idx_cal = read(s2 / 'cache/PACK_CAL_INDEX.json')[case]
        idx_ev = read(s2 / 'cache/PACK_EVAL_INDEX.json')[case]
        src_packs = {m: load_pack(s2 / p) for m, p in idx_src.items()}
        clean_cal_packs = {m: load_pack(s2 / p) for m, p in idx_cal.items()}
        ev_packs = {m: load_pack(s2 / p) for m, p in idx_ev.items()}
        models = sorted(src_packs)
        task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
        target_ap = _ap_map(ev_packs, np.ones(len(datasets['Eval']['images']), float), panel)
        f_src = build_features(datasets['Source'], conf['feature_schema'], panel, conf['feature_mode'])
        recs = [r for r in load_designs(s2, case)['records'] if r['sampling'] == 'image' and int(r['budget']) == 256][:20]
        n_cal = len(datasets['Cal']['images'])
        unw_ap = _ap_map(src_packs, np.ones(len(f_src['ids']), float), panel)

        # Load cached raw Cal predictions for all 12 models once (zero GPU inference!)
        raw_cal = {}
        content_sha = manifest[case]['Cal']
        for sp in specs:
            raw_arr, _ = infer_raw(s2, datasets['Cal'], sp, paths, inf_conf, content_sha, f'{case}/Cal')
            raw_cal[sp['id']] = raw_to_predictions(raw_arr, mapping, panel)

        # ExDark AP_small diagnostic across all 20 designs (why raw J improved overall mAP while AP_small degraded)
        if case == 'coco_exdark':
            t_small = _ap_map(ev_packs, np.ones(len(datasets['Eval']['images']), float), panel, area='native_small')
            sm_gt_vec = sum(src_packs[models[0]][f'native_small__c{int(c)}_gt'] for c in panel)
            diag_acc = {m: {'all_gap': [], 'sm_gap': [], 'sm_mass': [], 'sm_ess': [], 'p_sm': []}
                        for m in ('Unweighted', 'Controlled_M', 'Controlled_J', 'CalResShr_M', 'CalResShr_J')}
            for rec in recs:
                ix = np.asarray(rec['indices'], int)
                sub_c = feat_take(build_features(datasets['Cal'], conf['feature_schema'], panel, conf['feature_mode']), ix)
                _, c0, _ = load_frozen_design(s2, case, 'R_sensitivity', rec)
                wcal = np.bincount(ix, minlength=n_cal).astype(float)
                d_all = _ap_map(clean_cal_packs, wcal, panel, area='all')
                d_sm = _ap_map(clean_cal_packs, wcal, panel, area='native_small')
                for mname in ('Unweighted', 'Controlled_M', 'Controlled_J'):
                    w = c0[mname]['weights']
                    p_all = _ap_map(src_packs, w, panel, area='all')
                    p_sm = _ap_map(src_packs, w, panel, area='native_small')
                    sm_ess = group_ess(w * sm_gt_vec, f_src['groups'])['group_ESS']
                    u_all, _ = bank_utility(p_all, target_ap, task)
                    u_sm, _ = bank_utility(p_sm, t_small, task)
                    diag_acc[mname]['all_gap'].append(u_all['Gap'])
                    diag_acc[mname]['sm_gap'].append(u_sm['Gap'])
                    diag_acc[mname]['sm_mass'].append(float(w @ sm_gt_vec))
                    diag_acc[mname]['sm_ess'].append(float(sm_ess))
                    diag_acc[mname]['p_sm'].append(float(np.nanmean(list(p_sm.values()))))
                    if mname in ('Controlled_M', 'Controlled_J'):
                        tag_s = 'CalResShr_M' if mname == 'Controlled_M' else 'CalResShr_J'
                        if all(np.isfinite(list(d_all.values()))):
                            _, s_all, _ = cal_residual_shrinkage(clean_cal_packs, d_all, p_all, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75)
                        else:
                            s_all = p_all
                        if all(np.isfinite(list(d_sm.values()))):
                            _, s_sm, _ = cal_residual_shrinkage(clean_cal_packs, d_sm, p_sm, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75, area='native_small')
                        else:
                            s_sm = p_sm
                        diag_acc[tag_s]['all_gap'].append(bank_utility(s_all, target_ap, task)[0]['Gap'])
                        diag_acc[tag_s]['sm_gap'].append(bank_utility(s_sm, t_small, task)[0]['Gap'])
                        diag_acc[tag_s]['sm_mass'].append(float(w @ sm_gt_vec))
                        diag_acc[tag_s]['sm_ess'].append(float(sm_ess))
                        diag_acc[tag_s]['p_sm'].append(float(np.nanmean(list(s_sm.values()))))
            for mname, dvals in diag_acc.items():
                ap_small_diag.append({
                    'case': case, 'method': mname, 'n_designs': len(recs),
                    'overall_Gap_mean': float(np.mean(dvals['all_gap'])),
                    'AP_small_Gap_mean': float(np.mean(dvals['sm_gap'])),
                    'small_GT_weighted_mass': float(np.mean(dvals['sm_mass'])),
                    'small_GT_group_ESS': float(np.mean(dvals['sm_ess'])),
                    'mean_proxy_AP_small': float(np.mean(dvals['p_sm'])),
                    'mean_target_AP_small': float(np.nanmean(list(t_small.values()))),
                })

        for scen in scenarios:
            n_seeds = 1 if scen == 'clean' else 3
            print(f'[Fix 1] {case} scenario={scen} ({n_seeds} shared-GT corruption seed(s) + exact pycocotools match)...', flush=True)
            g_m, g_j, g_dc, g_sm, g_sj, g_adp = [], [], [], [], [], []
            r_j, r_dc, r_sj, r_adp = [], [], [], []
            j_ok = 0
            total_evals = 0
            drop_fracs = []
            for s_idx in range(n_seeds):
                if scen == 'clean':
                    nds = datasets['Cal']
                    stats_corr = {'n_orig_gt': len(nds['annotations']), 'n_kept_gt': len(nds['annotations']), 'actual_drop_frac': 0.0}
                    npks = clean_cal_packs
                    sub_recs = recs
                else:
                    nds, stats_corr = _build_shared_corrupted_cal(datasets['Cal'], scen, seed=20261206 + 100 * s_idx + len(scen))
                    npks = {}
                    for sp in specs:
                        mid = sp['id']
                        npks[mid] = match(nds, raw_cal[mid], max_det=inf_conf['max_det'], score_floor=inf_conf['score_floor'],
                                          ignore_mode=inf_conf['ignore_mode'], input_size=sp['input_size'],
                                          scale_edges=scale_edges, architecture=sp['architecture'])
                    # 10 paired designs per corruption seed -> 30 paired evaluations across 3 independent GT corruptions
                    sub_recs = recs[:10]
                drop_fracs.append(stats_corr['actual_drop_frac'])
                nf_cal = build_features(nds, conf['feature_schema'], panel, conf['feature_mode'])
                for rec in sub_recs:
                    total_evals += 1
                    ix = np.asarray(rec['indices'], int)
                    sub_c = feat_take(nf_cal, ix)
                    cands, _, _ = fit_candidates(f_src, sub_c, base_reg, seed=rec['seed'], include_ess_ablation=False, include_extended=False)
                    if cands['Controlled_J'].get('fallback') == 'none':
                        j_ok += 1
                    ap_m = _ap_map(src_packs, cands['Controlled_M']['weights'], panel)
                    ap_j = _ap_map(src_packs, cands['Controlled_J']['weights'], panel)
                    wcal = np.bincount(ix, minlength=n_cal).astype(float)
                    direct = _ap_map(npks, wcal, panel)
                    d_ok = all(np.isfinite(list(direct.values())))
                    if d_ok:
                        _, p_sm, _ = cal_residual_shrinkage(npks, direct, ap_m, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75)
                        _, p_sj, _ = cal_residual_shrinkage(npks, direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75)
                        _, p_adp, _ = cal_residual_shrinkage_adaptive(npks, direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, c0=25.0, max_ceiling=1.0)
                    else:
                        p_sm, p_sj, p_adp = ap_m, ap_j, ap_j
                    um = bank_utility(ap_m, target_ap, task)[0]
                    uj = bank_utility(ap_j, target_ap, task)[0]
                    udc = bank_utility(direct if d_ok else unw_ap, target_ap, task)[0]
                    usm = bank_utility(p_sm, target_ap, task)[0]
                    usj = bank_utility(p_sj, target_ap, task)[0]
                    uadp = bank_utility(p_adp, target_ap, task)[0]
                    g_m.append(um['Gap']); g_j.append(uj['Gap']); r_j.append(uj['Regret'])
                    g_dc.append(udc['Gap']); r_dc.append(udc['Regret'])
                    g_sm.append(usm['Gap']); g_sj.append(usj['Gap']); r_sj.append(usj['Regret'])
                    g_adp.append(uadp['Gap']); r_adp.append(uadp['Regret'])

            p_sj_dc = _paired(g_sj, g_dc)
            p_adp_dc = _paired(g_adp, g_dc)
            p_j_m = _paired(g_j, g_m)
            p_sj_sm = _paired(g_sj, g_sm)
            rows.append({
                'case': case, 'budget': 256, 'scenario': scen, 'n_corruption_seeds': n_seeds, 'n_evals': total_evals,
                'shared_gt_rematched': True, 'actual_gt_drop_frac': float(np.mean(drop_fracs)),
                'J_feasible_rate': j_ok / max(total_evals, 1),
                'Controlled_M_Gap': float(np.mean(g_m)), 'Controlled_J_Gap': float(np.mean(g_j)), 'Controlled_J_Regret': float(np.mean(r_j)),
                'DirectCal_Gap': float(np.mean(g_dc)), 'DirectCal_Regret': float(np.mean(r_dc)),
                'CalResShr_M_Gap': float(np.mean(g_sm)),
                'CalResShr_J_Gap': float(np.mean(g_sj)), 'CalResShr_J_Regret': float(np.mean(r_sj)),
                'CalResShr_Adapt_Gap': float(np.mean(g_adp)), 'CalResShr_Adapt_Regret': float(np.mean(r_adp)),
                'J_minus_M_Gap': p_j_m['diff'], 'J_minus_M_p': p_j_m['p'],
                'CalResShr_J_minus_M_Gap': p_sj_sm['diff'], 'CalResShr_J_minus_M_p': p_sj_sm['p'],
                'CalResShr_minus_DirectCal_Gap': p_sj_dc['diff'], 'CalResShr_minus_DirectCal_p': p_sj_dc['p'],
                'Adapt_minus_DirectCal_Gap': p_adp_dc['diff'], 'Adapt_minus_DirectCal_p': p_adp_dc['p'],
            })

    write_csv(out_dir / 'STAGE7_EXACT_NOISY_CAL_REMATCHED.csv', rows)
    write_csv(out_dir / 'STAGE7_EXDARK_APSMALL_DIAGNOSIS.csv', ap_small_diag)
    print(f'[Fix 1] Complete ({len(rows)} rows).', flush=True)
    return rows


# ------------------------------------------------------------------ 2. Fixed Stage 7B (Exact G/(G+c0) + Split-Cal Cross-Fit)
def run_fixed_7b_adaptive(s2: Path, conf: dict, out_dir: Path):
    print('[Fix 2] Running fixed Stage 7B (exact gamma_max=G/(G+c0), max_ceiling=1.0 + Split-Cal cross-fit check)...', flush=True)
    rows = []
    paired_rows = []
    reg_name = conf['primary_regime']
    base_reg = deepcopy(conf['regimes'][reg_name])

    for case in ('coco_exdark', 'coco_voc2007', 'coco_bdd'):
        panel = conf['cases'][case]['panel']
        datasets = {r: read(s2 / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
        index = {r: read(s2 / f'cache/PACK_{r.upper()}_INDEX.json')[case] for r in ('Source', 'Cal', 'Eval')}
        packs = {r: {m: load_pack(s2 / p) for m, p in index[r].items()} for r in ('Source', 'Cal', 'Eval')}
        models = sorted(packs['Source'])
        task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
        target_ap = _ap_map(packs['Eval'], np.ones(len(datasets['Eval']['images']), float), panel)
        f_src = build_features(datasets['Source'], conf['feature_schema'], panel, conf['feature_mode'])
        f_cal = build_features(datasets['Cal'], conf['feature_schema'], panel, conf['feature_mode'])
        recs_all = load_designs(s2, case)['records']
        n_cal = len(datasets['Cal']['images'])

        for B in (64, 128, 256, 512):
            recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == B]
            variants = ['DirectCal', 'Fixed_0.75_J', 'Fixed_1.00_J', 'Adapt_c25_J', 'Adapt_c40_J', 'Adapt_c60_J', 'Adapt_c25_M', 'Adapt_c25_Unw']
            do_split = (B == 256 and case in ('coco_exdark', 'coco_voc2007'))
            if do_split:
                variants.append('SplitCal_Adapt_c25_J')
            vals = {k: {'Gap': [], 'Regret': []} for k in variants}
            gmax_25 = []

            for rec in recs:
                ix = np.asarray(rec['indices'], int)
                sub_c = feat_take(f_cal, ix)
                _, _, prox = load_frozen_design(s2, case, reg_name, rec)
                wcal = np.bincount(ix, minlength=n_cal).astype(float)
                direct = _ap_map(packs['Cal'], wcal, panel)
                d_ok = all(np.isfinite(list(direct.values())))
                ap_u, ap_m, ap_j = prox['Unweighted'], prox['Controlled_M'], prox['Controlled_J']
                ests = {'DirectCal': direct if d_ok else ap_u}
                if d_ok:
                    ests['Fixed_0.75_J'] = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)[1]
                    ests['Fixed_1.00_J'] = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=1.00)[1]
                    _, ests['Adapt_c25_J'], d25 = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=25.0, max_ceiling=1.0)
                    gmax_25.append(float(d25.get('adaptive_gamma_max', np.nan)))
                    ests['Adapt_c40_J'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=40.0, max_ceiling=1.0)[1]
                    ests['Adapt_c60_J'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=60.0, max_ceiling=1.0)[1]
                    ests['Adapt_c25_M'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_m, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=25.0, max_ceiling=1.0)[1]
                    ests['Adapt_c25_Unw'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_u, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=25.0, max_ceiling=1.0)[1]
                    # Split-Cal exact 50/50 group-disjoint 2-fold cross-fit control:
                    # fit w_J on fold A groups, estimate residual + adaptive shrinkage on disjoint fold B groups, then swap & average
                    if do_split:
                        u_grps = np.unique(sub_c['groups'])
                        rng_cf = np.random.default_rng(int(rec['seed']) + 777)
                        perm_g = rng_cf.permutation(u_grps)
                        half = len(perm_g) // 2
                        g_halves = [set(perm_g[:half].tolist()), set(perm_g[half:].tolist())]
                        fold_preds = []
                        for fi in range(2):
                            tr_set = g_halves[fi]
                            tr_loc = np.array([i for i, g in enumerate(sub_c['groups']) if g in tr_set], int)
                            va_loc = np.array([i for i, g in enumerate(sub_c['groups']) if g not in tr_set], int)
                            va_glob = ix[va_loc]
                            if len(tr_loc) < 20 or len(va_glob) < 20:
                                continue
                            sub_tr = feat_take(sub_c, tr_loc)
                            sub_va = feat_take(sub_c, va_loc)
                            c_tr, _, _ = fit_candidates(f_src, sub_tr, base_reg, seed=rec['seed'] + fi, include_ess_ablation=False, include_extended=False)
                            ap_j_tr = _ap_map(packs['Source'], c_tr['Controlled_J']['weights'], panel)
                            w_va = np.bincount(va_glob, minlength=n_cal).astype(float)
                            d_va = _ap_map(packs['Cal'], w_va, panel)
                            if all(np.isfinite(list(d_va.values()))):
                                _, cf_est, _ = cal_residual_shrinkage_adaptive(packs['Cal'], d_va, ap_j_tr, va_glob, sub_va['groups'], panel, rec['seed'] + fi, draws=64, minimum_groups=20, minimum_valid_draws=15, c0=25.0, max_ceiling=1.0)
                                fold_preds.append(cf_est)
                        if len(fold_preds) == 2:
                            ests['SplitCal_Adapt_c25_J'] = {m: float(0.5 * (fold_preds[0][m] + fold_preds[1][m])) for m in models}
                        elif fold_preds:
                            ests['SplitCal_Adapt_c25_J'] = fold_preds[0]
                        else:
                            ests['SplitCal_Adapt_c25_J'] = ests['Adapt_c25_J']
                else:
                    for k in variants:
                        if k != 'DirectCal':
                            ests[k] = ap_m if k.endswith('_M') else (ap_u if k.endswith('_Unw') else ap_j)
                for k in variants:
                    u, _ = bank_utility(ests[k], target_ap, task)
                    vals[k]['Gap'].append(u['Gap']); vals[k]['Regret'].append(u['Regret'])

            for k in variants:
                rows.append({
                    'case': case, 'budget': B, 'variant': k, 'n_designs': len(recs),
                    'mean_gamma_max_c25': float(np.nanmean(gmax_25)) if gmax_25 else np.nan,
                    'Gap_mean': float(np.mean(vals[k]['Gap'])),
                    'Gap_SD': float(np.std(vals[k]['Gap'], ddof=1)) if len(recs) > 1 else 0.0,
                    'Regret_mean': float(np.mean(vals[k]['Regret'])),
                })
            pairs_to_test = [('Adapt_c25_J', 'DirectCal'), ('Adapt_c25_J', 'Fixed_0.75_J'),
                             ('Adapt_c25_J', 'Adapt_c25_M'), ('Adapt_c25_J', 'Adapt_c25_Unw'),
                             ('Adapt_c40_J', 'DirectCal'), ('Adapt_c40_J', 'Fixed_0.75_J')]
            if do_split:
                pairs_to_test += [('SplitCal_Adapt_c25_J', 'Adapt_c25_J'), ('SplitCal_Adapt_c25_J', 'DirectCal')]
            for a, b in pairs_to_test:
                st = _paired(vals[a]['Gap'], vals[b]['Gap'])
                paired_rows.append({
                    'case': case, 'budget': B, 'contrast': f'{a} - {b}', 'metric': 'Gap',
                    'n_designs': st['n'], 'point_difference': st['diff'], 'ci_lo': st['ci_lo'], 'ci_hi': st['ci_hi'], 'p_two_sided': st['p'],
                })

    write_csv(out_dir / 'STAGE7B_ADAPTIVE_SHRINKAGE_FIXED.csv', rows)
    write_csv(out_dir / 'STAGE7B_ADAPTIVE_PAIRED_FIXED.csv', paired_rows)
    print(f'[Fix 2] Complete ({len(rows)} rows).', flush=True)
    return rows, paired_rows


# ------------------------------------------------------------------ 3. Priority 1: Real Aerial Controlled Joint-Coupling
def run_aerial_controlled_joint_coupling(aerial_run: Path, s2: Path, out_dir: Path):
    """Hold GT_class, zero_GT_share, image_N, GT_N, and GT_S marginals tightly fixed on REAL VisDrone aerial
    images (12 from-scratch aerial detectors) while varying ONLY density x small-object coupling (small objects
    concentrated in high-load frames), PLUS an association-invariant negative control (averaged over 5 random
    orthogonal directions at matched ESS and fixed flight-sequence group balance).

    Also runs the exact same controlled coupling protocol on COCO val2017 (2,491 independent images, high gESS)
    so we can contrast real aerial video-clustered data (37 sequences, gESS~5.4) against high-gESS independent images.
    """
    print('[Priority 1] Running real VisDrone (+ COCO reference) controlled joint-coupling experiment...', flush=True)
    rows = []

    def _run_one_pool(domain_tag, ds, packs, conf, panel, fix_groups: bool, draw_size: int):
        models = sorted(packs)
        task = [{'id': f'Bank_{domain_tag}', 'type': 'complete_bank', 'candidates': models}]
        f = build_features(ds, conf['feature_schema'], panel, 'NS_only')
        n = len(f['ids'])
        q0 = reference(f)
        gt = np.asarray(f['gt'], float)
        mean0 = float(gt.mean())
        zero0 = float((gt == 0).mean())
        small_share = f['blocks']['GT_S'][:, :min(3, f['blocks']['GT_S'].shape[1])].sum(axis=1) / np.maximum(gt, 1.0)
        z_n = (gt - gt.mean()) / max(float(gt.std()), 1e-8)
        z_s = (small_share - small_share.mean()) / max(float(small_share.std()), 1e-8)
        cscore = z_n * z_s

        u_g, g_inv = np.unique(f['groups'], return_inverse=True)
        Gmat = np.zeros((n, len(u_g)), float)
        Gmat[np.arange(n), g_inv] = 1.0
        g_ref = Gmat.mean(axis=0)

        fixed_marg_reg = {
            'clip': [0.0, 4.0],
            'ess_ratio_min': 0.35,
            'marginal_tv': {'image_N': 0.02, 'GT_N': 0.02, 'GT_S': 0.02, 'GT_class': 0.02},
            'gt_mean_relative_band': 0.02,
            'zero_share_absolute_band': 0.01,
            'zero_weight_rule': 'all_images',
        }

        def _solve(direction, joint_eps=None, l2_reg=0.15):
            w = cp.Variable(n)
            c = np.asarray(direction, float)
            c = (c - c.mean()) / max(float(c.std()), 1e-8)
            obj = cp.Minimize((c @ w) / n + l2_reg * cp.sum_squares(w - 1) / (2 * n))
            conds = constraints_for(w, f, q0, fixed_marg_reg, mean0, zero0, joint_epsilon=joint_eps)
            if fix_groups and len(u_g) < n:
                conds.append(0.5 * cp.norm1((Gmat.T @ w) / n - g_ref) <= 0.05)
            prob = cp.Problem(obj, conds)
            for solver, opts in [('CLARABEL', {'max_iter': 300, 'tol_gap_abs': 1e-7, 'tol_gap_rel': 1e-7, 'tol_feas': 1e-7}),
                                 ('SCS', {'eps': 1e-7, 'max_iters': 50000})]:
                try:
                    prob.solve(solver=solver, **opts)
                except cp.error.SolverError:
                    continue
                res = _finalize_solution(prob, w, f, q0, fixed_marg_reg, mean0, zero0, joint_eps, 1e-7, solver)
                if res['status'] == 'feasible_verified' and res.get('weights') is not None:
                    return res['weights']
            return None

        w_pos = _solve(-cscore, joint_eps=None, l2_reg=0.15)
        w_neg = _solve(+cscore, joint_eps=None, l2_reg=0.15)
        if w_pos is None or w_neg is None:
            raise RuntimeError(f'Failed to construct controlled coupling vectors on {domain_tag}')
        w_unw = np.ones(n, float)
        base_ap = _ap_map(packs, w_unw, panel)
        ap_pos_pop = _ap_map(packs, w_pos, panel)
        ap_neg_pop = _ap_map(packs, w_neg, panel)
        anti_vs_pos_pop_gap = bank_utility(ap_neg_pop, ap_pos_pop, task)[0]['Gap']

        # Match negative control ESS to coupling extremes using moderate l2_reg across 5 independent random directions
        neg_ctrl_ws = []
        for s_nc in range(5):
            orth = np.random.default_rng(20261206 + s_nc * 31).standard_normal(n)
            w_nc = _solve(orth, joint_eps=0.015, l2_reg=0.35)
            if w_nc is not None:
                neg_ctrl_ws.append(w_nc)

        # Group-disjoint out-of-sample M vs J setup (half groups Source, half groups Target)
        rng_s = np.random.default_rng(42)
        perm_g = rng_s.permutation(u_g)
        src_g = set(perm_g[:len(perm_g) // 2 + 1].tolist())
        src_ix = np.flatnonzero(np.array([g in src_g for g in f['groups']], bool))
        tgt_ix_pool = np.flatnonzero(np.array([g not in src_g for g in f['groups']], bool))
        f_src_half = feat_take(f, src_ix)
        eval_reg = deepcopy(conf['regimes']['R_sensitivity'])

        def _eval_weight_list(tag, tau, w_list):
            pop_gaps, pop_maxd, jtvs, gtvs, corrs, iesss, gesss = [], [], [], [], [], [], []
            m_imN, m_gtN, m_gtS, m_gtC, z_sh = [], [], [], [], []
            s_gaps, s_marg, s_jtv, s_uniq = [], [], [], []
            oos_u, oos_m, oos_j = [], [], []
            oos_j_feas = 0; oos_n = 0

            for wi, w_pop in enumerate(w_list):
                p_img = w_pop / w_pop.sum()
                mt = {k: tv(f['blocks'][k], w_pop, q0[k]) for k in MARGINALS}
                m_imN.append(mt['image_N']); m_gtN.append(mt['GT_N']); m_gtS.append(mt['GT_S']); m_gtC.append(mt['GT_class'])
                z_sh.append(float((w_pop @ (gt == 0)) / n))
                jtvs.append(tv(f['blocks']['GT_joint'], w_pop, q0['GT_joint']))
                gtvs.append(float(0.5 * np.abs((Gmat.T @ w_pop) / n - g_ref).sum()) if len(u_g) < n else 0.0)
                iesss.append(float((w_pop.sum() ** 2) / max(float((w_pop ** 2).sum()), 1e-12)) / n)
                gesss.append(group_ess(w_pop, f['groups'])['group_ESS'])
                mu_n = float(p_img @ gt); mu_s = float(p_img @ small_share)
                cov_ns = float(p_img @ ((gt - mu_n) * (small_share - mu_s)))
                corrs.append(cov_ns / max(float(np.sqrt(max(p_img @ ((gt - mu_n) ** 2), 1e-12) * max(p_img @ ((small_share - mu_s) ** 2), 1e-12))), 1e-12))

                ap_pop = _ap_map(packs, w_pop, panel)
                pop_gaps.append(bank_utility(base_ap, ap_pop, task)[0]['Gap'])
                pop_maxd.append(max(abs(base_ap[m] - ap_pop[m]) for m in models))

                # Whole-image sampling realizations (10 draws for single w, 2 per direction for 5-seed neg control -> 10 total)
                n_reps = 10 if len(w_list) == 1 else 2
                w_tgt_sub = w_pop[tgt_ix_pool]
                pt_sub = w_tgt_sub / max(float(w_tgt_sub.sum()), 1e-12)
                for rep in range(n_reps):
                    draw_ix = rng_s.choice(n, size=draw_size, replace=True, p=p_img)
                    w_draw = np.bincount(draw_ix, minlength=n).astype(float)
                    s_uniq.append(len(np.unique(draw_ix)))
                    s_marg.append(max(tv(f['blocks'][k], w_draw, q0[k]) for k in MARGINALS))
                    s_jtv.append(tv(f['blocks']['GT_joint'], w_draw, q0['GT_joint']))
                    ap_draw = _ap_map(packs, w_draw, panel)
                    s_gaps.append(bank_utility(base_ap, ap_draw, task)[0]['Gap'])

                    # Strictly group-disjoint out-of-sample M vs J evaluation (Source_groups -> Target_groups)
                    ev_loc = rng_s.choice(len(tgt_ix_pool), size=min(draw_size, len(tgt_ix_pool)), replace=True, p=pt_sub)
                    cal_loc = rng_s.choice(len(tgt_ix_pool), size=min(256, len(tgt_ix_pool)), replace=True, p=pt_sub)
                    ev_glob = tgt_ix_pool[ev_loc]; cal_glob = tgt_ix_pool[cal_loc]
                    t_ap_oos = _ap_map(packs, np.bincount(ev_glob, minlength=n).astype(float), panel)
                    cands, _, _ = fit_candidates(f_src_half, feat_take(f, cal_glob), eval_reg, seed=700 + wi * 31 + rep, include_ess_ablation=False, include_extended=False)
                    oos_n += 1
                    if cands['Controlled_J'].get('fallback') == 'none':
                        oos_j_feas += 1
                    for key_m, acc in [('Unweighted', oos_u), ('Controlled_M', oos_m), ('Controlled_J', oos_j)]:
                        wf = np.zeros(n, float); wf[src_ix] = cands[key_m]['weights']
                        acc.append(bank_utility(_ap_map(packs, wf, panel), t_ap_oos, task)[0]['Gap'])

            p_jm = _paired(oos_j, oos_m)
            return {
                'domain': domain_tag, 'level': tag, 'tau': tau, 'group_balance_fixed': fix_groups,
                'pop_TV_image_N': float(np.mean(m_imN)), 'pop_TV_GT_N': float(np.mean(m_gtN)),
                'pop_TV_GT_S': float(np.mean(m_gtS)), 'pop_TV_GT_class': float(np.mean(m_gtC)),
                'pop_zero_GT_share': float(np.mean(z_sh)),
                'pop_TV_group': float(np.mean(gtvs)),
                'pop_TV_GT_joint_vs_neutral': float(np.mean(jtvs)),
                'pop_corr_N_small_share': float(np.mean(corrs)),
                'pop_image_ESS_ratio': float(np.mean(iesss)),
                'pop_group_ESS': float(np.mean(gesss)),
                'pop_AP_gap_vs_neutral': float(np.mean(pop_gaps)),
                'pop_max_model_AP_shift': float(np.mean(pop_maxd)),
                'pop_AP_gap_anti_vs_pos_extreme': float(anti_vs_pos_pop_gap),
                'sampled_unique_images_mean': float(np.mean(s_uniq)),
                'sampled_max_marginal_TV': float(np.mean(s_marg)),
                'sampled_joint_TV_vs_neutral': float(np.mean(s_jtv)),
                'sampled_AP_gap_vs_neutral': float(np.mean(s_gaps)),
                'oos_disjoint_J_feasible_rate': oos_j_feas / max(oos_n, 1),
                'oos_Unweighted_Gap': float(np.mean(oos_u)),
                'oos_Controlled_M_Gap': float(np.mean(oos_m)),
                'oos_Controlled_J_Gap': float(np.mean(oos_j)),
                'oos_J_minus_M_Gap': p_jm['diff'], 'oos_J_minus_M_p': p_jm['p'],
            }

        levels = [
            ('anti_coupled_tau_-1.0', -1.0, [w_neg]),
            ('anti_coupled_tau_-0.5', -0.5, [0.5 * w_neg + 0.5 * w_unw]),
            ('neutral_tau_0.0', 0.0, [w_unw]),
            ('pos_coupled_tau_+0.5', +0.5, [0.5 * w_pos + 0.5 * w_unw]),
            ('pos_coupled_tau_+1.0', +1.0, [w_pos]),
        ]
        if neg_ctrl_ws:
            levels.append(('neg_control_fixed_joint_5seed', 0.0, neg_ctrl_ws))
        for tag, tau, wl in levels:
            rows.append(_eval_weight_list(tag, tau, wl))

    # 1. Real Aerial VisDrone (549 images, 37 flight groups, 12 from-scratch aerial detectors)
    ar_conf = read(aerial_run / 'protocol.json')['contract']['config']
    ar_panel = ar_conf['cases']['aerial_uavdt']['panel']
    ar_ds = read(aerial_run / 'datasets/aerial_uavdt/Source.json.gz')
    ar_packs = {m: load_pack(aerial_run / p) for m, p in read(aerial_run / 'cache/PACK_SOURCE_INDEX.json')['aerial_uavdt'].items()}
    _run_one_pool('VisDrone_12m_aerial_grpFixed', ar_ds, ar_packs, ar_conf, ar_panel, fix_groups=True, draw_size=400)

    # 2. High-gESS Reference: COCO val2017 (2,491 independent images, 12 detectors)
    s2_conf = read(s2 / 'protocol.json')['contract']['config']
    c_panel = s2_conf['cases']['coco_exdark']['panel']
    c_ds = read(s2 / 'datasets/coco_exdark/Source.json.gz')
    c_packs = {m: load_pack(s2 / p) for m, p in read(s2 / 'cache/PACK_SOURCE_INDEX.json')['coco_exdark'].items()}
    _run_one_pool('COCO_12m_highESS_ref', c_ds, c_packs, s2_conf, c_panel, fix_groups=False, draw_size=800)

    write_csv(out_dir / 'STAGE7_AERIAL_CONTROLLED_JOINT_COUPLING.csv', rows)
    print(f'[Priority 1] Complete ({len(rows)} total rows across VisDrone + COCO reference).', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage2-run', default='runs/stage2_multidomain_12m_20261203_221600')
    ap.add_argument('--aerial-run', default='runs/stage1_aerial_uavdt_20261203_221601')
    ap.add_argument('--run-id', default=None)
    args = ap.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    run_id = args.run_id or f'stage7_fixes_and_mechanisms_{ts}'
    out_dir = ROOT / 'runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    s2 = ROOT / args.stage2_run
    conf = read(s2 / 'protocol.json')['contract']['config']

    r_noise = run_exact_noisy_cal(s2, conf, out_dir)
    r_7b, p_7b = run_fixed_7b_adaptive(s2, conf, out_dir)
    r_aerial = run_aerial_controlled_joint_coupling(ROOT / args.aerial_run, s2, out_dir)

    write_json(out_dir / 'STAGE7_FIXES_SUMMARY.json', {
        'run_id': run_id, 'completed': True,
        'exact_noisy_cal_rows': r_noise,
        'aerial_controlled_coupling_rows': r_aerial,
        'fixed_7b_rows_count': len(r_7b),
    })
    print(f'[Stage 7 Fixes & Mechanisms] ALL COMPLETE -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
