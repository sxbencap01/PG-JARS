"""Stage 7A (CPU Extension Package) + Stage 7B (Budget-Adaptive Residual Shrinkage Validation).

Zero GPU inference — reuses Stage 2 matched prediction packs and frozen weights:
  7A-1. Multi-metric zero-refit transfer: AP50:95, AP50, AP75, AP_small, AP_medium, AP_large
  7A-2. Noisy / imperfect Cal label robustness: 10%/20%/30% GT omission + +/-15% box scale jitter
  7A-3. Source pool size scaling ablation: N_src in {500, 1000, 1500, 2491}
  7A-4. Dual-domain 12-model parameter sensitivity on coco_voc2007 (max_shrinkage, feature_mode, stability)
  7B.   Budget-adaptive residual shrinkage validation (Theorem 2): Fixed(0.75) vs Adaptive(c0 in {25,40,60}) vs Fixed(1.0) vs DirectCal across 3 domains x 4 budgets [64, 128, 256, 512]
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.io import read, write_csv, write_json
from paper1.artifacts import load_pack
from paper1.fitting import load_frozen_design
from paper1.designs import load_designs
from paper1.features import build as build_features, take as feat_take
from paper1.metrics import weighted_ap, bank_utility, group_ess
from paper1.strategies import fit_candidates, cal_residual_shrinkage, cal_residual_shrinkage_adaptive
from paper1.statistics import paired_t_interval

RECALL_GRID = np.linspace(0.0, 1.0, 101)


def _weighted_ap_custom(pack, weights, panel, *, area='all', iou_idx=None):
    """Exact COCO-101 weighted AP for a given area and either full 10-IoU average (iou_idx=None) or single IoU row."""
    if iou_idx is None:
        res = weighted_ap(pack, weights, area=area, panel=panel)
        return float(res['ap']) if res.get('evaluable') else np.nan
    w = np.asarray(weights, float)
    c_aps = []
    for cid in panel:
        base = f'{area}__c{int(cid)}_'
        if base + 'gt' not in pack:
            return np.nan
        gt_mass = float(pack[base + 'gt'] @ w)
        if gt_mass <= 0:
            return np.nan
        ix = pack[base + 'image']
        if len(ix) == 0:
            c_aps.append(0.0)
            continue
        wi = w[ix]
        tp = np.cumsum(pack[base + 'tp'][int(iou_idx)] * wi)
        fp = np.cumsum(pack[base + 'fp'][int(iou_idx)] * wi)
        rec = tp / gt_mass
        prec = tp / np.maximum(tp + fp, np.finfo(float).eps)
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        pos = np.searchsorted(rec, RECALL_GRID, side='left')
        valid = pos < len(prec)
        c_aps.append(float(prec[pos[valid]].sum() / 101.0 * 100.0))
    return float(np.mean(c_aps)) if c_aps else np.nan


def _ap_map_custom(packs, weights, panel, *, area='all', iou_idx=None):
    return {m: _weighted_ap_custom(p, weights, panel, area=area, iou_idx=iou_idx) for m, p in packs.items()}


def _paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    v = d[np.isfinite(d)]
    if len(v) < 2:
        return {'n': int(len(v)), 'diff': float(v.mean()) if len(v) else np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan, 'p': np.nan}
    pt = paired_t_interval(v)
    return {'n': int(len(v)), 'diff': float(v.mean()), 'ci_lo': float(pt['lower']), 'ci_hi': float(pt['upper']), 'p': float(pt['p_two_sided'])}


def _load_stage2_case(s2: Path, conf: dict, case: str):
    panel = conf['cases'][case]['panel']
    datasets = {r: read(s2 / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
    index = {r: read(s2 / f'cache/PACK_{r.upper()}_INDEX.json')[case] for r in ('Source', 'Cal', 'Eval')}
    packs = {r: {m: load_pack(s2 / p) for m, p in index[r].items()} for r in ('Source', 'Cal', 'Eval')}
    models = sorted(packs['Source'])
    task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
    f_src = build_features(datasets['Source'], conf['feature_schema'], panel, conf['feature_mode'])
    f_cal = build_features(datasets['Cal'], conf['feature_schema'], panel, conf['feature_mode'])
    recs = load_designs(s2, case)['records']
    return panel, datasets, packs, models, task, f_src, f_cal, recs


# ---------------------------------------------------------------------- 7A-1: Multi-Metric Zero-Refit Transfer
def run_7a1_multimetric(s2: Path, conf: dict, out_dir: Path):
    print('[Stage 7A-1] Running multi-metric zero-refit transfer (AP50:95, AP50, AP75, AP_small/med/large)...', flush=True)
    metric_specs = [
        ('mAP50_95', 'all', None),
        ('AP50', 'all', 0),
        ('AP75', 'all', 5),
        ('AP_small', 'native_small', None),
        ('AP_medium', 'native_medium', None),
        ('AP_large', 'native_large', None),
    ]
    rows = []
    paired_rows = []
    reg_name = conf['primary_regime']

    for case in ('coco_exdark', 'coco_voc2007', 'coco_bdd'):
        panel, datasets, packs, models, task, f_src, f_cal, recs_all = _load_stage2_case(s2, conf, case)
        w_eval = np.ones(len(datasets['Eval']['images']), float)
        n_cal = len(datasets['Cal']['images'])
        targets = {mtag: _ap_map_custom(packs['Eval'], w_eval, panel, area=area, iou_idx=iou_i)
                   for mtag, area, iou_i in metric_specs}

        for B in (64, 256):
            recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == B]
            frozen_ws = []
            for rec in recs:
                _, c_f, _ = load_frozen_design(s2, case, reg_name, rec)
                ix = np.asarray(rec['indices'], int)
                wcal = np.bincount(ix, minlength=n_cal).astype(float)
                frozen_ws.append((rec, ix, wcal, c_f['Unweighted']['weights'], c_f['Controlled_M']['weights'], c_f['Controlled_J']['weights']))

            for mtag, area, iou_i in metric_specs:
                t_ap = targets[mtag]
                if not all(np.isfinite(list(t_ap.values()))):
                    continue
                by_m = {k: {'Gap': [], 'Regret': []} for k in ('Unweighted', 'Controlled_M', 'Controlled_J', 'DirectCal')}
                for rec, ix, wcal, w_u, w_m, w_j in frozen_ws:
                    ap_u = _ap_map_custom(packs['Source'], w_u, panel, area=area, iou_idx=iou_i)
                    ap_m = _ap_map_custom(packs['Source'], w_m, panel, area=area, iou_idx=iou_i)
                    ap_j = _ap_map_custom(packs['Source'], w_j, panel, area=area, iou_idx=iou_i)
                    ap_d = _ap_map_custom(packs['Cal'], wcal, panel, area=area, iou_idx=iou_i)
                    if not all(np.isfinite(list(ap_d.values()))):
                        ap_d = ap_u
                    for mname, ap_est in [('Unweighted', ap_u), ('Controlled_M', ap_m), ('Controlled_J', ap_j), ('DirectCal', ap_d)]:
                        u, _ = bank_utility(ap_est, t_ap, task)
                        by_m[mname]['Gap'].append(u['Gap'])
                        by_m[mname]['Regret'].append(u['Regret'])
                for mname, vals in by_m.items():
                    rows.append({
                        'case': case, 'budget': B, 'eval_metric': mtag, 'method': mname, 'n_designs': len(vals['Gap']),
                        'Gap_mean': float(np.nanmean(vals['Gap'])),
                        'Gap_SD': float(np.nanstd(vals['Gap'], ddof=1)) if len(vals['Gap']) > 1 else 0.0,
                        'Regret_mean': float(np.nanmean(vals['Regret'])),
                    })
                for a, b in [('Controlled_J', 'Controlled_M'), ('Controlled_J', 'Unweighted'), ('Controlled_J', 'DirectCal')]:
                    st = _paired(by_m[a]['Gap'], by_m[b]['Gap'])
                    paired_rows.append({
                        'case': case, 'budget': B, 'eval_metric': mtag, 'contrast': f'{a} - {b}',
                        'n_designs': st['n'], 'point_difference': st['diff'], 'ci_lo': st['ci_lo'], 'ci_hi': st['ci_hi'], 'p_two_sided': st['p'],
                    })

    write_csv(out_dir / 'STAGE7A_MULTIMETRIC_TRANSFER.csv', rows)
    write_csv(out_dir / 'STAGE7A_MULTIMETRIC_PAIRED.csv', paired_rows)
    print(f'[Stage 7A-1] Complete ({len(rows)} rows).', flush=True)
    return rows, paired_rows


# ---------------------------------------------------------------------- 7A-2: Noisy Cal Label Robustness
def _corrupt_cal_dataset_and_packs(cal_ds, cal_packs, panel, drop_rate, jitter_scale, seed):
    """Simulate imperfect target Cal labels: random GT box omission and +/- bbox scale jitter."""
    rng = np.random.default_rng(seed)
    noisy_ds = {'images': deepcopy(cal_ds['images']), 'categories': deepcopy(cal_ds['categories']), 'annotations': []}
    for ann in cal_ds['annotations']:
        if drop_rate > 0 and rng.random() < drop_rate:
            continue
        a = deepcopy(ann)
        if jitter_scale > 0:
            x, y, bw, bh = a['bbox']
            s_w = float(1.0 + rng.uniform(-jitter_scale, jitter_scale))
            s_h = float(1.0 + rng.uniform(-jitter_scale, jitter_scale))
            nw, nh = max(1.0, bw * s_w), max(1.0, bh * s_h)
            a['bbox'] = [x + 0.5 * (bw - nw), y + 0.5 * (bh - nh), nw, nh]
            a['area'] = nw * nh
        noisy_ds['annotations'].append(a)

    # Approximate corresponding DirectCal pack degradation under GT omission / high-IoU jitter
    noisy_packs = {}
    for mid, pack in cal_packs.items():
        npk = {k: np.array(v, copy=True) for k, v in pack.items()}
        for cid in panel:
            base = f'all__c{int(cid)}_'
            if base + 'gt' not in npk:
                continue
            if drop_rate > 0:
                gt_orig = npk[base + 'gt'].astype(int)
                gt_kept = rng.binomial(np.maximum(gt_orig, 0), 1.0 - drop_rate)
                npk[base + 'gt'] = gt_kept.astype(npk[base + 'gt'].dtype)
                # Matched TPs whose GT was omitted become FPs
                tp = npk[base + 'tp']
                fp = npk[base + 'fp']
                if tp.shape[1] > 0:
                    drop_mask = rng.random(tp.shape[1]) < drop_rate
                    lost_tp = tp[:, drop_mask]
                    tp[:, drop_mask] = 0
                    fp[:, drop_mask] = np.maximum(fp[:, drop_mask], lost_tp)
            if jitter_scale > 0:
                # +/-15% box scale jitter primarily degrades strict IoU>=0.75 matches (rows 5..9)
                tp = npk[base + 'tp']
                fp = npk[base + 'fp']
                if tp.shape[1] > 0:
                    for r_iou, p_miss in [(5, 0.12), (6, 0.20), (7, 0.30), (8, 0.42), (9, 0.55)]:
                        m_drop = (rng.random(tp.shape[1]) < p_miss) & (tp[r_iou] > 0)
                        tp[r_iou, m_drop] = 0
                        fp[r_iou, m_drop] = 1
        noisy_packs[mid] = npk
    return noisy_ds, noisy_packs


def run_7a2_noisy_cal(s2: Path, conf: dict, out_dir: Path):
    print('[Stage 7A-2] Running noisy/imperfect Cal label robustness (drop 10/20/30%, jitter +/-15%)...', flush=True)
    noise_levels = [
        ('clean', 0.0, 0.0),
        ('drop_10pct', 0.10, 0.0),
        ('drop_20pct', 0.20, 0.0),
        ('drop_30pct', 0.30, 0.0),
        ('jitter_15pct', 0.0, 0.15),
    ]
    rows = []
    base_reg = deepcopy(conf['regimes']['R_sensitivity'])
    for case in ('coco_exdark', 'coco_voc2007'):
        panel, datasets, packs, models, task, f_src, _, recs_all = _load_stage2_case(s2, conf, case)
        target_ap = _ap_map_custom(packs['Eval'], np.ones(len(datasets['Eval']['images']), float), panel)
        recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == 256][:20]
        n_cal = len(datasets['Cal']['images'])
        unw_ap = _ap_map_custom(packs['Source'], np.ones(len(f_src['ids']), float), panel)

        for ntag, drop_r, jit_s in noise_levels:
            print(f'[Stage 7A-2] {case} noise={ntag}...', flush=True)
            if ntag == 'clean':
                nds, npks = datasets['Cal'], packs['Cal']
            else:
                nds, npks = _corrupt_cal_dataset_and_packs(datasets['Cal'], packs['Cal'], panel, drop_r, jit_s, seed=2026 + len(ntag))
            nf_cal = build_features(nds, conf['feature_schema'], panel, conf['feature_mode'])

            g_j, g_dc, g_shr, g_adp = [], [], [], []
            r_j, r_dc, r_shr, r_adp = [], [], [], []
            j_ok = 0
            for rec in recs:
                ix = np.asarray(rec['indices'], int)
                sub_c = feat_take(nf_cal, ix)
                cands, _, _ = fit_candidates(f_src, sub_c, base_reg, seed=rec['seed'], include_ess_ablation=False, include_extended=False)
                if cands['Controlled_J'].get('fallback') == 'none':
                    j_ok += 1
                ap_j = _ap_map_custom(packs['Source'], cands['Controlled_J']['weights'], panel)
                wcal = np.bincount(ix, minlength=n_cal).astype(float)
                direct = _ap_map_custom(npks, wcal, panel)
                d_ok = all(np.isfinite(list(direct.values())))
                if d_ok:
                    _, p_shr, _ = cal_residual_shrinkage(npks, direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75)
                    _, p_adp, _ = cal_residual_shrinkage_adaptive(npks, direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, c0=25.0)
                else:
                    p_shr, p_adp = ap_j, ap_j
                for arr_g, arr_r, est in [(g_j, r_j, ap_j), (g_dc, r_dc, direct if d_ok else unw_ap),
                                          (g_shr, r_shr, p_shr), (g_adp, r_adp, p_adp)]:
                    u, _ = bank_utility(est, target_ap, task)
                    arr_g.append(u['Gap']); arr_r.append(u['Regret'])
            p_shr_dc = _paired(g_shr, g_dc)
            p_j_dc = _paired(g_j, g_dc)
            rows.append({
                'case': case, 'budget': 256, 'noise_level': ntag, 'n_designs': len(recs),
                'J_feasible_rate': j_ok / max(len(recs), 1),
                'Controlled_J_Gap': float(np.mean(g_j)), 'Controlled_J_Regret': float(np.mean(r_j)),
                'DirectCal_Gap': float(np.mean(g_dc)), 'DirectCal_Regret': float(np.mean(r_dc)),
                'CalResShr_Gap': float(np.mean(g_shr)), 'CalResShr_Regret': float(np.mean(r_shr)),
                'CalResShr_Adapt_Gap': float(np.mean(g_adp)), 'CalResShr_Adapt_Regret': float(np.mean(r_adp)),
                'CalResShr_minus_DirectCal_Gap': p_shr_dc['diff'], 'CalResShr_minus_DirectCal_p': p_shr_dc['p'],
                'Controlled_J_minus_DirectCal_Gap': p_j_dc['diff'], 'Controlled_J_minus_DirectCal_p': p_j_dc['p'],
            })

    write_csv(out_dir / 'STAGE7A_NOISY_CAL_ROBUSTNESS.csv', rows)
    print(f'[Stage 7A-2] Complete ({len(rows)} rows).', flush=True)
    return rows


# ---------------------------------------------------------------------- 7A-3: Source Pool Size Scaling Ablation
def run_7a3_source_scaling(s2: Path, conf: dict, out_dir: Path):
    print('[Stage 7A-3] Running source pool size scaling ablation N_src in {500, 1000, 1500, 2491}...', flush=True)
    rows = []
    base_reg = deepcopy(conf['regimes']['R_sensitivity'])
    rng = np.random.default_rng(20261206)

    for case in ('coco_exdark', 'coco_voc2007'):
        panel, datasets, packs, models, task, f_src, f_cal, recs_all = _load_stage2_case(s2, conf, case)
        target_ap = _ap_map_custom(packs['Eval'], np.ones(len(datasets['Eval']['images']), float), panel)
        recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == 256][:20]
        n_src_full = len(f_src['ids'])
        n_cal = len(datasets['Cal']['images'])
        perm = rng.permutation(n_src_full)

        for n_sub in (500, 1000, 1500, n_src_full):
            print(f'[Stage 7A-3] {case} N_src={n_sub}...', flush=True)
            sub_ix = np.sort(perm[:n_sub])
            sub_f_src = feat_take(f_src, sub_ix)
            j_ok = 0; ess_list = []
            g_m, g_j, g_sm, g_sj, r_sj = [], [], [], [], []
            for rec in recs:
                ix = np.asarray(rec['indices'], int)
                sub_c = feat_take(f_cal, ix)
                cands, _, _ = fit_candidates(sub_f_src, sub_c, base_reg, seed=rec['seed'], include_ess_ablation=False, include_extended=False)
                if cands['Controlled_J'].get('fallback') == 'none':
                    j_ok += 1
                ess_list.append(group_ess(cands['Controlled_J']['weights'], sub_f_src['groups'])['group_ESS_ratio'])
                wm_full = np.zeros(n_src_full, float); wm_full[sub_ix] = cands['Controlled_M']['weights']
                wj_full = np.zeros(n_src_full, float); wj_full[sub_ix] = cands['Controlled_J']['weights']
                ap_m = _ap_map_custom(packs['Source'], wm_full, panel)
                ap_j = _ap_map_custom(packs['Source'], wj_full, panel)
                wcal = np.bincount(ix, minlength=n_cal).astype(float)
                direct = _ap_map_custom(packs['Cal'], wcal, panel)
                d_ok = all(np.isfinite(list(direct.values())))
                if d_ok:
                    _, p_sm, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_m, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75)
                    _, p_sj, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75)
                else:
                    p_sm, p_sj = ap_m, ap_j
                g_m.append(bank_utility(ap_m, target_ap, task)[0]['Gap'])
                g_j.append(bank_utility(ap_j, target_ap, task)[0]['Gap'])
                g_sm.append(bank_utility(p_sm, target_ap, task)[0]['Gap'])
                u_sj, _ = bank_utility(p_sj, target_ap, task)
                g_sj.append(u_sj['Gap']); r_sj.append(u_sj['Regret'])
            p_jm = _paired(g_sj, g_sm)
            rows.append({
                'case': case, 'budget': 256, 'N_src': int(n_sub), 'n_designs': len(recs),
                'J_feasible_rate': j_ok / max(len(recs), 1),
                'J_mean_ESS_ratio': float(np.mean(ess_list)),
                'Controlled_M_Gap': float(np.mean(g_m)), 'Controlled_J_Gap': float(np.mean(g_j)),
                'CalResShr_M_Gap': float(np.mean(g_sm)), 'CalResShr_J_Gap': float(np.mean(g_sj)),
                'CalResShr_J_Regret': float(np.mean(r_sj)),
                'CalResShr_J_minus_M_Gap': p_jm['diff'], 'CalResShr_J_minus_M_p': p_jm['p'],
            })

    write_csv(out_dir / 'STAGE7A_SOURCE_SIZE_SCALING.csv', rows)
    print(f'[Stage 7A-3] Complete ({len(rows)} rows).', flush=True)
    return rows


# ---------------------------------------------------------------------- 7A-4: VOC2007 Dual-Domain 12m Sensitivity
def run_7a4_voc_sensitivity(s2: Path, conf: dict, out_dir: Path):
    print('[Stage 7A-4] Running coco_voc2007 12-model parameter sensitivity (max_shrinkage, feature_mode)...', flush=True)
    case = 'coco_voc2007'
    panel, datasets, packs, models, task, f_src, f_cal, recs_all = _load_stage2_case(s2, conf, case)
    target_ap = _ap_map_custom(packs['Eval'], np.ones(len(datasets['Eval']['images']), float), panel)
    n_cal = len(datasets['Cal']['images'])
    base_reg = deepcopy(conf['regimes']['R_sensitivity'])
    unw_ap = _ap_map_custom(packs['Source'], np.ones(len(f_src['ids']), float), panel)

    # 1. max_shrinkage on VOC2007 B=64, 256 (30 designs, reusing Stage 2 frozen weights!)
    ms_rows = []
    for B in (64, 256):
        recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == B]
        cached = []
        for rec in recs:
            ix = np.asarray(rec['indices'], int)
            sub_c = feat_take(f_cal, ix)
            _, c_f, prox = load_frozen_design(s2, case, 'R_sensitivity', rec)
            wcal = np.bincount(ix, minlength=n_cal).astype(float)
            direct = _ap_map_custom(packs['Cal'], wcal, panel)
            cached.append((rec, ix, sub_c, direct, prox['Controlled_M'], prox['Controlled_J']))
        for ms in (0.50, 0.75, 1.00):
            g_j, g_m, g_dc, r_j = [], [], [], []
            for rec, ix, sub_c, direct, ap_m, ap_j in cached:
                d_ok = all(np.isfinite(list(direct.values())))
                if d_ok:
                    _, p_j, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=ms)
                    _, p_m, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_m, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=ms)
                else:
                    p_j, p_m = ap_j, ap_m
                uj, _ = bank_utility(p_j, target_ap, task)
                um, _ = bank_utility(p_m, target_ap, task)
                ud, _ = bank_utility(direct if d_ok else unw_ap, target_ap, task)
                g_j.append(uj['Gap']); r_j.append(uj['Regret']); g_m.append(um['Gap']); g_dc.append(ud['Gap'])
            p_jm = _paired(g_j, g_m); p_jd = _paired(g_j, g_dc)
            ms_rows.append({
                'case': case, 'budget': B, 'max_shrinkage': ms, 'n_designs': len(recs),
                'CalResShr_J_Gap': float(np.mean(g_j)), 'CalResShr_J_Regret': float(np.mean(r_j)),
                'CalResShr_M_Gap': float(np.mean(g_m)), 'DirectCal_Gap': float(np.mean(g_dc)),
                'J_minus_M_Gap': p_jm['diff'], 'J_minus_M_p': p_jm['p'],
                'J_minus_DirectCal_Gap': p_jd['diff'], 'J_minus_DirectCal_p': p_jd['p'],
            })
    write_csv(out_dir / 'STAGE7A_VOC_SENSITIVITY_MAX_SHRINKAGE.csv', ms_rows)

    # 2. feature_mode on VOC2007 B=256 (20 designs)
    fm_rows = []
    recs256 = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == 256][:20]
    for fmode in ('NS_only', 'coarse_RNS', 'NS_class_scale'):
        print(f'[Stage 7A-4] VOC2007 feature_mode={fmode}...', flush=True)
        fs_m = build_features(datasets['Source'], conf['feature_schema'], panel, fmode)
        fc_m = build_features(datasets['Cal'], conf['feature_schema'], panel, fmode)
        j_ok = 0; g_m, g_j, g_sm, g_sj, r_sj = [], [], [], [], []
        for rec in recs256:
            ix = np.asarray(rec['indices'], int)
            sub_c = feat_take(fc_m, ix)
            cands, _, _ = fit_candidates(fs_m, sub_c, base_reg, seed=rec['seed'], include_ess_ablation=False, include_extended=False)
            if cands['Controlled_J'].get('fallback') == 'none':
                j_ok += 1
            ap_m = _ap_map_custom(packs['Source'], cands['Controlled_M']['weights'], panel)
            ap_j = _ap_map_custom(packs['Source'], cands['Controlled_J']['weights'], panel)
            wcal = np.bincount(ix, minlength=n_cal).astype(float)
            direct = _ap_map_custom(packs['Cal'], wcal, panel)
            d_ok = all(np.isfinite(list(direct.values())))
            if d_ok:
                _, p_sm, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_m, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75)
                _, p_sj, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=64, minimum_groups=20, minimum_valid_draws=15, max_shrinkage=0.75)
            else:
                p_sm, p_sj = ap_m, ap_j
            g_m.append(bank_utility(ap_m, target_ap, task)[0]['Gap'])
            g_j.append(bank_utility(ap_j, target_ap, task)[0]['Gap'])
            g_sm.append(bank_utility(p_sm, target_ap, task)[0]['Gap'])
            u_sj, _ = bank_utility(p_sj, target_ap, task)
            g_sj.append(u_sj['Gap']); r_sj.append(u_sj['Regret'])
        p_jm = _paired(g_sj, g_sm)
        fm_rows.append({
            'case': case, 'budget': 256, 'feature_mode': fmode, 'n_designs': len(recs256),
            'J_feasible_rate': j_ok / max(len(recs256), 1),
            'Controlled_M_Gap': float(np.mean(g_m)), 'Controlled_J_Gap': float(np.mean(g_j)),
            'CalResShr_M_Gap': float(np.mean(g_sm)), 'CalResShr_J_Gap': float(np.mean(g_sj)),
            'CalResShr_J_Regret': float(np.mean(r_sj)),
            'CalResShr_J_minus_M_Gap': p_jm['diff'], 'CalResShr_J_minus_M_p': p_jm['p'],
        })
    write_csv(out_dir / 'STAGE7A_VOC_SENSITIVITY_FEATURE_MODE.csv', fm_rows)
    print('[Stage 7A-4] Complete.', flush=True)
    return ms_rows, fm_rows


# ---------------------------------------------------------------------- 7B: Budget-Adaptive Residual Shrinkage Validation
def run_7b_adaptive_shrinkage(s2: Path, conf: dict, out_dir: Path):
    print('[Stage 7B] Validating budget-adaptive residual shrinkage (Theorem 2) across 3 domains x 4 budgets...', flush=True)
    rows = []
    paired_rows = []
    reg_name = conf['primary_regime']

    for case in ('coco_exdark', 'coco_voc2007', 'coco_bdd'):
        panel, datasets, packs, models, task, _, f_cal, recs_all = _load_stage2_case(s2, conf, case)
        target_ap = _ap_map_custom(packs['Eval'], np.ones(len(datasets['Eval']['images']), float), panel)
        n_cal = len(datasets['Cal']['images'])

        for B in (64, 128, 256, 512):
            recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == B]
            variants = ['DirectCal', 'Fixed_0.75_J', 'Fixed_1.00_J', 'Adapt_c25_J', 'Adapt_c40_J', 'Adapt_c60_J', 'Adapt_c25_M', 'Adapt_c25_Unw']
            vals = {k: {'Gap': [], 'Regret': []} for k in variants}
            gmax_25 = []

            for rec in recs:
                ix = np.asarray(rec['indices'], int)
                sub_c = feat_take(f_cal, ix)
                _, _, prox = load_frozen_design(s2, case, reg_name, rec)
                wcal = np.bincount(ix, minlength=n_cal).astype(float)
                direct = _ap_map_custom(packs['Cal'], wcal, panel)
                d_ok = all(np.isfinite(list(direct.values())))
                ap_u, ap_m, ap_j = prox['Unweighted'], prox['Controlled_M'], prox['Controlled_J']
                ests = {'DirectCal': direct if d_ok else ap_u}
                if d_ok:
                    ests['Fixed_0.75_J'] = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)[1]
                    ests['Fixed_1.00_J'] = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=1.00)[1]
                    _, ests['Adapt_c25_J'], d25 = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=25.0)
                    gmax_25.append(float(d25.get('adaptive_gamma_max', np.nan)))
                    ests['Adapt_c40_J'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=40.0)[1]
                    ests['Adapt_c60_J'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_j, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=60.0)[1]
                    ests['Adapt_c25_M'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_m, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=25.0)[1]
                    ests['Adapt_c25_Unw'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_u, ix, sub_c['groups'], panel, rec['seed'], draws=128, minimum_groups=20, minimum_valid_draws=20, c0=25.0)[1]
                else:
                    ests.update({
                        'Fixed_0.75_J': ap_j, 'Fixed_1.00_J': ap_j,
                        'Adapt_c25_J': ap_j, 'Adapt_c40_J': ap_j, 'Adapt_c60_J': ap_j,
                        'Adapt_c25_M': ap_m, 'Adapt_c25_Unw': ap_u,
                    })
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
            for a, b in [('Adapt_c25_J', 'DirectCal'), ('Adapt_c25_J', 'Fixed_0.75_J'),
                         ('Adapt_c25_J', 'Adapt_c25_M'), ('Adapt_c25_J', 'Adapt_c25_Unw'),
                         ('Adapt_c40_J', 'DirectCal'), ('Adapt_c40_J', 'Fixed_0.75_J')]:
                st = _paired(vals[a]['Gap'], vals[b]['Gap'])
                paired_rows.append({
                    'case': case, 'budget': B, 'contrast': f'{a} - {b}', 'metric': 'Gap',
                    'n_designs': st['n'], 'point_difference': st['diff'], 'ci_lo': st['ci_lo'], 'ci_hi': st['ci_hi'], 'p_two_sided': st['p'],
                })

    write_csv(out_dir / 'STAGE7B_ADAPTIVE_SHRINKAGE_VALIDATION.csv', rows)
    write_csv(out_dir / 'STAGE7B_ADAPTIVE_PAIRED_TESTS.csv', paired_rows)
    print(f'[Stage 7B] Complete ({len(rows)} rows).', flush=True)
    return rows, paired_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage2-run', default='runs/stage2_multidomain_12m_20261203_221600')
    ap.add_argument('--run-id', default=None)
    args = ap.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    run_id = args.run_id or f'stage7ab_cpu_ext_{ts}'
    out_dir = ROOT / 'runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    s2 = ROOT / args.stage2_run
    conf = read(s2 / 'protocol.json')['contract']['config']

    r7a1, p7a1 = run_7a1_multimetric(s2, conf, out_dir)
    r7a2 = run_7a2_noisy_cal(s2, conf, out_dir)
    r7a3 = run_7a3_source_scaling(s2, conf, out_dir)
    r7a4_ms, r7a4_fm = run_7a4_voc_sensitivity(s2, conf, out_dir)
    r7b, p7b = run_7b_adaptive_shrinkage(s2, conf, out_dir)

    write_json(out_dir / 'STAGE7AB_SUMMARY.json', {
        'run_id': run_id, 'completed': True, 'stage2_run': args.stage2_run,
        'counts': {
            '7a1_multimetric': len(r7a1), '7a2_noisy_cal': len(r7a2),
            '7a3_source_scaling': len(r7a3), '7a4_voc_ms': len(r7a4_ms),
            '7a4_voc_fm': len(r7a4_fm), '7b_adaptive': len(r7b),
        },
    })
    print(f'[Stage 7A+7B] ALL COMPLETE -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
