"""Stage 1 CPU Diagnostics, 12-Model Parameter Sensitivity, Joint Bootstrap Ablation, and Aerial Re-Verification.

Zero GPU inference for 1A & 1B (reuses existing 12-model matched packs from runs/fast_6h_verify_b1_20261203_173934).
1C runs the full clean aerial_uavdt protocol on the 12 from-scratch aerial checkpoints (zero retraining).
All outputs are written to fresh timestamped directories under runs/.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import argparse
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.io import read, write_csv, write_json
from paper1.features import build as build_features, take as feat_take
from paper1.designs import load_designs
from paper1.artifacts import load_pack
from paper1.metrics import weighted_ap, bank_utility, group_ess
from paper1.strategies import fit_candidates, cal_residual_shrinkage, cal_residual_shrinkage_joint_boot
from paper1.statistics import paired_t_interval
from paper1.extended_experiments import group_influence_analysis


def _ap_map(packs, weights, panel):
    out = {}
    for mid, pack in packs.items():
        res = weighted_ap(pack, weights, area='all', panel=panel)
        out[mid] = float(res['ap']) if res.get('evaluable') else np.nan
    return out


def _paired_row(diffs):
    arr = np.asarray([d for d in diffs if np.isfinite(d)], float)
    if len(arr) < 2:
        return {'n': int(len(arr)), 'diff_mean': float(arr.mean()) if len(arr) else np.nan,
                'ci_lo': np.nan, 'ci_hi': np.nan, 'p_two_sided': np.nan}
    pt = paired_t_interval(arr)
    return {'n': int(len(arr)), 'diff_mean': float(arr.mean()),
            'ci_lo': float(pt['lower']), 'ci_hi': float(pt['upper']), 'p_two_sided': float(pt['p_two_sided'])}


def _load_case_context(run_dir: Path, conf: dict, case: str):
    panel = conf['cases'][case]['panel']
    datasets = {r: read(run_dir / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
    index = {r: read(run_dir / f'cache/PACK_{r.upper()}_INDEX.json')[case] for r in ('Source', 'Cal', 'Eval')}
    packs = {r: {m: load_pack(run_dir / p) for m, p in index[r].items()} for r in ('Source', 'Cal', 'Eval')}
    models = sorted(packs['Source'])
    task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
    target_ap = _ap_map(packs['Eval'], np.ones(len(datasets['Eval']['images'])), panel)
    f_src = build_features(datasets['Source'], conf['feature_schema'], panel, conf['feature_mode'])
    f_cal = build_features(datasets['Cal'], conf['feature_schema'], panel, conf['feature_mode'])
    recs = load_designs(run_dir, case)['records']
    return panel, datasets, packs, models, task, target_ap, f_src, f_cal, recs


def run_stage1c_aerial(aerial_config: str, aerial_run_id: str, log_stream) -> Path:
    """Run clean aerial_uavdt evaluation with constraint-clean code and minimum_groups=20."""
    stages = ['prepare', 'integrity', 'designs', 'preflight', 'infer-source', 'freeze-tasks',
              'infer-cal', 'fit', 'infer-eval', 'evaluate', 'oracle', 'figures', 'report']
    for st in stages:
        t0 = time.time()
        print(f'[Stage 1C Aerial] starting {st} ...', flush=True)
        rc = subprocess.call(
            [sys.executable, '-u', str(ROOT / 'run_paper1.py'), st,
             '--config', aerial_config, '--run-id', aerial_run_id],
            cwd=ROOT, stdout=log_stream, stderr=subprocess.STDOUT)
        print(f'[Stage 1C Aerial] {st} rc={rc} elapsed={time.time() - t0:.1f}s', flush=True)
        if rc != 0:
            raise RuntimeError(f'Stage 1C aerial_uavdt failed at stage {st} (rc={rc})')
    return ROOT / 'runs' / aerial_run_id


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-exdark-run', default='runs/fast_6h_verify_b1_20261203_173934')
    ap.add_argument('--base-exdark-config', default='configs/paper1_fast_6h_verify.json')
    ap.add_argument('--aerial-config', default='configs/paper1_aerial_fastcheck.json')
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--skip-aerial', action='store_true')
    args = ap.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    run_id = args.run_id or f'stage1_diagnostics_{ts}'
    out_dir = ROOT / 'runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / 'logs_smoke' / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    base_run = ROOT / args.base_exdark_run
    base_conf = read(ROOT / args.base_exdark_config)
    case = 'coco_exdark'
    panel, datasets, packs, models, task, target_ap, f_src, f_cal, all_recs = _load_case_context(base_run, base_conf, case)
    base_reg = deepcopy(base_conf['regimes']['R_sensitivity'])
    n_cal_pool = len(datasets['Cal']['images'])

    # Pre-fit base candidates once for B=64 and B=256 on R_sensitivity so 1A and 1B reuse identical source fits.
    print('[Stage 1] Pre-fitting R_sensitivity base candidates on coco_exdark (B=64, B=256)...', flush=True)
    base_cache = {}
    for B in (64, 256):
        recs = [r for r in all_recs if r['sampling'] == 'image' and int(r['budget']) == B]
        items = []
        for rec in recs:
            ix = np.asarray(rec['indices'], int)
            sub_cal = feat_take(f_cal, ix)
            cands, _, _ = fit_candidates(f_src, sub_cal, base_reg, seed=rec['seed'],
                                         include_ess_ablation=False, include_extended=False)
            wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)
            direct = _ap_map(packs['Cal'], wcal, panel)
            ap_unw = _ap_map(packs['Source'], cands['Unweighted']['weights'], panel)
            ap_m = _ap_map(packs['Source'], cands['Controlled_M']['weights'], panel)
            ap_j = _ap_map(packs['Source'], cands['Controlled_J']['weights'], panel)
            items.append((rec, ix, sub_cal, cands, direct, ap_unw, ap_m, ap_j))
        base_cache[B] = items
        print(f'[Stage 1] Cached {len(items)} designs for B={B}', flush=True)

    # ------------------------------------------------------------------ 1A. Joint Group Bootstrap Ablation
    print('[Stage 1A] Running joint group-bootstrap ablation (source refit inside bootstrap)...', flush=True)
    jb_rows = []
    jb_summary = []
    for B in (64, 256):
        gaps_fix, gaps_jb, regs_fix, regs_jb = [], [], [], []
        t_fix_list, t_jb_list = [], []
        cf_fix, cf_jb = [], []
        for rec, ix, sub_cal, cands, direct, ap_unw, ap_m, ap_j in base_cache[B]:
            t0 = time.time()
            _, p_fix, d_fix = cal_residual_shrinkage(
                packs['Cal'], direct, ap_j, ix, sub_cal['groups'], panel, rec['seed'],
                draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)
            t_fix = time.time() - t0

            t1 = time.time()
            p_jb, d_jb = cal_residual_shrinkage_joint_boot(
                f_src, f_cal, packs['Source'], packs['Cal'], direct, ap_j, ix, sub_cal['groups'],
                base_reg, panel, rec['seed'], draws=24, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75)
            t_jb = time.time() - t1

            u_fix, _ = bank_utility(p_fix, target_ap, task)
            u_jb, _ = bank_utility(p_jb, target_ap, task)
            gaps_fix.append(u_fix['Gap']); gaps_jb.append(u_jb['Gap'])
            regs_fix.append(u_fix['Regret']); regs_jb.append(u_jb['Regret'])
            t_fix_list.append(t_fix); t_jb_list.append(t_jb)
            cf_fix.append(float(d_fix.get('contrast_shrinkage_factor', np.nan)))
            cf_jb.append(float(d_jb.get('contrast_shrinkage_factor', np.nan)))
            jb_rows.append({
                'case': case, 'budget': B, 'rep': rec['rep'],
                'Gap_fixed_source': u_fix['Gap'], 'Gap_joint_boot': u_jb['Gap'],
                'Gap_diff_jb_minus_fix': u_jb['Gap'] - u_fix['Gap'],
                'Regret_fixed_source': u_fix['Regret'], 'Regret_joint_boot': u_jb['Regret'],
                'contrast_factor_fix': d_fix.get('contrast_shrinkage_factor', np.nan),
                'contrast_factor_jb': d_jb.get('contrast_shrinkage_factor', np.nan),
                'status_fix': d_fix.get('status'), 'status_jb': d_jb.get('status'),
                'time_sec_fix': t_fix, 'time_sec_jb': t_jb,
            })
        p_gap = _paired_row(np.asarray(gaps_jb) - np.asarray(gaps_fix))
        p_reg = _paired_row(np.asarray(regs_jb) - np.asarray(regs_fix))
        jb_summary.append({
            'case': case, 'budget': B, 'n_designs': len(gaps_fix),
            'Gap_fixed_mean': float(np.mean(gaps_fix)), 'Gap_fixed_SD': float(np.std(gaps_fix, ddof=1)),
            'Gap_joint_boot_mean': float(np.mean(gaps_jb)), 'Gap_joint_boot_SD': float(np.std(gaps_jb, ddof=1)),
            'Gap_diff_jb_minus_fix': p_gap['diff_mean'], 'Gap_diff_ci_lo': p_gap['ci_lo'],
            'Gap_diff_ci_hi': p_gap['ci_hi'], 'Gap_diff_p': p_gap['p_two_sided'],
            'Regret_fixed_mean': float(np.mean(regs_fix)), 'Regret_joint_boot_mean': float(np.mean(regs_jb)),
            'Regret_diff_p': p_reg['p_two_sided'],
            'mean_contrast_factor_fix': float(np.nanmean(cf_fix)), 'mean_contrast_factor_jb': float(np.nanmean(cf_jb)),
            'mean_sec_per_design_fix': float(np.mean(t_fix_list)), 'mean_sec_per_design_jb': float(np.mean(t_jb_list)),
            'cost_multiplier_jb_over_fix': float(np.mean(t_jb_list) / max(np.mean(t_fix_list), 1e-6)),
        })
    write_csv(out_dir / 'JOINT_BOOT_ABLATION_BY_DESIGN.csv', jb_rows)
    write_csv(out_dir / 'JOINT_BOOT_ABLATION_SUMMARY.csv', jb_summary)
    print('[Stage 1A] Complete.', flush=True)

    # ------------------------------------------------------------------ 1B-1. max_shrinkage Sensitivity
    print('[Stage 1B-1] Running max_shrinkage sensitivity {0.50, 0.75, 1.00}...', flush=True)
    ms_rows = []
    for B in (64, 256):
        for ms in (0.50, 0.75, 1.00):
            g_j, g_m, g_dc, r_j, r_m, r_dc = [], [], [], [], [], []
            for rec, ix, sub_cal, cands, direct, ap_unw, ap_m, ap_j in base_cache[B]:
                _, p_j, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_cal['groups'], panel, rec['seed'],
                                                   draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=ms)
                _, p_m, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_m, ix, sub_cal['groups'], panel, rec['seed'],
                                                   draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=ms)
                uj, _ = bank_utility(p_j, target_ap, task)
                um, _ = bank_utility(p_m, target_ap, task)
                ud, _ = bank_utility(direct if all(np.isfinite(list(direct.values()))) else ap_unw, target_ap, task)
                g_j.append(uj['Gap']); g_m.append(um['Gap']); g_dc.append(ud['Gap'])
                r_j.append(uj['Regret']); r_m.append(um['Regret']); r_dc.append(ud['Regret'])
            p_jm = _paired_row(np.asarray(g_j) - np.asarray(g_m))
            p_jd = _paired_row(np.asarray(g_j) - np.asarray(g_dc))
            ms_rows.append({
                'case': case, 'budget': B, 'max_shrinkage': ms, 'n_designs': len(g_j),
                'CalResShr_J_Gap': float(np.mean(g_j)), 'CalResShr_J_Gap_SD': float(np.std(g_j, ddof=1)),
                'CalResShr_J_Regret': float(np.mean(r_j)),
                'CalResShr_M_Gap': float(np.mean(g_m)), 'DirectCal_Gap': float(np.mean(g_dc)),
                'J_minus_M_Gap': p_jm['diff_mean'], 'J_minus_M_ci_hi': p_jm['ci_hi'], 'J_minus_M_p': p_jm['p_two_sided'],
                'J_minus_DirectCal_Gap': p_jd['diff_mean'], 'J_minus_DirectCal_ci_hi': p_jd['ci_hi'], 'J_minus_DirectCal_p': p_jd['p_two_sided'],
            })
    write_csv(out_dir / 'PARAM_SENSITIVITY_MAX_SHRINKAGE.csv', ms_rows)

    # ------------------------------------------------------------------ 1B-2. Stability Constraint Sensitivity
    print('[Stage 1B-2] Running stability constraint sensitivity (ESS/clip/group_mult/combo)...', flush=True)
    stability_regimes = {
        'R_sensitivity': {'clip': [0.0, 5.0], 'ess_ratio_min': 0.25, 'max_group_weight_multiplier': None},
        'R_ess_040': {'clip': [0.0, 5.0], 'ess_ratio_min': 0.40, 'max_group_weight_multiplier': None},
        'R_ess_055': {'clip': [0.0, 5.0], 'ess_ratio_min': 0.55, 'max_group_weight_multiplier': None},
        'R_clip_3': {'clip': [0.0, 3.0], 'ess_ratio_min': 0.25, 'max_group_weight_multiplier': None},
        'R_clip_2': {'clip': [0.0, 2.0], 'ess_ratio_min': 0.25, 'max_group_weight_multiplier': None},
        'R_gmult_3x': {'clip': [0.0, 5.0], 'ess_ratio_min': 0.25, 'max_group_weight_multiplier': 3.0},
        'R_gmult_2x': {'clip': [0.0, 5.0], 'ess_ratio_min': 0.25, 'max_group_weight_multiplier': 2.0},
        'R_stable_combo': {'clip': [0.0, 3.0], 'ess_ratio_min': 0.40, 'max_group_weight_multiplier': 3.0},
    }
    stab_rows = []
    recs_256 = [r for r in all_recs if r['sampling'] == 'image' and int(r['budget']) == 256]
    for rname, ov in stability_regimes.items():
        reg = deepcopy(base_reg)
        reg.update(ov)
        if reg.get('max_group_weight_multiplier') is None:
            reg.pop('max_group_weight_multiplier', None)
        j_ok = 0; ess_list = []; maxg_list = []; top1_infl = np.nan
        g_m, g_j, g_sm, g_sj, r_j, r_sj = [], [], [], [], [], []
        for idx_r, rec in enumerate(recs_256):
            ix = np.asarray(rec['indices'], int)
            sub_cal = feat_take(f_cal, ix)
            cands, _, _ = fit_candidates(f_src, sub_cal, reg, seed=rec['seed'], include_ess_ablation=False, include_extended=False)
            wj = cands['Controlled_J']['weights']; wm = cands['Controlled_M']['weights']
            gd = group_ess(wj, f_src['groups'])
            ess_list.append(gd['group_ESS_ratio']); maxg_list.append(gd['max_group_share'])
            if cands['Controlled_J'].get('fallback') == 'none':
                j_ok += 1
            if idx_r == 0:
                infl = group_influence_analysis(packs['Source'], f_src['groups'], wm, wj, target_ap, panel,
                                                case=case, budget=256, regime_name=rname, max_groups=25, seed=base_conf['seed'])
                top1_infl = float(infl[0]['abs_influence']) if infl else np.nan
            ap_m = _ap_map(packs['Source'], wm, panel)
            ap_j = _ap_map(packs['Source'], wj, panel)
            wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)
            direct = _ap_map(packs['Cal'], wcal, panel)
            _, p_sm, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_m, ix, sub_cal['groups'], panel, rec['seed'],
                                                draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)
            _, p_sj, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_cal['groups'], panel, rec['seed'],
                                                draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)
            um, _ = bank_utility(ap_m, target_ap, task); uj, _ = bank_utility(ap_j, target_ap, task)
            usm, _ = bank_utility(p_sm, target_ap, task); usj, _ = bank_utility(p_sj, target_ap, task)
            g_m.append(um['Gap']); g_j.append(uj['Gap']); r_j.append(uj['Regret'])
            g_sm.append(usm['Gap']); g_sj.append(usj['Gap']); r_sj.append(usj['Regret'])
        p_sjm = _paired_row(np.asarray(g_sj) - np.asarray(g_sm))
        stab_rows.append({
            'case': case, 'budget': 256, 'regime': rname, 'n_designs': len(recs_256),
            'J_feasible_rate': j_ok / max(len(recs_256), 1),
            'J_mean_ESS_ratio': float(np.mean(ess_list)), 'J_mean_max_group_share': float(np.mean(maxg_list)),
            'J_top1_group_influence': top1_infl,
            'Controlled_M_Gap': float(np.mean(g_m)), 'Controlled_J_Gap': float(np.mean(g_j)), 'Controlled_J_Regret': float(np.mean(r_j)),
            'CalResShr_M_Gap': float(np.mean(g_sm)), 'CalResShr_J_Gap': float(np.mean(g_sj)), 'CalResShr_J_Regret': float(np.mean(r_sj)),
            'CalResShr_J_minus_M_Gap': p_sjm['diff_mean'], 'CalResShr_J_minus_M_ci_hi': p_sjm['ci_hi'], 'CalResShr_J_minus_M_p': p_sjm['p_two_sided'],
        })
    write_csv(out_dir / 'PARAM_SENSITIVITY_STABILITY.csv', stab_rows)

    # ------------------------------------------------------------------ 1B-3. Feature Mode Sensitivity
    print('[Stage 1B-3] Running feature_mode sensitivity {NS_only, coarse_RNS, NS_class_scale}...', flush=True)
    fm_rows = []
    for fmode in ('NS_only', 'coarse_RNS', 'NS_class_scale'):
        fs_m = build_features(datasets['Source'], base_conf['feature_schema'], panel, fmode)
        fc_m = build_features(datasets['Cal'], base_conf['feature_schema'], panel, fmode)
        j_ok = 0; g_m, g_j, g_sm, g_sj, r_sj = [], [], [], [], []
        for rec in recs_256:
            ix = np.asarray(rec['indices'], int)
            sub_cal = feat_take(fc_m, ix)
            cands, _, _ = fit_candidates(fs_m, sub_cal, base_reg, seed=rec['seed'], include_ess_ablation=False, include_extended=False)
            if cands['Controlled_J'].get('fallback') == 'none':
                j_ok += 1
            ap_m = _ap_map(packs['Source'], cands['Controlled_M']['weights'], panel)
            ap_j = _ap_map(packs['Source'], cands['Controlled_J']['weights'], panel)
            wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)
            direct = _ap_map(packs['Cal'], wcal, panel)
            _, p_sm, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_m, ix, sub_cal['groups'], panel, rec['seed'],
                                                draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)
            _, p_sj, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_cal['groups'], panel, rec['seed'],
                                                draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)
            um, _ = bank_utility(ap_m, target_ap, task); uj, _ = bank_utility(ap_j, target_ap, task)
            usm, _ = bank_utility(p_sm, target_ap, task); usj, _ = bank_utility(p_sj, target_ap, task)
            g_m.append(um['Gap']); g_j.append(uj['Gap'])
            g_sm.append(usm['Gap']); g_sj.append(usj['Gap']); r_sj.append(usj['Regret'])
        p_sjm = _paired_row(np.asarray(g_sj) - np.asarray(g_sm))
        fm_rows.append({
            'case': case, 'budget': 256, 'feature_mode': fmode, 'n_designs': len(recs_256),
            'J_feasible_rate': j_ok / max(len(recs_256), 1),
            'Controlled_M_Gap': float(np.mean(g_m)), 'Controlled_J_Gap': float(np.mean(g_j)),
            'CalResShr_M_Gap': float(np.mean(g_sm)), 'CalResShr_J_Gap': float(np.mean(g_sj)), 'CalResShr_J_Regret': float(np.mean(r_sj)),
            'CalResShr_J_minus_M_Gap': p_sjm['diff_mean'], 'CalResShr_J_minus_M_ci_hi': p_sjm['ci_hi'], 'CalResShr_J_minus_M_p': p_sjm['p_two_sided'],
        })
    write_csv(out_dir / 'PARAM_SENSITIVITY_FEATURE_MODE.csv', fm_rows)

    # ------------------------------------------------------------------ 1C. Clean Aerial UAVDT Re-run + minimum_groups sensitivity
    mg_rows = []
    # First evaluate minimum_groups on high-group coco_exdark
    for mg in (10, 20, 30):
        g_j, r_j, act = [], [], 0
        for rec, ix, sub_cal, cands, direct, ap_unw, ap_m, ap_j in base_cache[256]:
            _, p_j, d_j = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_cal['groups'], panel, rec['seed'],
                                                 draws=128, minimum_groups=mg, minimum_valid_draws=20, max_shrinkage=0.75)
            if d_j.get('correction_evaluable'):
                act += 1
            uj, _ = bank_utility(p_j, target_ap, task)
            g_j.append(uj['Gap']); r_j.append(uj['Regret'])
        mg_rows.append({
            'case': 'coco_exdark', 'budget': 256, 'minimum_groups': mg, 'n_designs': len(g_j),
            'correction_active_rate': act / max(len(g_j), 1),
            'CalResShr_J_Gap': float(np.mean(g_j)), 'CalResShr_J_Gap_SD': float(np.std(g_j, ddof=1)),
            'CalResShr_J_Regret': float(np.mean(r_j)),
        })

    aerial_run_dir = None
    if not args.skip_aerial:
        aerial_run_id = f'stage1_aerial_uavdt_{ts}'
        with (log_dir / 'aerial_uavdt.log').open('w', encoding='utf-8') as astream:
            aerial_run_dir = run_stage1c_aerial(args.aerial_config, aerial_run_id, astream)
        # Evaluate minimum_groups sensitivity on low-group aerial_uavdt (11 Cal sequences)
        aconf = read(ROOT / args.aerial_config)
        ap_panel, ads, apacks, amods, atask, atarget, af_src, af_cal, arecs = _load_case_context(aerial_run_dir, aconf, 'aerial_uavdt')
        areg = deepcopy(aconf['regimes']['R_sensitivity'])
        arecs_256 = [r for r in arecs if r['sampling'] == 'image' and int(r['budget']) == 256]
        acache = []
        n_acal = len(ads['Cal']['images'])
        for rec in arecs_256:
            ix = np.asarray(rec['indices'], int)
            sub_cal = feat_take(af_cal, ix)
            cands, _, _ = fit_candidates(af_src, sub_cal, areg, seed=rec['seed'], include_ess_ablation=False, include_extended=False)
            wcal = np.bincount(ix, minlength=n_acal).astype(float)
            direct = _ap_map(apacks['Cal'], wcal, ap_panel)
            ap_j = _ap_map(apacks['Source'], cands['Controlled_J']['weights'], ap_panel)
            acache.append((rec, ix, sub_cal, direct, ap_j))
        for mg in (10, 20, 30):
            g_j, r_j, act = [], [], 0
            for rec, ix, sub_cal, direct, ap_j in acache:
                _, p_j, d_j = cal_residual_shrinkage(apacks['Cal'], direct, ap_j, ix, sub_cal['groups'], ap_panel, rec['seed'],
                                                     draws=128, minimum_groups=mg, minimum_valid_draws=20, max_shrinkage=0.75)
                if d_j.get('correction_evaluable'):
                    act += 1
                uj, _ = bank_utility(p_j, atarget, atask)
                g_j.append(uj['Gap']); r_j.append(uj['Regret'])
            mg_rows.append({
                'case': 'aerial_uavdt', 'budget': 256, 'minimum_groups': mg, 'n_designs': len(g_j),
                'correction_active_rate': act / max(len(g_j), 1),
                'CalResShr_J_Gap': float(np.mean(g_j)), 'CalResShr_J_Gap_SD': float(np.std(g_j, ddof=1)),
                'CalResShr_J_Regret': float(np.mean(r_j)),
            })
    write_csv(out_dir / 'PARAM_SENSITIVITY_MIN_GROUPS.csv', mg_rows)

    summary = {
        'run_id': run_id,
        'completed': True,
        'base_exdark_run': args.base_exdark_run,
        'aerial_run_dir': str(aerial_run_dir.relative_to(ROOT).as_posix()) if aerial_run_dir else None,
        'joint_boot_summary': jb_summary,
        'max_shrinkage_rows': ms_rows,
        'stability_rows': stab_rows,
        'feature_mode_rows': fm_rows,
        'min_groups_rows': mg_rows,
    }
    write_json(out_dir / 'STAGE1_SUMMARY.json', summary)
    print(f'[Stage 1] ALL COMPLETE -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
