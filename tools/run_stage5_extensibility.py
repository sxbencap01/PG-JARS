"""Stage 5 Extensibility & Boundary Diagnostics (Zero GPU Inference).

5A. 18-Model Truly Heterogeneous Combined Bank + 9-Family Zero-Resolution-Duplication Bank:
    Reuses Stage 2 (12 models) + Stage 3 (6 unseen heterogeneous architectures) matched packs and Stage 2 frozen weights
    across coco_exdark, coco_voc2007, coco_bdd (B in {64, 128, 256, 512}, 30 designs) to verify conclusions on a
    multi-paradigm detector library (R50-FPN, VGG-SSD, MobileNetV3-SSDLite/FRCNN, CSPDarknet-YOLO11s, ViT-RTDETR_L).

5B. Boundary Relaxation Deep Dive on Structural-Infeasibility Domains (coco_bdd & coco_visdrone):
    Reuses Stage 2 coco_bdd (30 designs, B=256) and Stage 4 coco_visdrone (20 designs, B=256) matched packs to sweep
    clip ceilings (5/10/20), ESS floors, and relative-only composition matching (relaxing gt_mean_relative_band) to test
    whether extreme density-gap domains become feasible and beneficial or suffer ESS collapse when forced.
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
from paper1.optimization import reference, tv
from paper1.strategies import fit_candidates, cal_residual_shrinkage
from paper1.statistics import paired_t_interval

STAGE2_EIGHT_HUNDRED = [
    'coco_pre_fasterrcnn_v2_i800',
    'coco_pre_fcos_i800',
    'coco_pre_retinanet_v2_i800',
]


def _ap_map(packs, weights, panel):
    out = {}
    for mid, pack in packs.items():
        res = weighted_ap(pack, weights, area='all', panel=panel)
        out[mid] = float(res['ap']) if res.get('evaluable') else np.nan
    return out


def _paired_stats(a, b):
    da = np.asarray(a, float)
    db = np.asarray(b, float)
    diff = da - db
    valid = diff[np.isfinite(diff)]
    if len(valid) < 2:
        return {'n': int(len(valid)), 'diff': float(valid.mean()) if len(valid) else np.nan,
                'ci_lo': np.nan, 'ci_hi': np.nan, 'p': np.nan}
    pt = paired_t_interval(valid)
    return {'n': int(len(valid)), 'diff': float(valid.mean()),
            'ci_lo': float(pt['lower']), 'ci_hi': float(pt['upper']), 'p': float(pt['p_two_sided'])}


def run_stage5a(stage2_run: Path, stage3_run: Path, out_dir: Path):
    print('[Stage 5A] Running 18-model heterogeneous & 9-family zero-dup bank evaluation...', flush=True)
    proto = read(stage2_run / 'protocol.json')
    conf = proto['contract']['config']
    unseen_specs = read(ROOT / 'configs/models_unseen_stage3.json')['coco']
    unseen_ids = [s['id'] for s in unseen_specs]
    regime_name = conf['primary_regime']
    cal_corr_kw = {k: v for k, v in conf.get('cal_correction', {}).items()
                   if k in {'draws', 'minimum_groups', 'minimum_valid_draws', 'common_shift_shrinkage', 'max_shrinkage'}}

    summary_rows = []
    paired_rows = []

    for case in ('coco_exdark', 'coco_voc2007', 'coco_bdd'):
        panel = conf['cases'][case]['panel']
        datasets = {r: read(stage2_run / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
        packs = {}
        for role in ('Source', 'Cal', 'Eval'):
            idx = read(stage2_run / f'cache/PACK_{role.upper()}_INDEX.json')[case]
            p_old = {m: load_pack(stage2_run / p) for m, p in idx.items()}
            p_new = {m: load_pack(stage3_run / 'matched_unseen' / case / role / f'{m}.npz') for m in unseen_ids}
            packs[role] = {**p_old, **p_new}

        all_18 = sorted(packs['Source'])
        fam_9 = sorted([m for m in STAGE2_EIGHT_HUNDRED if m in packs['Source']] + unseen_ids)
        bank_views = [
            ('bank_18m_heterogeneous', all_18),
            ('bank_9fam_no_res_dup', fam_9),
        ]

        f_cal = build_features(datasets['Cal'], conf['feature_schema'], panel, conf['feature_mode'])
        n_cal_pool = len(datasets['Cal']['images'])
        w_eval = np.ones(len(datasets['Eval']['images']), float)
        target_18 = _ap_map(packs['Eval'], w_eval, panel)
        all_recs = load_designs(stage2_run, case)['records']

        for B in (64, 128, 256, 512):
            recs = [r for r in all_recs if r['sampling'] == 'image' and int(r['budget']) == B]
            if not recs:
                continue
            print(f'[Stage 5A] {case} B={B} ({len(recs)} designs)...', flush=True)
            # Precompute frozen-weight APs across all 18 models once per design
            per_design_aps = []
            for rec in recs:
                ix = np.asarray(rec['indices'], int)
                sub_cal = feat_take(f_cal, ix)
                wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)
                _, c_frozen, _ = load_frozen_design(stage2_run, case, regime_name, rec)
                ap_base = {}
                for mname in ('Unweighted', 'Controlled_M', 'Controlled_J', 'Entropy_J', 'DC_IW', 'KMM', 'OT_Sinkhorn'):
                    if mname in c_frozen:
                        ap_base[mname] = _ap_map(packs['Source'], c_frozen[mname]['weights'], panel)
                ap_direct = _ap_map(packs['Cal'], wcal, panel)
                per_design_aps.append((rec, ix, sub_cal, ap_base, ap_direct))

            for view_name, model_subset in bank_views:
                task = [{'id': view_name, 'type': 'complete_bank', 'candidates': model_subset}]
                t_sub = {m: target_18[m] for m in model_subset}
                sorted_t = sorted(t_sub.values(), reverse=True)
                top1_top2 = float(sorted_t[0] - sorted_t[1]) if len(sorted_t) >= 2 else np.nan
                cal_sub_packs = {m: packs['Cal'][m] for m in model_subset}

                methods_eval = ['Unweighted', 'Controlled_M', 'Controlled_J', 'Entropy_J', 'DC_IW', 'KMM',
                                'OT_Sinkhorn', 'DirectCal', 'CalResShr_Unw', 'CalResShr_M', 'CalResidualShrinkage']
                metrics_by_m = {m: {'Gap': [], 'Regret': [], 'Kendall_tau_b': []} for m in methods_eval}
                dc_ok_flags = []

                for rec, ix, sub_cal, ap_base, ap_direct in per_design_aps:
                    d_sub = {m: ap_direct[m] for m in model_subset}
                    d_ok = all(np.isfinite(list(d_sub.values())))
                    dc_ok_flags.append(d_ok)
                    ap_m_all = {}
                    for mname in ('Unweighted', 'Controlled_M', 'Controlled_J', 'Entropy_J', 'DC_IW', 'KMM', 'OT_Sinkhorn'):
                        if mname in ap_base:
                            ap_m_all[mname] = {m: ap_base[mname][m] for m in model_subset}
                    ap_m_all['DirectCal'] = d_sub if d_ok else ap_m_all['Unweighted']
                    for base_name, out_name in [('Unweighted', 'CalResShr_Unw'),
                                                ('Controlled_M', 'CalResShr_M'),
                                                ('Controlled_J', 'CalResidualShrinkage')]:
                        if d_ok:
                            _, shr_ap, _ = cal_residual_shrinkage(
                                cal_sub_packs, d_sub, ap_m_all[base_name], ix, sub_cal['groups'],
                                panel, rec['seed'], **cal_corr_kw)
                        else:
                            shr_ap = ap_m_all[base_name]
                        ap_m_all[out_name] = shr_ap

                    for mname in methods_eval:
                        if mname not in ap_m_all:
                            continue
                        u, _ = bank_utility(ap_m_all[mname], t_sub, task)
                        metrics_by_m[mname]['Gap'].append(u['Gap'])
                        metrics_by_m[mname]['Regret'].append(u['Regret'])
                        metrics_by_m[mname]['Kendall_tau_b'].append(u['Kendall_tau_b'])

                dc_rate = float(np.mean(dc_ok_flags)) if dc_ok_flags else np.nan
                for mname in methods_eval:
                    gv = np.asarray(metrics_by_m[mname]['Gap'], float)
                    rv = np.asarray(metrics_by_m[mname]['Regret'], float)
                    kv = np.asarray(metrics_by_m[mname]['Kendall_tau_b'], float)
                    if not len(gv):
                        continue
                    summary_rows.append({
                        'bank_view': view_name, 'n_models': len(model_subset),
                        'case': case, 'budget': B, 'regime': regime_name, 'method': mname,
                        'n_designs': len(gv), 'DirectCal_avail_rate': dc_rate,
                        'Target_Eval_AP_min': float(min(t_sub.values())),
                        'Target_Eval_AP_max': float(max(t_sub.values())),
                        'Top1_Top2_margin_AP': top1_top2,
                        'Gap_mean': float(np.nanmean(gv)),
                        'Gap_SD': float(np.nanstd(gv, ddof=1)) if len(gv) > 1 else 0.0,
                        'Regret_mean': float(np.nanmean(rv)),
                        'Kendall_tau_b_mean': float(np.nanmean(kv)),
                    })

                for a, b in [('Controlled_J', 'Controlled_M'), ('Controlled_J', 'Unweighted'),
                             ('CalResidualShrinkage', 'CalResShr_M'), ('CalResidualShrinkage', 'CalResShr_Unw'),
                             ('CalResidualShrinkage', 'DirectCal'), ('Controlled_J', 'DirectCal')]:
                    for metric in ('Gap', 'Regret'):
                        st = _paired_stats(metrics_by_m[a][metric], metrics_by_m[b][metric])
                        paired_rows.append({
                            'bank_view': view_name, 'n_models': len(model_subset),
                            'case': case, 'budget': B, 'regime': regime_name,
                            'contrast': f'{a} - {b}', 'metric': metric, 'n_designs': st['n'],
                            'point_difference': st['diff'], 'ci_lo': st['ci_lo'],
                            'ci_hi': st['ci_hi'], 'p_two_sided': st['p'],
                        })

    write_csv(out_dir / 'STAGE5A_HETEROGENEOUS_BANK_SUMMARY.csv', summary_rows)
    write_csv(out_dir / 'STAGE5A_HETEROGENEOUS_PAIRED_TESTS.csv', paired_rows)
    print(f'[Stage 5A] Complete ({len(summary_rows)} summary rows, {len(paired_rows)} paired tests).', flush=True)
    return summary_rows, paired_rows


def run_stage5b(stage2_run: Path, stage4_run: Path, out_dir: Path):
    print('[Stage 5B] Running constraint boundary & relaxation deep dive on coco_bdd and coco_visdrone...', flush=True)
    relax_regimes = {
        'R_sensitivity_base': {'clip': [0.0, 5.0], 'ess_ratio_min': 0.25, 'gt_mean_relative_band': 0.05, 'max_group_weight_multiplier': None},
        'R_clip_10': {'clip': [0.0, 10.0], 'ess_ratio_min': 0.25, 'gt_mean_relative_band': 0.05, 'max_group_weight_multiplier': None},
        'R_clip_20': {'clip': [0.0, 20.0], 'ess_ratio_min': 0.25, 'gt_mean_relative_band': 0.05, 'max_group_weight_multiplier': None},
        'R_clip_20_ess_010': {'clip': [0.0, 20.0], 'ess_ratio_min': 0.10, 'gt_mean_relative_band': 0.05, 'max_group_weight_multiplier': None},
        'R_relax_mean_clip5': {'clip': [0.0, 5.0], 'ess_ratio_min': 0.25, 'gt_mean_relative_band': 50.0, 'max_group_weight_multiplier': None},
        'R_relax_mean_clip10': {'clip': [0.0, 10.0], 'ess_ratio_min': 0.25, 'gt_mean_relative_band': 50.0, 'max_group_weight_multiplier': None},
        'R_relax_mean_stable': {'clip': [0.0, 3.0], 'ess_ratio_min': 0.40, 'gt_mean_relative_band': 50.0, 'max_group_weight_multiplier': 3.0},
    }

    rows = []
    targets = [
        ('coco_bdd', stage2_run),
        ('coco_visdrone', stage4_run),
    ]
    for case, run_dir in targets:
        if not (run_dir / 'protocol.json').exists():
            print(f'[Stage 5B] Skipping {case} (missing {run_dir})', flush=True)
            continue
        conf = read(run_dir / 'protocol.json')['contract']['config']
        panel = conf['cases'][case]['panel']
        datasets = {r: read(run_dir / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
        index = {r: read(run_dir / f'cache/PACK_{r.upper()}_INDEX.json')[case] for r in ('Source', 'Cal', 'Eval')}
        packs = {r: {m: load_pack(run_dir / p) for m, p in index[r].items()} for r in ('Source', 'Cal', 'Eval')}
        models = sorted(packs['Source'])
        task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
        target_ap = _ap_map(packs['Eval'], np.ones(len(datasets['Eval']['images'])), panel)
        f_src = build_features(datasets['Source'], conf['feature_schema'], panel, conf['feature_mode'])
        f_cal = build_features(datasets['Cal'], conf['feature_schema'], panel, conf['feature_mode'])
        n_cal_pool = len(datasets['Cal']['images'])
        all_recs = load_designs(run_dir, case)['records']
        recs = [r for r in all_recs if r['sampling'] == 'image' and int(r['budget']) == 256]
        base_reg = deepcopy(conf['regimes']['R_sensitivity'])
        cal_corr_kw = {k: v for k, v in conf.get('cal_correction', {}).items()
                       if k in {'draws', 'minimum_groups', 'minimum_valid_draws', 'common_shift_shrinkage', 'max_shrinkage'}}

        # Cache DirectCal AP and Unweighted AP once per design
        unw_ap = _ap_map(packs['Source'], np.ones(len(f_src['ids']), float), panel)
        design_cache = []
        for rec in recs:
            ix = np.asarray(rec['indices'], int)
            sub_cal = feat_take(f_cal, ix)
            wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)
            direct = _ap_map(packs['Cal'], wcal, panel)
            design_cache.append((rec, ix, sub_cal, direct))

        for rname, ov in relax_regimes.items():
            reg = deepcopy(base_reg)
            reg.update(ov)
            if reg.get('max_group_weight_multiplier') is None:
                reg.pop('max_group_weight_multiplier', None)
            print(f'[Stage 5B] {case} {rname} ({len(recs)} designs)...', flush=True)
            m_ok = j_ok = 0
            ess_list, maxg_list, tvj_list, gtmean_list = [], [], [], []
            g_m, g_j, g_sm, g_sj, g_dc, r_j, r_sj, r_dc = [], [], [], [], [], [], [], []

            for rec, ix, sub_cal, direct in design_cache:
                cands, _, q = fit_candidates(f_src, sub_cal, reg, seed=rec['seed'],
                                             include_ess_ablation=False, include_extended=False)
                wm = cands['Controlled_M']['weights']; wj = cands['Controlled_J']['weights']
                if cands['Controlled_M'].get('fallback') == 'none':
                    m_ok += 1
                if cands['Controlled_J'].get('fallback') == 'none':
                    j_ok += 1
                gd = group_ess(wj, f_src['groups'])
                ess_list.append(gd['group_ESS_ratio'])
                maxg_list.append(gd['max_group_share'])
                tvj_list.append(tv(f_src['blocks']['GT_joint'], wj, q['GT_joint']))
                gtmean_list.append(float((wj @ f_src['gt']) / len(wj)))

                ap_m = _ap_map(packs['Source'], wm, panel)
                ap_j = _ap_map(packs['Source'], wj, panel)
                d_ok = all(np.isfinite(list(direct.values())))
                if d_ok:
                    _, p_sm, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_m, ix, sub_cal['groups'], panel, rec['seed'], **cal_corr_kw)
                    _, p_sj, _ = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_cal['groups'], panel, rec['seed'], **cal_corr_kw)
                else:
                    p_sm, p_sj = ap_m, ap_j

                um, _ = bank_utility(ap_m, target_ap, task)
                uj, _ = bank_utility(ap_j, target_ap, task)
                usm, _ = bank_utility(p_sm, target_ap, task)
                usj, _ = bank_utility(p_sj, target_ap, task)
                udc, _ = bank_utility(direct if d_ok else unw_ap, target_ap, task)
                g_m.append(um['Gap']); g_j.append(uj['Gap']); r_j.append(uj['Regret'])
                g_sm.append(usm['Gap']); g_sj.append(usj['Gap']); r_sj.append(usj['Regret'])
                g_dc.append(udc['Gap']); r_dc.append(udc['Regret'])

            p_jm = _paired_stats(g_j, g_m)
            p_sjm = _paired_stats(g_sj, g_sm)
            p_sjdc = _paired_stats(g_sj, g_dc)
            rows.append({
                'case': case, 'budget': 256, 'regime': rname, 'n_designs': len(recs),
                'clip_max': reg['clip'][1], 'ess_floor': reg['ess_ratio_min'],
                'gt_mean_band': reg['gt_mean_relative_band'],
                'M_feasible_rate': m_ok / max(len(recs), 1),
                'J_feasible_rate': j_ok / max(len(recs), 1),
                'J_mean_ESS_ratio': float(np.mean(ess_list)),
                'J_mean_max_group_share': float(np.mean(maxg_list)),
                'J_mean_TV_Cal_joint': float(np.mean(tvj_list)),
                'J_mean_weighted_GT_per_img': float(np.mean(gtmean_list)),
                'Controlled_M_Gap': float(np.mean(g_m)),
                'Controlled_J_Gap': float(np.mean(g_j)),
                'Controlled_J_Regret': float(np.mean(r_j)),
                'CalResShr_M_Gap': float(np.mean(g_sm)),
                'CalResShr_J_Gap': float(np.mean(g_sj)),
                'CalResShr_J_Regret': float(np.mean(r_sj)),
                'DirectCal_Gap': float(np.mean(g_dc)),
                'DirectCal_Regret': float(np.mean(r_dc)),
                'J_minus_M_Gap': p_jm['diff'], 'J_minus_M_p': p_jm['p'],
                'CalResShr_J_minus_M_Gap': p_sjm['diff'], 'CalResShr_J_minus_M_p': p_sjm['p'],
                'CalResShr_J_minus_DirectCal_Gap': p_sjdc['diff'], 'CalResShr_J_minus_DirectCal_p': p_sjdc['p'],
            })

    write_csv(out_dir / 'STAGE5B_BOUNDARY_RELAXATION.csv', rows)
    print(f'[Stage 5B] Complete ({len(rows)} rows).', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage2-run', default='runs/stage2_multidomain_12m_20261203_221600')
    ap.add_argument('--stage3-run', default='runs/stage3_blind_test_20261205_075752')
    ap.add_argument('--stage4-run', default='runs/stage4_coco_visdrone_12m_20261205_075752')
    ap.add_argument('--run-id', default=None)
    args = ap.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    run_id = args.run_id or f'stage5_extensibility_{ts}'
    out_dir = ROOT / 'runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    s2 = ROOT / args.stage2_run
    s3 = ROOT / args.stage3_run
    s4 = ROOT / args.stage4_run

    s5a_sum, s5a_pair = run_stage5a(s2, s3, out_dir)
    s5b_rows = run_stage5b(s2, s4, out_dir)

    write_json(out_dir / 'STAGE5_SUMMARY.json', {
        'run_id': run_id,
        'completed': True,
        'stage2_run': args.stage2_run,
        'stage3_run': args.stage3_run,
        'stage4_run': args.stage4_run,
        'stage5a_summary_count': len(s5a_sum),
        'stage5a_paired_count': len(s5a_pair),
        'stage5b_rows': s5b_rows,
    })
    print(f'[Stage 5] ALL COMPLETE -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
