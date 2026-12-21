"""Run 4 ablations + 4 one-at-a-time parameter sensitivity studies reusing cached matched packs.

Writes all CSV tables and a machine-readable JSON summary into a fresh timestamped directory:
`runs/ablation_sensitivity_YYYYMMDD_HHMMSS/`.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import json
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
from paper1.strategies import fit_candidates, cal_residual_shrinkage
from paper1.extended_experiments import group_influence_analysis


def _ap_map(packs, weights, panel):
    out = {}
    for mid, pack in packs.items():
        res = weighted_ap(pack, weights, area='all', panel=panel)
        out[mid] = float(res['ap']) if res.get('evaluable') else np.nan
    return out


def _eval_case_regime(source_feat, cal_feat, source_packs, cal_packs, target_ap, panel, task, records, regime, seed, *,
                      include_extended=True, include_ess_ablation=True, compute_influence=False):
    by_method = {}
    ess_ratios = []
    max_gshares = []
    j_ok = 0
    top1_infl = np.nan
    for idx_r, rec in enumerate(records):
        ix = np.asarray(rec['indices'], int)
        sub_cal = feat_take(cal_feat, ix)
        cands, _, _ = fit_candidates(source_feat, sub_cal, regime, seed=rec['seed'],
                                     include_ess_ablation=include_ess_ablation, include_extended=include_extended)
        wj = cands['Controlled_J']['weights']
        gdiag = group_ess(wj, source_feat['groups'])
        ess_ratios.append(gdiag['group_ESS_ratio'])
        max_gshares.append(gdiag['max_group_share'])
        if cands['Controlled_J'].get('fallback') == 'none':
            j_ok += 1
        if compute_influence and idx_r == 0:
            infl = group_influence_analysis(source_packs, source_feat['groups'],
                                            cands['Controlled_M']['weights'], wj, target_ap, panel,
                                            case='', budget=rec['budget'], regime_name='', max_groups=25, seed=seed)
            top1_infl = float(infl[0]['abs_influence']) if infl else np.nan
        for mname, entry in cands.items():
            ap = _ap_map(source_packs, entry['weights'], panel)
            util, _ = bank_utility(ap, target_ap, task)
            by_method.setdefault(mname, []).append(util)
    summary = {}
    for mname, utils in by_method.items():
        gaps = [u['Gap'] for u in utils if np.isfinite(u['Gap'])]
        regs = [u['Regret'] for u in utils if np.isfinite(u['Regret'])]
        summary[mname] = {
            'Gap_mean': float(np.mean(gaps)) if gaps else np.nan,
            'Gap_SD': float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
            'Regret_mean': float(np.mean(regs)) if regs else np.nan,
        }
    meta = {
        'n_designs': len(records),
        'J_feasible_rate': float(j_ok / len(records)) if records else 0.0,
        'J_mean_ESS_ratio': float(np.mean(ess_ratios)) if ess_ratios else np.nan,
        'J_mean_max_group_share': float(np.mean(max_gshares)) if max_gshares else np.nan,
        'J_top1_group_influence': top1_infl,
    }
    return summary, meta


def main():
    cfg = read(ROOT / 'configs/ablation_sensitivity.json')
    base_run = ROOT / cfg['base_run']
    base_conf = read(ROOT / cfg['base_config'])
    ts = time.strftime('%Y%m%d_%H%M%S')
    out_dir = ROOT / 'runs' / f'ablation_sensitivity_{ts}'
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs_smoke').mkdir(exist_ok=True)
    (ROOT / 'logs_smoke/LATEST_ABLATION_RUN.txt').write_text(out_dir.name, encoding='utf-8')

    stability_rows = []
    comp_rows = []
    fmode_rows = []
    alpha_rows = []

    for case in cfg['cases']:
        print(f'=== CASE {case} ===', flush=True)
        panel = base_conf['cases'][case]['panel']
        datasets = {r: read(base_run / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
        index = {r: read(base_run / f'cache/PACK_{r.upper()}_INDEX.json')[case] for r in ('Source', 'Cal', 'Eval')}
        src_packs = {m: load_pack(base_run / p) for m, p in index['Source'].items()}
        cal_packs = {m: load_pack(base_run / p) for m, p in index['Cal'].items()}
        ev_packs = {m: load_pack(base_run / p) for m, p in index['Eval'].items()}
        models = sorted(src_packs)
        task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
        target_ap = _ap_map(ev_packs, np.ones(len(datasets['Eval']['images'])), panel)

        f_src = build_features(datasets['Source'], base_conf['feature_schema'], panel, base_conf['feature_mode'])
        f_cal = build_features(datasets['Cal'], base_conf['feature_schema'], panel, base_conf['feature_mode'])
        all_recs = load_designs(base_run, case)['records']
        B = int(cfg['primary_budget'])
        recs_primary = [r for r in all_recs if r['sampling'] == 'image' and int(r['budget']) == B]

        # 1. Stability & Parameter Sensitivity (ESS floor, clip, group cap)
        base_reg = deepcopy(base_conf['regimes']['R_sensitivity'])
        for rname, overrides in cfg['stability_regimes'].items():
            reg = deepcopy(base_reg)
            reg.update(overrides)
            summ, meta = _eval_case_regime(f_src, f_cal, src_packs, cal_packs, target_ap, panel, task,
                                           recs_primary, reg, base_conf['seed'],
                                           include_extended=(rname == 'R_sensitivity'),
                                           include_ess_ablation=(rname == 'R_sensitivity'),
                                           compute_influence=True)
            row = {'case': case, 'budget': B, 'regime_variant': rname,
                   'clip_hi': reg['clip'][1], 'ess_ratio_min': reg['ess_ratio_min'],
                   'max_group_weight_share': reg.get('max_group_weight_share'),
                   **meta,
                   'Controlled_J_Gap': summ['Controlled_J']['Gap_mean'],
                   'Controlled_J_SD': summ['Controlled_J']['Gap_SD'],
                   'Controlled_M_Gap': summ['Controlled_M']['Gap_mean'],
                   'Controlled_M_SD': summ['Controlled_M']['Gap_SD'],
                   'J_minus_M_Gap': summ['Controlled_J']['Gap_mean'] - summ['Controlled_M']['Gap_mean']}
            stability_rows.append(row)
            print(f"  [stability] {rname:16s} feas={meta['J_feasible_rate']:.2f} J_Gap={row['Controlled_J_Gap']:.3f} (SD={row['Controlled_J_SD']:.3f}) ESS={meta['J_mean_ESS_ratio']:.3f} maxG={meta['J_mean_max_group_share']:.4f} top1_infl={meta['J_top1_group_influence']:.4f}", flush=True)
            if rname == 'R_sensitivity':
                for mname in ('Unweighted', 'ZeroGT_Only', 'Controlled_M', 'Controlled_J', 'Entropy_J', 'Controlled_J_high_ESS_floor'):
                    if mname in summ:
                        comp_rows.append({'case': case, 'budget': B, 'method': mname, **summ[mname]})

        # 2. Feature Mode Sensitivity
        for fm in cfg['feature_modes']:
            fs = build_features(datasets['Source'], base_conf['feature_schema'], panel, fm)
            fc = build_features(datasets['Cal'], base_conf['feature_schema'], panel, fm)
            summ, meta = _eval_case_regime(fs, fc, src_packs, cal_packs, target_ap, panel, task,
                                           recs_primary, base_reg, base_conf['seed'],
                                           include_extended=False, include_ess_ablation=False)
            fmode_rows.append({'case': case, 'budget': B, 'feature_mode': fm, **meta,
                               'Controlled_M_Gap': summ['Controlled_M']['Gap_mean'],
                               'Controlled_J_Gap': summ['Controlled_J']['Gap_mean'],
                               'Controlled_J_SD': summ['Controlled_J']['Gap_SD'],
                               'J_minus_M_Gap': summ['Controlled_J']['Gap_mean'] - summ['Controlled_M']['Gap_mean']})
            print(f"  [fmode]     {fm:16s} feas={meta['J_feasible_rate']:.2f} M_Gap={summ['Controlled_M']['Gap_mean']:.3f} J_Gap={summ['Controlled_J']['Gap_mean']:.3f} (SD={summ['Controlled_J']['Gap_SD']:.3f})", flush=True)

        # 3. Blend Alpha Sensitivity & Cal Fusion across budgets
        for Bb in cfg['budgets']:
            recs_b = [r for r in all_recs if r['sampling'] == 'image' and int(r['budget']) == int(Bb)]
            by_m = {k: [] for k in ['DirectCal', 'Controlled_J', 'CalResidualShrinkage'] + [f'CalSourceBlend_a{a:.2f}' for a in cfg['blend_alphas']]}
            direct_ok_count = 0
            for rec in recs_b:
                ix = np.asarray(rec['indices'], int)
                sub_cal = feat_take(f_cal, ix)
                cands, _, _ = fit_candidates(f_src, sub_cal, base_reg, seed=rec['seed'], include_extended=False)
                j_ap = _ap_map(src_packs, cands['Controlled_J']['weights'], panel)
                cw = np.zeros(len(f_cal['ids']), float); cw[ix] = 1.0
                d_ap = _ap_map(cal_packs, cw, panel)
                ok = all(np.isfinite(list(d_ap.values())))
                if ok:
                    direct_ok_count += 1
                else:
                    d_ap = _ap_map(src_packs, cands['Unweighted']['weights'], panel)
                by_m['DirectCal'].append(bank_utility(d_ap, target_ap, task)[0]['Gap'])
                by_m['Controlled_J'].append(bank_utility(j_ap, target_ap, task)[0]['Gap'])
                for a in cfg['blend_alphas']:
                    bl = {m: (a * d_ap[m] + (1.0 - a) * j_ap[m]) if ok else j_ap[m] for m in models}
                    by_m[f'CalSourceBlend_a{a:.2f}'].append(bank_utility(bl, target_ap, task)[0]['Gap'])
                _, shr_ap, _ = cal_residual_shrinkage(cal_packs, d_ap, j_ap, ix, f_cal['groups'][ix], panel, rec['seed'])
                by_m['CalResidualShrinkage'].append(bank_utility(shr_ap, target_ap, task)[0]['Gap'])
            for mname, vals in by_m.items():
                arr = np.asarray(vals, float)
                alpha_rows.append({'case': case, 'budget': Bb, 'method': mname,
                                   'DirectCal_avail_rate': float(direct_ok_count / len(recs_b)),
                                   'Gap_mean': float(arr.mean()), 'Gap_SD': float(arr.std(ddof=1)) if len(arr) > 1 else 0.0})

    write_csv(out_dir / 'ABLATION_1_STABILITY_AND_SENSITIVITY.csv', stability_rows)
    write_csv(out_dir / 'ABLATION_2_COMPOSITION_STEPS.csv', comp_rows)
    write_csv(out_dir / 'SENSITIVITY_3_FEATURE_MODE.csv', fmode_rows)
    write_csv(out_dir / 'SENSITIVITY_4_BLEND_ALPHA_AND_BUDGET.csv', alpha_rows)
    write_json(out_dir / 'SUMMARY.json', {
        'run_dir': str(out_dir), 'base_run': cfg['base_run'],
        'tables': ['ABLATION_1_STABILITY_AND_SENSITIVITY.csv', 'ABLATION_2_COMPOSITION_STEPS.csv',
                   'SENSITIVITY_3_FEATURE_MODE.csv', 'SENSITIVITY_4_BLEND_ALPHA_AND_BUDGET.csv'],
    })
    print('DONE:', out_dir, flush=True)


if __name__ == '__main__':
    main()
