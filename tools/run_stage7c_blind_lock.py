"""Priority 2: Pre-Eval Blind Lock & Post-Reveal Deployment Audit for Unseen Target Domains (Stage 7C).

Mode 'lock'   (run BEFORE infer-eval): Locks all estimator settings, thresholds, budgets, fallback rates,
              and proxy AP predictions (Unweighted, DirectCal, CalSourceBlend, Controlled_M, Controlled_J,
              CalResShr_M, CalResidualShrinkage, CalResShr_Adaptive with exact G/(G+c0)) into
              PRE_EVAL_BLIND_LOCK.json + PRE_EVAL_BLIND_LOCK_SEAL.json (SHA-256) with eval_accessed=False.
Mode 'reveal' (run AFTER evaluate): Verifies lock SHA-256 unchanged, reveals Eval AP, and writes
              BLIND_DEPLOYMENT_REPORT.csv & BLIND_DEPLOYMENT_PAIRED.csv reporting n_groups, n_images,
              n_boxes, fallback_rate, Gap, Regret, and paired contrasts.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.io import read, write_csv, write_json, sha
from paper1.artifacts import load_pack
from paper1.fitting import load_frozen_design
from paper1.designs import load_designs
from paper1.features import build as build_features, take as feat_take
from paper1.metrics import weighted_ap, bank_utility
from paper1.strategies import cal_residual_shrinkage_adaptive
from paper1.statistics import paired_t_interval


def _ap_map(packs, weights, panel):
    out = {}
    for m, p in packs.items():
        r = weighted_ap(p, weights, area='all', panel=panel)
        out[m] = float(r['ap']) if r.get('evaluable') else np.nan
    return out


def do_lock(run_dir: Path):
    if (run_dir / 'cache/PACK_EVAL_INDEX.json').exists():
        raise RuntimeError('Refusing to create blind lock after Eval packs already exist!')
    conf = read(run_dir / 'protocol.json')['contract']['config']
    reg_name = conf['primary_regime']
    cal_corr_kw = {k: v for k, v in conf.get('cal_correction', {}).items()
                   if k in {'draws', 'minimum_groups', 'minimum_valid_draws', 'common_shift_shrinkage'}}

    locked = {
        'run_dir': str(run_dir),
        'protocol_sha': read(run_dir / 'protocol.json')['contract_sha'],
        'eval_accessed_before_lock': False,
        'locked_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'adaptive_c0': 25.0,
        'adaptive_max_ceiling': 1.0,
        'cases': {},
    }

    for case in conf['cases']:
        panel = conf['cases'][case]['panel']
        ds_cal = read(run_dir / 'datasets' / case / 'Cal.json.gz')
        idx_cal = read(run_dir / 'cache/PACK_CAL_INDEX.json')[case]
        cal_packs = {m: load_pack(run_dir / p) for m, p in idx_cal.items()}
        f_cal = build_features(ds_cal, conf['feature_schema'], panel, conf['feature_mode'])
        n_cal = len(ds_cal['images'])
        recs_all = load_designs(run_dir, case)['records']
        case_out = {}

        for B in conf['budgets']:
            recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == int(B)]
            b_list = []
            for rec in recs:
                ix = np.asarray(rec['indices'], int)
                sub_c = feat_take(f_cal, ix)
                frozen, c_f, prox = load_frozen_design(run_dir, case, reg_name, rec)
                wcal = np.bincount(ix, minlength=n_cal).astype(float)
                direct = _ap_map(cal_packs, wcal, panel)
                d_ok = all(np.isfinite(list(direct.values())))
                if d_ok:
                    _, adp_j, d_adp = cal_residual_shrinkage_adaptive(
                        cal_packs, direct, prox['Controlled_J'], ix, sub_c['groups'],
                        panel, rec['seed'], c0=25.0, max_ceiling=1.0, **cal_corr_kw)
                    _, adp_m, _ = cal_residual_shrinkage_adaptive(
                        cal_packs, direct, prox['Controlled_M'], ix, sub_c['groups'],
                        panel, rec['seed'], c0=25.0, max_ceiling=1.0, **cal_corr_kw)
                else:
                    adp_j, adp_m = prox['Controlled_J'], prox['Controlled_M']
                    d_adp = {'status': 'skipped_direct_unevaluable', 'correction_evaluable': False}
                methods = {
                    'Unweighted': prox['Unweighted'],
                    'DirectCal': prox['DirectCal'],
                    'CalSourceBlend': prox['CalSourceBlend'],
                    'Controlled_M': prox['Controlled_M'],
                    'Controlled_J': prox['Controlled_J'],
                    'CalResShr_M': prox['CalResShr_M'],
                    'CalResidualShrinkage': prox['CalResidualShrinkage'],
                    'CalResShr_M_Adaptive': adp_m,
                    'CalResShr_J_Adaptive': adp_j,
                }
                b_list.append({
                    'rep': int(rec['rep']),
                    'n_cal_images': int(len(ix)),
                    'n_cal_groups': int(len(np.unique(sub_c['groups']))),
                    'n_cal_boxes': int(np.sum(sub_c['gt'])),
                    'J_fallback': c_f['Controlled_J'].get('fallback', 'none'),
                    'DirectCal_evaluable': bool(d_ok),
                    'adapt_evaluable': bool(d_adp.get('correction_evaluable', False)),
                    'methods': methods,
                })
            case_out[str(B)] = b_list
        locked['cases'][case] = case_out

    lock_path = run_dir / 'PRE_EVAL_BLIND_LOCK.json'
    write_json(lock_path, locked)
    lock_sha = sha(lock_path)
    write_json(run_dir / 'PRE_EVAL_BLIND_LOCK_SEAL.json', {
        'locked_at': locked['locked_at'], 'lock_sha256': lock_sha, 'eval_accessed_before_lock': False,
    })
    print(f'[Stage 7C Blind Lock] SEALED {lock_path} sha={lock_sha[:16]} BEFORE infer-eval.', flush=True)


def do_reveal(run_dir: Path):
    lock_path = run_dir / 'PRE_EVAL_BLIND_LOCK.json'
    seal = read(run_dir / 'PRE_EVAL_BLIND_LOCK_SEAL.json')
    if sha(lock_path) != seal['lock_sha256']:
        raise RuntimeError('PRE_EVAL_BLIND_LOCK.json SHA mismatch! Refusing blind reveal.')
    locked = read(lock_path)
    conf = read(run_dir / 'protocol.json')['contract']['config']
    report_rows = []
    paired_rows = []

    for case, by_b in locked['cases'].items():
        panel = conf['cases'][case]['panel']
        ds_ev = read(run_dir / 'datasets' / case / 'Eval.json.gz')
        idx_ev = read(run_dir / 'cache/PACK_EVAL_INDEX.json')[case]
        ev_packs = {m: load_pack(run_dir / p) for m, p in idx_ev.items()}
        target_ap = _ap_map(ev_packs, np.ones(len(ds_ev['images']), float), panel)
        models = sorted(target_ap)
        task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
        n_ev_groups = len({im['group_id'] for im in ds_ev['images']})
        n_ev_images = len(ds_ev['images'])
        n_ev_boxes = len(ds_ev['annotations'])

        for B_str, entries in by_b.items():
            B = int(B_str)
            methods = sorted(entries[0]['methods'])
            gaps = {m: [] for m in methods}; regs = {m: [] for m in methods}
            for e in entries:
                for m in methods:
                    u, _ = bank_utility(e['methods'][m], target_ap, task)
                    gaps[m].append(u['Gap']); regs[m].append(u['Regret'])
            j_fb_rate = float(np.mean([e['J_fallback'] != 'none' for e in entries]))
            dc_avail = float(np.mean([e['DirectCal_evaluable'] for e in entries]))
            mean_c_grps = float(np.mean([e['n_cal_groups'] for e in entries]))
            mean_c_boxes = float(np.mean([e['n_cal_boxes'] for e in entries]))

            for m in methods:
                report_rows.append({
                    'case': case, 'budget': B, 'method': m, 'n_designs': len(entries),
                    'mean_cal_groups': mean_c_grps, 'cal_images': B, 'mean_cal_boxes': mean_c_boxes,
                    'eval_groups': n_ev_groups, 'eval_images': n_ev_images, 'eval_boxes': n_ev_boxes,
                    'J_fallback_rate': j_fb_rate, 'DirectCal_avail_rate': dc_avail,
                    'Gap_mean': float(np.mean(gaps[m])), 'Gap_SD': float(np.std(gaps[m], ddof=1)),
                    'Regret_mean': float(np.mean(regs[m])),
                    'blind_lock_sha256': seal['lock_sha256'][:16],
                })
            for a, b in [('Controlled_J', 'Controlled_M'), ('CalResidualShrinkage', 'CalResShr_M'),
                         ('CalResidualShrinkage', 'DirectCal'), ('CalResShr_J_Adaptive', 'CalResShr_M_Adaptive'),
                         ('CalResShr_J_Adaptive', 'DirectCal'), ('CalResShr_J_Adaptive', 'CalResidualShrinkage'),
                         ('CalResShr_J_Adaptive', 'CalSourceBlend')]:
                d = np.asarray(gaps[a]) - np.asarray(gaps[b])
                pt = paired_t_interval(d)
                paired_rows.append({
                    'case': case, 'budget': B, 'contrast': f'{a} - {b}', 'metric': 'Gap',
                    'n_designs': len(d), 'point_difference': float(d.mean()),
                    'ci_lo': float(pt['lower']), 'ci_hi': float(pt['upper']), 'p_two_sided': float(pt['p_two_sided']),
                })

    write_csv(run_dir / 'BLIND_DEPLOYMENT_REPORT.csv', report_rows)
    write_csv(run_dir / 'BLIND_DEPLOYMENT_PAIRED.csv', paired_rows)
    print(f'[Stage 7C Blind Reveal] Wrote BLIND_DEPLOYMENT_REPORT.csv ({len(report_rows)} rows).', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['lock', 'reveal'])
    ap.add_argument('--run-dir', required=True)
    args = ap.parse_args()
    rdir = Path(args.run_dir)
    if not rdir.is_absolute():
        rdir = ROOT / rdir
    if args.mode == 'lock':
        do_lock(rdir)
    else:
        do_reveal(rdir)


if __name__ == '__main__':
    main()
