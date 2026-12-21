"""Stage 3 True Out-of-Family Unseen Detector Blind Generalization Test (Priority 3).

Protocol (strictly zero refitting, prediction locked before Eval AP reveal):
1. Loads Stage 2's frozen datasets, designs, and FROZEN image weights (Unweighted, Controlled_M, Controlled_J, Entropy_J)
   without re-fitting weights, bins, constraints, or fallback rules.
2. Runs FP32 inference & COCO matching ONLY on the newly registered unseen detector families across Stage 2 domains.
3. Computes predicted APs for the new detectors using Stage 2's frozen weights and locks all `new_vs_old` pairwise
   gap predictions into `LOCKED_NEW_VS_OLD_PREDICTIONS.json` with a SHA-256 seal BEFORE reading Eval AP.
4. Only after locking, reveals Eval AP for the unseen detectors and reports `new_vs_old` Gap MAE, rank-flip rate,
   bank-expansion selection Regret, and paired statistical comparisons (Controlled_J vs Controlled_M / Unweighted,
   CalResidualShrinkage vs CalResShr_M / DirectCal).
"""
from __future__ import annotations
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.io import read, write_csv, write_json, sha, identity, save_npz
from paper1.inference import infer_raw, raw_to_predictions
from paper1.evaluation import match
from paper1.artifacts import load_pack
from paper1.fitting import load_frozen_design
from paper1.designs import load_designs, get_design
from paper1.features import build as build_features, take as feat_take
from paper1.metrics import weighted_ap
from paper1.strategies import cal_residual_shrinkage
from paper1.statistics import paired_t_interval


def _ap(pack, weights, panel):
    res = weighted_ap(pack, weights, area='all', panel=panel)
    return float(res['ap']) if res.get('evaluable') else np.nan


def _infer_and_match_unseen(stage2_run: Path, out_dir: Path, stage2_conf: dict, unseen_specs: list, case: str, role: str):
    ds = read(stage2_run / 'datasets' / case / f'{role}.json.gz')
    manifest = read(stage2_run / 'integrity/IMAGE_MANIFEST.json')
    content_sha = manifest[case][role]
    case_cfg = stage2_conf['cases'][case]
    panel = case_cfg['panel']
    mapping = case_cfg['source_map'] if role == 'Source' else case_cfg['target_prediction_map']
    inf_conf = stage2_conf['inference']
    scale_edges = tuple(stage2_conf['feature_schema']['scale_edges'])
    paths = read(ROOT / 'configs/paths.json')
    packs = {}
    for spec in unseen_specs:
        mid = spec['id']
        pack_path = out_dir / 'matched_unseen' / case / role / f'{mid}.npz'
        if pack_path.exists():
            packs[mid] = load_pack(pack_path)
            continue
        raw, _ = infer_raw(out_dir, ds, spec, paths, inf_conf, content_sha, f'stage3_{case}_{role}')
        preds = raw_to_predictions(raw, mapping, panel)
        pack = match(ds, preds, max_det=inf_conf['max_det'], score_floor=inf_conf['score_floor'],
                     ignore_mode=inf_conf['ignore_mode'], input_size=spec['input_size'],
                     scale_edges=scale_edges, architecture=spec['architecture'])
        save_npz(pack_path, **pack)
        packs[mid] = load_pack(pack_path)
    return ds, packs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage2-run', required=True, help='Path to completed Stage 2 run dir (relative to ROOT or abs)')
    ap.add_argument('--unseen-models', default='configs/models_unseen_stage3.json')
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--budgets', default='64,256')
    args = ap.parse_args()

    stage2_run = Path(args.stage2_run)
    if not stage2_run.is_absolute():
        stage2_run = ROOT / stage2_run
    stage2_proto = read(stage2_run / 'protocol.json')
    stage2_conf = stage2_proto.get('contract', {}).get('config', stage2_proto.get('config'))
    unseen_specs = read(ROOT / args.unseen_models)['coco']
    if not unseen_specs:
        raise RuntimeError('No unseen models registered for Stage 3')

    ts = time.strftime('%Y%m%d_%H%M%S')
    run_id = args.run_id or f'stage3_blind_test_{ts}'
    out_dir = ROOT / 'runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    budgets = [int(x) for x in args.budgets.split(',') if x.strip()]
    regime_name = stage2_conf['primary_regime']
    cases = list(stage2_conf['cases'])
    cal_corr_kw = {k: v for k, v in stage2_conf.get('cal_correction', {}).items()
                   if k in {'draws', 'minimum_groups', 'minimum_valid_draws', 'common_shift_shrinkage', 'max_shrinkage'}}

    # ------------------------------------------------------------- PHASE A: Predict & LOCK before reading Eval
    locked_predictions = {
        'stage2_run': str(stage2_run),
        'stage2_protocol_sha': read(stage2_run / 'protocol.json')['contract_sha'],
        'unseen_models': [{'id': s['id'], 'architecture': s['architecture'], 'input_size': s['input_size'],
                           'weights_sha256': s['weights_sha256']} for s in unseen_specs],
        'eval_accessed_before_lock': False,
        'predictions': {},
    }

    unseen_cal_packs_by_case = {}
    old_cal_packs_by_case = {}
    old_models_by_case = {}

    for case in cases:
        print(f'[Stage 3 Phase A] Inferring unseen models on {case} (Source & Cal only; Eval untouched)...', flush=True)
        panel = stage2_conf['cases'][case]['panel']
        _, unseen_src = _infer_and_match_unseen(stage2_run, out_dir, stage2_conf, unseen_specs, case, 'Source')
        ds_cal, unseen_cal = _infer_and_match_unseen(stage2_run, out_dir, stage2_conf, unseen_specs, case, 'Cal')
        unseen_cal_packs_by_case[case] = unseen_cal

        idx_cal = read(stage2_run / 'cache/PACK_CAL_INDEX.json')[case]
        old_cal = {m: load_pack(stage2_run / p) for m, p in idx_cal.items()}
        old_cal_packs_by_case[case] = old_cal
        old_models = sorted(old_cal)
        old_models_by_case[case] = old_models
        combined_cal = {**old_cal, **unseen_cal}

        f_cal = build_features(ds_cal, stage2_conf['feature_schema'], panel, stage2_conf['feature_mode'])
        n_cal_pool = len(ds_cal['images'])
        recs_all = load_designs(stage2_run, case)['records']
        case_preds = {}

        for B in budgets:
            recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == B]
            if not recs:
                continue
            b_preds = []
            for rec in recs:
                rep = int(rec['rep'])
                ix = np.asarray(rec['indices'], int)
                sub_cal = feat_take(f_cal, ix)
                wcal = np.bincount(ix, minlength=n_cal_pool).astype(float)
                # Load Stage 2 FROZEN weights and old-model frozen proxy APs
                _, c_frozen, proxy_old = load_frozen_design(stage2_run, case, regime_name, rec)
                pred_entry = {'rep': rep, 'cal_sha': rec['cal_sha'], 'methods': {}}
                # 1. Pure frozen-weight transfer (zero refit!)
                for mname in ('Unweighted', 'Controlled_M', 'Controlled_J', 'Entropy_J'):
                    if mname not in c_frozen:
                        continue
                    w_frozen = c_frozen[mname]['weights']
                    ap_new = {s['id']: _ap(unseen_src[s['id']], w_frozen, panel) for s in unseen_specs}
                    ap_old = {m: float(proxy_old[mname][m]) for m in old_models}
                    pred_entry['methods'][mname] = {**ap_old, **ap_new}
                # 2. DirectCal on same frozen Cal subset
                direct_all = {m: _ap(combined_cal[m], wcal, panel) for m in (old_models + [s['id'] for s in unseen_specs])}
                direct_ok = all(np.isfinite(list(direct_all.values())))
                pred_entry['methods']['DirectCal'] = direct_all if direct_ok else pred_entry['methods']['Unweighted']
                # 3. CalResidualShrinkage applied to frozen weights (Unw, M, J) on the expanded bank
                for base_name, out_name in [('Unweighted', 'CalResShr_Unw'),
                                            ('Controlled_M', 'CalResShr_M'),
                                            ('Controlled_J', 'CalResidualShrinkage')]:
                    base_ap = pred_entry['methods'][base_name]
                    if direct_ok:
                        _, shr_ap, _ = cal_residual_shrinkage(
                            combined_cal, direct_all, base_ap, ix, sub_cal['groups'], panel, rec['seed'], **cal_corr_kw)
                    else:
                        shr_ap = base_ap
                    pred_entry['methods'][out_name] = shr_ap
                b_preds.append(pred_entry)
            case_preds[str(B)] = b_preds
        locked_predictions['predictions'][case] = case_preds

    lock_path = out_dir / 'LOCKED_NEW_VS_OLD_PREDICTIONS.json'
    write_json(lock_path, locked_predictions)
    lock_sha = sha(lock_path)
    write_json(out_dir / 'LOCK_SEAL.json', {
        'locked_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'locked_predictions_sha256': lock_sha,
        'eval_revealed_before_lock': False,
    })
    print(f'[Stage 3 Phase A] LOCKED predictions sha={lock_sha[:16]} before touching Eval.', flush=True)

    # ------------------------------------------------------------- PHASE B: Reveal Eval AP & Score new_vs_old
    summary_rows = []
    pair_rows = []
    paired_test_rows = []
    unseen_ids = [s['id'] for s in unseen_specs]
    arch_of_unseen = {s['id']: s['architecture'] for s in unseen_specs}

    for case in cases:
        print(f'[Stage 3 Phase B] Revealing Eval AP for unseen families on {case}...', flush=True)
        panel = stage2_conf['cases'][case]['panel']
        ds_ev, unseen_ev = _infer_and_match_unseen(stage2_run, out_dir, stage2_conf, unseen_specs, case, 'Eval')
        idx_ev = read(stage2_run / 'cache/PACK_EVAL_INDEX.json')[case]
        old_ev = {m: load_pack(stage2_run / p) for m, p in idx_ev.items()}
        w_ev = np.ones(len(ds_ev['images']), float)
        target_old = {m: _ap(old_ev[m], w_ev, panel) for m in sorted(old_ev)}
        target_new = {m: _ap(unseen_ev[m], w_ev, panel) for m in unseen_ids}
        target_all = {**target_old, **target_new}
        old_models = old_models_by_case[case]

        for B_str, b_preds in locked_predictions['predictions'][case].items():
            B = int(B_str)
            methods = sorted(b_preds[0]['methods']) if b_preds else []
            rep_gaps_by_method = {m: [] for m in methods}
            rep_flips_by_method = {m: [] for m in methods}
            rep_regrets_by_method = {m: [] for m in methods}

            for mname in methods:
                by_family_gap = {s['architecture']: [] for s in unseen_specs}
                by_family_flip = {s['architecture']: [] for s in unseen_specs}
                for entry in b_preds:
                    ap = entry['methods'][mname]
                    g_rep = []; f_rep = []
                    for nm in unseen_ids:
                        for om in old_models:
                            if not (np.isfinite(ap.get(nm, np.nan)) and np.isfinite(ap.get(om, np.nan))
                                    and np.isfinite(target_new[nm]) and np.isfinite(target_old[om])):
                                continue
                            pdiff = ap[nm] - ap[om]
                            tdiff = target_new[nm] - target_old[om]
                            err = abs(pdiff - tdiff)
                            flp = float((pdiff > 0) != (tdiff > 0))
                            g_rep.append(err); f_rep.append(flp)
                            by_family_gap[arch_of_unseen[nm]].append(err)
                            by_family_flip[arch_of_unseen[nm]].append(flp)
                    # Expanded-bank selection regret: pick winner across old U new
                    valid_all = {k: v for k, v in ap.items() if np.isfinite(v) and np.isfinite(target_all.get(k, np.nan))}
                    if valid_all:
                        best_true = max(target_all[k] for k in valid_all)
                        chosen = max(valid_all, key=valid_all.get)
                        reg = float(max(0.0, best_true - target_all[chosen]))
                    else:
                        reg = np.nan
                    rep_gaps_by_method[mname].append(float(np.mean(g_rep)) if g_rep else np.nan)
                    rep_flips_by_method[mname].append(float(np.mean(f_rep)) if f_rep else np.nan)
                    rep_regrets_by_method[mname].append(reg)

                # Overall new_vs_old summary row
                g_arr = np.asarray(rep_gaps_by_method[mname], float)
                f_arr = np.asarray(rep_flips_by_method[mname], float)
                r_arr = np.asarray(rep_regrets_by_method[mname], float)
                summary_rows.append({
                    'case': case, 'budget': B, 'regime': regime_name, 'unseen_family': 'ALL_UNSEEN',
                    'method': mname, 'n_designs': len(b_preds), 'n_new_models': len(unseen_ids),
                    'n_old_models': len(old_models),
                    'new_vs_old_Gap_MAE': float(np.nanmean(g_arr)),
                    'new_vs_old_Gap_SD': float(np.nanstd(g_arr, ddof=1)) if len(g_arr) > 1 else 0.0,
                    'new_vs_old_rank_flip_rate': float(np.nanmean(f_arr)),
                    'expanded_bank_Regret': float(np.nanmean(r_arr)),
                    'locked_predictions_sha256': lock_sha[:16],
                })
                for fam, vals in by_family_gap.items():
                    if vals:
                        summary_rows.append({
                            'case': case, 'budget': B, 'regime': regime_name, 'unseen_family': fam,
                            'method': mname, 'n_designs': len(b_preds), 'n_new_models': sum(1 for s in unseen_specs if s['architecture'] == fam),
                            'n_old_models': len(old_models),
                            'new_vs_old_Gap_MAE': float(np.mean(vals)),
                            'new_vs_old_Gap_SD': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                            'new_vs_old_rank_flip_rate': float(np.mean(by_family_flip[fam])),
                            'expanded_bank_Regret': np.nan,
                            'locked_predictions_sha256': lock_sha[:16],
                        })

            # Paired tests across frozen designs on new_vs_old_Gap_MAE
            for a, b in [('Controlled_J', 'Controlled_M'), ('Controlled_J', 'Unweighted'),
                         ('CalResidualShrinkage', 'CalResShr_M'), ('CalResidualShrinkage', 'CalResShr_Unw'),
                         ('CalResidualShrinkage', 'DirectCal'), ('Controlled_J', 'DirectCal')]:
                if a not in rep_gaps_by_method or b not in rep_gaps_by_method:
                    continue
                da = np.asarray(rep_gaps_by_method[a], float)
                db = np.asarray(rep_gaps_by_method[b], float)
                diff = da - db
                if len(diff) >= 2 and np.isfinite(diff).all():
                    pt = paired_t_interval(diff)
                    paired_test_rows.append({
                        'case': case, 'budget': B, 'regime': regime_name, 'contrast': f'{a} - {b}',
                        'metric': 'new_vs_old_Gap_MAE', 'n_designs': len(diff),
                        'point_difference': float(diff.mean()),
                        'ci_lo': float(pt['lower']), 'ci_hi': float(pt['upper']),
                        'p_two_sided': float(pt['p_two_sided']),
                    })

            # Record rep-0 pair-level details for transparency
            if b_preds:
                for mname in ('Unweighted', 'Controlled_M', 'Controlled_J', 'CalResidualShrinkage', 'DirectCal'):
                    if mname not in b_preds[0]['methods']:
                        continue
                    ap0 = b_preds[0]['methods'][mname]
                    for nm in unseen_ids:
                        for om in old_models:
                            pair_rows.append({
                                'case': case, 'budget': B, 'method': mname, 'new_model': nm,
                                'new_family': arch_of_unseen[nm], 'old_model': om,
                                'proxy_diff': float(ap0[nm] - ap0[om]),
                                'target_diff': float(target_new[nm] - target_old[om]),
                                'abs_gap_error': float(abs((ap0[nm] - ap0[om]) - (target_new[nm] - target_old[om]))),
                                'rank_flipped': bool(((ap0[nm] - ap0[om]) > 0) != ((target_new[nm] - target_old[om]) > 0)),
                            })

    write_csv(out_dir / 'TRUE_UNSEEN_FAMILY_BLIND_TEST.csv', summary_rows)
    write_csv(out_dir / 'TRUE_UNSEEN_FAMILY_PAIRED_TESTS.csv', paired_test_rows)
    write_csv(out_dir / 'TRUE_UNSEEN_FAMILY_PAIR_DETAILS.csv', pair_rows)
    write_json(out_dir / 'STAGE3_SUMMARY.json', {
        'run_id': run_id, 'completed': True,
        'stage2_run': str(stage2_run), 'locked_predictions_sha256': lock_sha,
        'n_unseen_models': len(unseen_specs),
        'unseen_families': sorted({s['architecture'] for s in unseen_specs}),
        'paired_tests': paired_test_rows,
    })
    print(f'[Stage 3] ALL COMPLETE -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
