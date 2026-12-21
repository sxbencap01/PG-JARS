"""Deep diagnostic suite on cached matched packs (zero re-inference):

1. Support overlap per (density x scale) cell: Source & Cal effective GT count, unique groups,
   positive groups, weighted Source group ESS, flagging target-supported but source-scarce cells,
   plus profiling the top influential Source groups from GROUP_INFLUENCE_ANALYSIS.
2. Within-cell detection behavior: for supported cells & fixed detectors, compare recall, FP/image,
   and precision at IoU=0.50 between Source and Eval to see where relative detector rankings shift.
   (Stratified metrics are diagnostic only; overall AP is always recomputed from all predictions.)
3. Detailed per-class and per-size (small / medium / large) AP & GT breakdown comparing
   Source (Unweighted / Controlled_M / Controlled_J) vs Eval.
"""
from __future__ import annotations
from pathlib import Path
import csv
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.io import read, write_csv
from paper1.features import build as build_features, take as feat_take
from paper1.designs import load_designs
from paper1.artifacts import load_pack
from paper1.metrics import weighted_ap, group_ess
from paper1.strategies import fit_candidates


def _cell_ess(weights, cell_gt, groups):
    """Group ESS of weighted GT mass inside a single cell."""
    mass = np.asarray(weights, float) * np.asarray(cell_gt, float)
    if mass.sum() <= 0:
        return 0.0
    return float(group_ess(mass, groups)['group_ESS'])


def _within_cell_behavior(pack, img_mask, panel):
    """IoU=0.50 recall, precision, and FP/img restricted to images in `img_mask` (diagnostic only)."""
    mask = np.asarray(img_mask, bool)
    n_img = int(mask.sum())
    if n_img == 0:
        return {'n_img': 0, 'gt': 0, 'tp50': 0, 'fp50': 0, 'recall50': np.nan, 'precision50': np.nan, 'fp_per_img': np.nan}
    gt_tot = tp_tot = fp_tot = 0.0
    for cid in panel:
        base = f'all__c{int(cid)}_'
        if base + 'gt' not in pack:
            continue
        gt_tot += float(pack[base + 'gt'][mask].sum())
        im_ix = pack[base + 'image']
        if len(im_ix):
            sel = mask[im_ix]
            if sel.any():
                tp_tot += float(pack[base + 'tp'][0, sel].sum())
                fp_tot += float(pack[base + 'fp'][0, sel].sum())
    rec = tp_tot / gt_tot if gt_tot > 0 else np.nan
    prec = tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) > 0 else np.nan
    return {'n_img': n_img, 'gt': int(gt_tot), 'tp50': int(tp_tot), 'fp50': int(fp_tot),
            'recall50': float(rec), 'precision50': float(prec), 'fp_per_img': float(fp_tot / n_img)}


def main():
    base_run = ROOT / 'runs/pretrained_smoke_20261201_215634'
    base_conf = read(ROOT / 'configs/paper1_pretrained.json')
    out_dir = ROOT / 'runs' / ('deep_diagnostics_' + time.strftime('%Y%m%d_%H%M%S'))
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs_smoke/LATEST_DEEP_DIAG_RUN.txt').write_text(out_dir.name, encoding='utf-8')

    overlap_rows = []
    infl_profile_rows = []
    cell_behav_rows = []
    per_class_rows = []
    per_size_rows = []

    for case in ('coco_exdark', 'coco_voc2007'):
        panel = base_conf['cases'][case]['panel']
        cnames = base_conf['cases'][case].get('class_names', {})
        datasets = {r: read(base_run / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
        index = {r: read(base_run / f'cache/PACK_{r.upper()}_INDEX.json')[case] for r in ('Source', 'Cal', 'Eval')}
        src_packs = {m: load_pack(base_run / p) for m, p in index['Source'].items()}
        ev_packs = {m: load_pack(base_run / p) for m, p in index['Eval'].items()}
        models = sorted(src_packs)

        f_src = build_features(datasets['Source'], base_conf['feature_schema'], panel, base_conf['feature_mode'])
        f_cal = build_features(datasets['Cal'], base_conf['feature_schema'], panel, base_conf['feature_mode'])
        f_ev = build_features(datasets['Eval'], base_conf['feature_schema'], panel, base_conf['feature_mode'])
        recs = [r for r in load_designs(base_run, case)['records'] if r['sampling'] == 'image' and int(r['budget']) == 256]
        rec0 = recs[0]
        cal0 = feat_take(f_cal, np.asarray(rec0['indices'], int))
        reg = base_conf['regimes']['R_sensitivity']
        cands, _, _ = fit_candidates(f_src, cal0, reg, seed=rec0['seed'], include_extended=False)
        w_unw = np.ones(len(f_src['ids']))
        w_m = cands['Controlled_M']['weights']
        w_j = cands['Controlled_J']['weights']

        # 1. Support overlap per (density x scale) joint cell
        B_src = f_src['blocks']['GT_joint']
        B_cal = cal0['blocks']['GT_joint']
        n_cells = B_src.shape[1]
        n_scale = f_src['blocks']['GT_S'].shape[1]
        for j in range(n_cells):
            d_bin, s_bin = divmod(j, n_scale)
            sg = B_src[:, j]; cg = B_cal[:, j]
            s_gt = int(sg.sum()); c_gt = int(cg.sum())
            if s_gt == 0 and c_gt == 0:
                continue
            s_pos_g = int(len(np.unique(f_src['groups'][sg > 0]))) if (sg > 0).any() else 0
            c_pos_g = int(len(np.unique(cal0['groups'][cg > 0]))) if (cg > 0).any() else 0
            ess_j = _cell_ess(w_j, sg, f_src['groups'])
            ess_m = _cell_ess(w_m, sg, f_src['groups'])
            scarce = bool(c_gt >= 10 and (s_pos_g <= 2 or ess_j <= 2.5))
            overlap_rows.append({
                'case': case, 'cell_idx': j, 'density_bin': d_bin, 'scale_bin': s_bin,
                'Source_GT': s_gt, 'Source_pos_groups': s_pos_g,
                'Cal256_GT': c_gt, 'Cal256_pos_groups': c_pos_g,
                'Source_weighted_ESS_M': round(ess_m, 3), 'Source_weighted_ESS_J': round(ess_j, 3),
                'target_supported_source_scarce': scarce,
            })

        # Profile top-3 influential groups from existing GROUP_INFLUENCE_ANALYSIS.csv
        infl_csv = base_run / 'tables' / case / 'GROUP_INFLUENCE_ANALYSIS.csv'
        if infl_csv.exists():
            with infl_csv.open(encoding='utf-8-sig') as f:
                top_infl = list(csv.DictReader(f))[:3]
            for row in top_infl:
                gid = row['dropped_group']
                gmask = (f_src['groups'] == gid)
                gt_in_g = int(f_src['gt'][gmask].sum())
                cls_counts = f_src['blocks']['GT_class'][gmask].sum(axis=0)
                top_cls = [f"{cnames.get(str(panel[i]), panel[i])}:{int(cls_counts[i])}" for i in range(len(panel)) if cls_counts[i] > 0]
                infl_profile_rows.append({
                    'case': case, 'dropped_group': gid, 'abs_influence_AP': float(row['abs_influence']),
                    'group_weight_mass_J': float(row['group_weight_mass_J']),
                    'n_images': int(gmask.sum()), 'n_GT': gt_in_g,
                    'classes_in_group': ';'.join(top_cls[:6]),
                })

        # 2. Within-cell detection behavior (density bins with >= 20 images in both Source & Eval)
        src_d = f_src['blocks']['image_N'].argmax(axis=1)
        ev_d = f_ev['blocks']['image_N'].argmax(axis=1)
        for d_bin in range(f_src['blocks']['image_N'].shape[1]):
            sm = (src_d == d_bin); em = (ev_d == d_bin)
            if sm.sum() < 20 or em.sum() < 20:
                continue
            for mid in models:
                sb = _within_cell_behavior(src_packs[mid], sm, panel)
                eb = _within_cell_behavior(ev_packs[mid], em, panel)
                cell_behav_rows.append({
                    'case': case, 'density_bin': d_bin, 'model': mid,
                    'Source_n_img': sb['n_img'], 'Source_recall50': round(sb['recall50'], 4),
                    'Source_prec50': round(sb['precision50'], 4), 'Source_FP_per_img': round(sb['fp_per_img'], 3),
                    'Eval_n_img': eb['n_img'], 'Eval_recall50': round(eb['recall50'], 4),
                    'Eval_prec50': round(eb['precision50'], 4), 'Eval_FP_per_img': round(eb['fp_per_img'], 3),
                    'note': 'diagnostic_only_overall_AP_recomputed_globally',
                })

        # 3a. Detailed per-class AP breakdown (Source Unw/M/J vs Eval)
        w_ev = np.ones(len(datasets['Eval']['images']))
        for mid in models:
            r_unw = weighted_ap(src_packs[mid], w_unw, area='all', panel=panel)
            r_m = weighted_ap(src_packs[mid], w_m, area='all', panel=panel)
            r_j = weighted_ap(src_packs[mid], w_j, area='all', panel=panel)
            r_ev = weighted_ap(ev_packs[mid], w_ev, area='all', panel=panel)
            for cid in panel:
                cname = cnames.get(str(cid), str(cid))
                ev_gt = int(ev_packs[mid][f'all__c{int(cid)}_gt'].sum())
                src_gt = int(src_packs[mid][f'all__c{int(cid)}_gt'].sum())
                per_class_rows.append({
                    'case': case, 'model': mid, 'class_id': cid, 'class_name': cname,
                    'Source_GT': src_gt, 'Eval_GT': ev_gt,
                    'Source_Unw_AP': round(float(r_unw['per_class'].get(str(cid), r_unw['per_class'].get(int(cid), np.nan))), 2),
                    'Source_M_AP': round(float(r_m['per_class'].get(str(cid), r_m['per_class'].get(int(cid), np.nan))), 2),
                    'Source_J_AP': round(float(r_j['per_class'].get(str(cid), r_j['per_class'].get(int(cid), np.nan))), 2),
                    'Eval_AP': round(float(r_ev['per_class'].get(str(cid), r_ev['per_class'].get(int(cid), np.nan))), 2),
                })

        # 3b. Detailed per-size (discover all area strata stored in the pack) AP breakdown
        sample_pack = next(iter(src_packs.values()))
        areas = sorted({k.split('__c')[0] for k in sample_pack.keys() if '__c' in k},
                       key=lambda a: (0 if a == 'all' else 1, a))
        for area in areas:
            for mid in models:
                ru = weighted_ap(src_packs[mid], w_unw, area=area, panel=panel)
                rm = weighted_ap(src_packs[mid], w_m, area=area, panel=panel)
                rj = weighted_ap(src_packs[mid], w_j, area=area, panel=panel)
                re = weighted_ap(ev_packs[mid], w_ev, area=area, panel=panel)
                per_size_rows.append({
                    'case': case, 'area': area, 'model': mid,
                    'Source_Unw_AP': round(float(ru['ap']), 2) if ru['evaluable'] else np.nan,
                    'Source_M_AP': round(float(rm['ap']), 2) if rm['evaluable'] else np.nan,
                    'Source_J_AP': round(float(rj['ap']), 2) if rj['evaluable'] else np.nan,
                    'Eval_AP': round(float(re['ap']), 2) if re['evaluable'] else np.nan,
                })

    write_csv(out_dir / 'SUPPORT_OVERLAP_DENSITY_SCALE.csv', overlap_rows)
    write_csv(out_dir / 'TOP_INFLUENTIAL_GROUPS_PROFILE.csv', infl_profile_rows)
    write_csv(out_dir / 'WITHIN_CELL_DETECTION_BEHAVIOR.csv', cell_behav_rows)
    write_csv(out_dir / 'PER_CLASS_DETAILED_AP.csv', per_class_rows)
    write_csv(out_dir / 'PER_SIZE_DETAILED_AP.csv', per_size_rows)
    print('DEEP_DIAG_DONE:', out_dir, flush=True)


if __name__ == '__main__':
    main()
