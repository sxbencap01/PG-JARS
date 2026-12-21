"""Pure-CPU All-Stages Per-Class & Per-Scale GT & AP Breakdown Audit (Zero GPU Inference).

Reuses existing cached `.npz` matched packs, frozen design weights, and dataset JSONs across ALL
completed experimental stages (Stage 1C Aerial, Stage 2 Multi-Domain, Stage 3 Unseen 6 Families,
Stage 4 COCO->VisDrone, Stage 6 COCO Zero-Shift Control, Stage 7C BDD Day->Night & Clear->Adverse,
and Stage 7D Instance Segmentation Mask AP) to produce four publication-grade breakdown tables:
  1. GT_CLASS_SCALE_DISTRIBUTION.csv    (Source/Cal/Eval exact GT counts & shares per class x scale)
  2. PER_CLASS_AP_AND_GAP.csv           (Per-class AP, Gap, Regret, paired J-M & CalResShr-DirectCal)
  3. PER_SCALE_AP_AND_GAP.csv           (Per-scale: native S/M/L + 7 input pixel bins, ESS, Gap, J-M)
  4. CLASS_X_SCALE_CROSS_BREAKDOWN.csv  (Class x native S/M/L cross-table: GT counts, Target AP, Gaps)
"""
from __future__ import annotations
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
from paper1.strategies import cal_residual_shrinkage
from paper1.statistics import paired_t_interval

NATIVE_SCALES = ['native_small', 'native_medium', 'native_large']
INPUT_SCALES = ['input_0_8', 'input_8_16', 'input_16_24', 'input_24_32', 'input_32_64', 'input_64_96', 'input_96_inf']
ALL_SCALES = ['all'] + NATIVE_SCALES + INPUT_SCALES

STANDARD_RUNS = [
    ('Stage1C_aerial', 'runs/stage1_aerial_uavdt_20261203_221601', ['aerial_uavdt'], 256),
    ('Stage2_multidomain', 'runs/stage2_multidomain_12m_20261203_221600', ['coco_exdark', 'coco_voc2007', 'coco_bdd'], 256),
    ('Stage4_coco_visdrone', 'runs/stage4_coco_visdrone_12m_20261205_075752', ['coco_visdrone'], 256),
    ('Stage6_coco_control', 'runs/stage6_coco_control_12m_20261205_150604', ['coco_control'], 256),
    ('Stage7C_bdd_blind', 'runs/stage7c_bdd_shifts_12m_20261206_100200', ['bdd_day_to_night', 'bdd_clear_to_adverse'], 256),
]


def _ap_map(packs: dict, weights: np.ndarray, panel: list[int], area: str = 'all') -> dict[str, float]:
    out = {}
    for m, p in packs.items():
        r = weighted_ap(p, weights, area=area, panel=panel)
        out[m] = float(r['ap']) if r.get('evaluable') else np.nan
    return out


def _paired(a: list[float], b: list[float]) -> tuple[float, float, int]:
    d = np.asarray(a, float) - np.asarray(b, float)
    v = d[np.isfinite(d)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, int(len(v)))
    pt = paired_t_interval(v)
    return float(v.mean()), float(pt['p_two_sided']), int(len(v))


def _gt_sum(pack: dict, area: str, cid: int) -> float:
    k = f'{area}__c{int(cid)}_gt'
    return float(np.sum(pack[k])) if k in pack else 0.0


def _gt_vec(pack: dict, area: str, panel: list[int]) -> np.ndarray:
    n = len(pack['image_ids'])
    acc = np.zeros(n, float)
    for cid in panel:
        k = f'{area}__c{int(cid)}_gt'
        if k in pack:
            acc += np.asarray(pack[k], float)
    return acc


def _cat_names(ds: dict) -> dict[int, str]:
    return {int(c['id']): str(c.get('name', f'c{c["id"]}')) for c in ds.get('categories', [])}


def _safe_gap(pred: dict[str, float], target: dict[str, float], task: list[dict]) -> float:
    if not (all(np.isfinite(list(pred.values()))) and all(np.isfinite(list(target.values())))):
        return np.nan
    return float(bank_utility(pred, target, task)[0]['Gap'])


def _process_standard_case(stage_tag: str, run_dir: Path, case: str, budget: int,
                           dist_rows: list, cls_rows: list, scale_rows: list, cross_rows: list,
                           max_designs: int = 20):
    print(f'[Audit] {stage_tag} / {case} (B={budget})...', flush=True)
    proto = read(run_dir / 'protocol.json')
    conf = proto['contract']['config']
    panel = [int(c) for c in conf['cases'][case]['panel']]
    reg_name = conf['primary_regime']

    datasets = {r: read(run_dir / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
    names = _cat_names(datasets['Eval']) or _cat_names(datasets['Source'])
    packs = {}
    for r in ('Source', 'Cal', 'Eval'):
        idx = read(run_dir / f'cache/PACK_{r.upper()}_INDEX.json')[case]
        packs[r] = {m: load_pack(run_dir / p) for m, p in idx.items()}
    models = sorted(packs['Source'])
    ref_m = models[0]
    task = [{'id': f'{stage_tag}_{case}', 'type': 'complete_bank', 'candidates': models}]

    n_src = len(datasets['Source']['images'])
    n_cal = len(datasets['Cal']['images'])
    n_ev = len(datasets['Eval']['images'])
    w_src_unw = np.ones(n_src, float)
    w_ev_unw = np.ones(n_ev, float)

    # 1. Exact GT distribution across Source / Cal / Eval x class x scale
    totals_role_area = {}
    for role in ('Source', 'Cal', 'Eval'):
        pk0 = packs[role][ref_m]
        for area in ALL_SCALES:
            tot = sum(_gt_sum(pk0, area, cid) for cid in panel)
            totals_role_area[(role, area)] = max(tot, 1.0)
    tot_all_role = {r: totals_role_area[(r, 'all')] for r in ('Source', 'Cal', 'Eval')}

    for area in ALL_SCALES:
        for cid in panel:
            cnts = {r: _gt_sum(packs[r][ref_m], area, cid) for r in ('Source', 'Cal', 'Eval')}
            sh_src = cnts['Source'] / tot_all_role['Source']
            sh_cal = cnts['Cal'] / tot_all_role['Cal']
            sh_ev = cnts['Eval'] / tot_all_role['Eval']
            dist_rows.append({
                'stage': stage_tag, 'case': case, 'scale_bucket': area,
                'class_id': cid, 'class_name': names.get(cid, f'c{cid}'),
                'Source_GT': int(round(cnts['Source'])), 'Cal_GT': int(round(cnts['Cal'])), 'Eval_GT': int(round(cnts['Eval'])),
                'Source_share_of_all': sh_src, 'Cal_share_of_all': sh_cal, 'Eval_share_of_all': sh_ev,
                'Eval_to_Source_share_ratio': (sh_ev / sh_src) if sh_src > 1e-12 else np.nan,
            })

    # Load frozen designs (image sampling, target budget; fallback to largest available budget if needed)
    recs_all = load_designs(run_dir, case)['records']
    recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == int(budget)]
    if not recs:
        avail_b = sorted({int(r['budget']) for r in recs_all if r['sampling'] == 'image'})
        budget = avail_b[-1]
        recs = [r for r in recs_all if r['sampling'] == 'image' and int(r['budget']) == budget]
    recs = recs[:max_designs]

    f_src = build_features(datasets['Source'], conf['feature_schema'], panel, conf['feature_mode'])
    f_cal = build_features(datasets['Cal'], conf['feature_schema'], panel, conf['feature_mode'])

    frozen_list = []
    for rec in recs:
        _, c_f, _ = load_frozen_design(run_dir, case, reg_name, rec)
        ix = np.asarray(rec['indices'], int)
        sub_c = feat_take(f_cal, ix)
        wcal = np.bincount(ix, minlength=n_cal).astype(float)
        frozen_list.append((rec, ix, sub_c, wcal, c_f['Controlled_M']['weights'], c_f['Controlled_J']['weights']))

    # 2. Per-Class AP & Gap Breakdown (area='all', single-class panel=[cid])
    for cid in panel:
        t_cls = _ap_map(packs['Eval'], w_ev_unw, [cid], area='all')
        u_cls = _ap_map(packs['Source'], w_src_unw, [cid], area='all')
        g_unw = _safe_gap(u_cls, t_cls, task)
        g_m, g_j, g_dc, g_sm, g_sj = [], [], [], [], []
        dc_ok_cnt = 0
        for rec, ix, sub_c, wcal, wm, wj in frozen_list:
            pm = _ap_map(packs['Source'], wm, [cid], area='all')
            pj = _ap_map(packs['Source'], wj, [cid], area='all')
            dc = _ap_map(packs['Cal'], wcal, [cid], area='all')
            d_ok = all(np.isfinite(list(dc.values())))
            if d_ok:
                dc_ok_cnt += 1
                _, sm, _ = cal_residual_shrinkage(packs['Cal'], dc, pm, ix, sub_c['groups'], [cid], rec['seed'], draws=32, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75, area='all')
                _, sj, _ = cal_residual_shrinkage(packs['Cal'], dc, pj, ix, sub_c['groups'], [cid], rec['seed'], draws=32, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75, area='all')
            else:
                sm, sj = pm, pj
            g_m.append(_safe_gap(pm, t_cls, task))
            g_j.append(_safe_gap(pj, t_cls, task))
            g_dc.append(_safe_gap(dc, t_cls, task) if d_ok else np.nan)
            g_sm.append(_safe_gap(sm, t_cls, task))
            g_sj.append(_safe_gap(sj, t_cls, task))
        jm_d, jm_p, _ = _paired(g_j, g_m)
        sjm_d, sjm_p, _ = _paired(g_sj, g_sm)
        sjdc_d, sjdc_p, _ = _paired(g_sj, g_dc)
        cls_rows.append({
            'stage': stage_tag, 'case': case, 'budget': budget, 'n_models': len(models), 'n_designs': len(frozen_list),
            'class_id': cid, 'class_name': names.get(cid, f'c{cid}'),
            'Source_GT': int(round(_gt_sum(packs['Source'][ref_m], 'all', cid))),
            'Cal_GT': int(round(_gt_sum(packs['Cal'][ref_m], 'all', cid))),
            'Eval_GT': int(round(_gt_sum(packs['Eval'][ref_m], 'all', cid))),
            'Target_AP_mean': float(np.nanmean(list(t_cls.values()))),
            'Target_AP_std': float(np.nanstd(list(t_cls.values()))),
            'DirectCal_avail_rate': dc_ok_cnt / max(len(frozen_list), 1),
            'Unweighted_Gap': g_unw,
            'Controlled_M_Gap': float(np.nanmean(g_m)),
            'Controlled_J_Gap': float(np.nanmean(g_j)),
            'DirectCal_Gap': float(np.nanmean(g_dc)) if np.isfinite(g_dc).any() else np.nan,
            'CalResShr_M_Gap': float(np.nanmean(g_sm)),
            'CalResShr_J_Gap': float(np.nanmean(g_sj)),
            'J_minus_M_Gap': jm_d, 'J_minus_M_p': jm_p,
            'CalResShr_J_minus_M_Gap': sjm_d, 'CalResShr_J_minus_M_p': sjm_p,
            'CalResShr_J_minus_DirectCal_Gap': sjdc_d, 'CalResShr_J_minus_DirectCal_p': sjdc_p,
        })

    # 3. Per-Scale AP & Gap Breakdown (all + native S/M/L + 7 fine-grained input pixel scales)
    for area in ALL_SCALES:
        t_sc = _ap_map(packs['Eval'], w_ev_unw, panel, area=area)
        u_sc = _ap_map(packs['Source'], w_src_unw, panel, area=area)
        g_unw = _safe_gap(u_sc, t_sc, task)
        sc_gt_src = _gt_vec(packs['Source'][ref_m], area, panel)
        sc_gt_cal = _gt_vec(packs['Cal'][ref_m], area, panel)
        sc_gt_ev = _gt_vec(packs['Eval'][ref_m], area, panel)
        ess_unw = group_ess(w_src_unw * sc_gt_src, f_src['groups'])['group_ESS'] if sc_gt_src.sum() > 0 else 0.0

        g_m, g_j, g_dc, g_sm, g_sj = [], [], [], [], []
        ess_m_l, ess_j_l = [], []
        dc_ok_cnt = 0
        run_shr = area in (['all'] + NATIVE_SCALES)
        for rec, ix, sub_c, wcal, wm, wj in frozen_list:
            if sc_gt_src.sum() > 0:
                ess_m_l.append(group_ess(wm * sc_gt_src, f_src['groups'])['group_ESS'])
                ess_j_l.append(group_ess(wj * sc_gt_src, f_src['groups'])['group_ESS'])
            pm = _ap_map(packs['Source'], wm, panel, area=area)
            pj = _ap_map(packs['Source'], wj, panel, area=area)
            dc = _ap_map(packs['Cal'], wcal, panel, area=area)
            d_ok = all(np.isfinite(list(dc.values())))
            if d_ok:
                dc_ok_cnt += 1
            if run_shr and d_ok:
                _, sm, _ = cal_residual_shrinkage(packs['Cal'], dc, pm, ix, sub_c['groups'], panel, rec['seed'], draws=32, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75, area=area)
                _, sj, _ = cal_residual_shrinkage(packs['Cal'], dc, pj, ix, sub_c['groups'], panel, rec['seed'], draws=32, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75, area=area)
            else:
                sm, sj = pm, pj
            g_m.append(_safe_gap(pm, t_sc, task))
            g_j.append(_safe_gap(pj, t_sc, task))
            g_dc.append(_safe_gap(dc, t_sc, task) if d_ok else np.nan)
            g_sm.append(_safe_gap(sm, t_sc, task))
            g_sj.append(_safe_gap(sj, t_sc, task))

        jm_d, jm_p, _ = _paired(g_j, g_m)
        sjm_d, sjm_p, _ = _paired(g_sj, g_sm)
        sh_src = float(sc_gt_src.sum()) / tot_all_role['Source']
        sh_ev = float(sc_gt_ev.sum()) / tot_all_role['Eval']
        scale_rows.append({
            'stage': stage_tag, 'case': case, 'budget': budget, 'n_models': len(models), 'n_designs': len(frozen_list),
            'scale_bucket': area,
            'Source_GT': int(round(sc_gt_src.sum())), 'Cal_GT': int(round(sc_gt_cal.sum())), 'Eval_GT': int(round(sc_gt_ev.sum())),
            'Source_share': sh_src, 'Eval_share': sh_ev,
            'Eval_to_Source_share_ratio': (sh_ev / sh_src) if sh_src > 1e-12 else np.nan,
            'Target_AP_mean': float(np.nanmean(list(t_sc.values()))),
            'scale_GT_gESS_Unw': float(ess_unw),
            'scale_GT_gESS_M': float(np.mean(ess_m_l)) if ess_m_l else 0.0,
            'scale_GT_gESS_J': float(np.mean(ess_j_l)) if ess_j_l else 0.0,
            'DirectCal_avail_rate': dc_ok_cnt / max(len(frozen_list), 1),
            'Unweighted_Gap': g_unw,
            'Controlled_M_Gap': float(np.nanmean(g_m)) if np.isfinite(g_m).any() else np.nan,
            'Controlled_J_Gap': float(np.nanmean(g_j)) if np.isfinite(g_j).any() else np.nan,
            'DirectCal_Gap': float(np.nanmean(g_dc)) if np.isfinite(g_dc).any() else np.nan,
            'CalResShr_M_Gap': float(np.nanmean(g_sm)) if (run_shr and np.isfinite(g_sm).any()) else np.nan,
            'CalResShr_J_Gap': float(np.nanmean(g_sj)) if (run_shr and np.isfinite(g_sj).any()) else np.nan,
            'J_minus_M_Gap': jm_d, 'J_minus_M_p': jm_p,
            'CalResShr_J_minus_M_Gap': sjm_d if run_shr else np.nan, 'CalResShr_J_minus_M_p': sjm_p if run_shr else np.nan,
        })

    # 4. Class x Native Scale (small / medium / large) Cross-Tabulation
    for cid in panel:
        for area in NATIVE_SCALES:
            s_gt = _gt_sum(packs['Source'][ref_m], area, cid)
            c_gt = _gt_sum(packs['Cal'][ref_m], area, cid)
            e_gt = _gt_sum(packs['Eval'][ref_m], area, cid)
            t_cs = _ap_map(packs['Eval'], w_ev_unw, [cid], area=area)
            u_cs = _ap_map(packs['Source'], w_src_unw, [cid], area=area)
            g_unw = _safe_gap(u_cs, t_cs, task)
            g_m, g_j, g_dc = [], [], []
            if all(np.isfinite(list(t_cs.values()))):
                for rec, ix, sub_c, wcal, wm, wj in frozen_list:
                    g_m.append(_safe_gap(_ap_map(packs['Source'], wm, [cid], area=area), t_cs, task))
                    g_j.append(_safe_gap(_ap_map(packs['Source'], wj, [cid], area=area), t_cs, task))
                    g_dc.append(_safe_gap(_ap_map(packs['Cal'], wcal, [cid], area=area), t_cs, task))
            jm_d, jm_p, _ = _paired(g_j, g_m)
            cross_rows.append({
                'stage': stage_tag, 'case': case, 'budget': budget,
                'class_id': cid, 'class_name': names.get(cid, f'c{cid}'), 'native_scale': area,
                'Source_GT': int(round(s_gt)), 'Cal_GT': int(round(c_gt)), 'Eval_GT': int(round(e_gt)),
                'Target_evaluable': bool(all(np.isfinite(list(t_cs.values())))),
                'Target_AP_mean': float(np.nanmean(list(t_cs.values()))) if np.isfinite(list(t_cs.values())).any() else np.nan,
                'Unweighted_Gap': g_unw,
                'Controlled_M_Gap': float(np.nanmean(g_m)) if (g_m and np.isfinite(g_m).any()) else np.nan,
                'Controlled_J_Gap': float(np.nanmean(g_j)) if (g_j and np.isfinite(g_j).any()) else np.nan,
                'DirectCal_Gap': float(np.nanmean(g_dc)) if (g_dc and np.isfinite(g_dc).any()) else np.nan,
                'J_minus_M_Gap': jm_d, 'J_minus_M_p': jm_p,
            })


def _process_stage3_unseen(s2_dir: Path, s3_dir: Path, cls_rows: list, scale_rows: list, max_designs: int = 20):
    print('[Audit] Stage3_unseen_6m (coco_exdark, coco_voc2007)...', flush=True)
    conf = read(s2_dir / 'protocol.json')['contract']['config']
    reg_name = conf['primary_regime']
    for case in ('coco_exdark', 'coco_voc2007'):
        panel = [int(c) for c in conf['cases'][case]['panel']]
        datasets = {r: read(s2_dir / 'datasets' / case / f'{r}.json.gz') for r in ('Source', 'Cal', 'Eval')}
        names = _cat_names(datasets['Eval'])
        packs = {}
        for r in ('Source', 'Cal', 'Eval'):
            pdir = s3_dir / 'matched_unseen' / case / r
            if not pdir.is_dir():
                pdir = s3_dir / 'matched_unseen' / case
            packs[r] = {p.stem: load_pack(p) for p in sorted((s3_dir / 'matched_unseen' / case / r).glob('*.npz'))}
        if not packs['Source']:
            continue
        models = sorted(packs['Source'])
        ref_m = models[0]
        task = [{'id': f'Stage3_{case}', 'type': 'complete_bank', 'candidates': models}]
        n_src, n_cal, n_ev = len(datasets['Source']['images']), len(datasets['Cal']['images']), len(datasets['Eval']['images'])
        w_src_unw, w_ev_unw = np.ones(n_src, float), np.ones(n_ev, float)
        f_src = build_features(datasets['Source'], conf['feature_schema'], panel, conf['feature_mode'])
        f_cal = build_features(datasets['Cal'], conf['feature_schema'], panel, conf['feature_mode'])
        recs = [r for r in load_designs(s2_dir, case)['records'] if r['sampling'] == 'image' and int(r['budget']) == 256][:max_designs]
        frozen_list = []
        for rec in recs:
            _, c_f, _ = load_frozen_design(s2_dir, case, reg_name, rec)
            ix = np.asarray(rec['indices'], int)
            frozen_list.append((rec, ix, feat_take(f_cal, ix), np.bincount(ix, minlength=n_cal).astype(float), c_f['Controlled_M']['weights'], c_f['Controlled_J']['weights']))

        for cid in panel:
            t_cls = _ap_map(packs['Eval'], w_ev_unw, [cid], 'all')
            g_unw = _safe_gap(_ap_map(packs['Source'], w_src_unw, [cid], 'all'), t_cls, task)
            g_m, g_j, g_dc, g_sm, g_sj = [], [], [], [], []
            dc_ok = 0
            for rec, ix, sub_c, wcal, wm, wj in frozen_list:
                pm, pj, dc = _ap_map(packs['Source'], wm, [cid], 'all'), _ap_map(packs['Source'], wj, [cid], 'all'), _ap_map(packs['Cal'], wcal, [cid], 'all')
                ok = all(np.isfinite(list(dc.values())))
                if ok:
                    dc_ok += 1
                    _, sm, _ = cal_residual_shrinkage(packs['Cal'], dc, pm, ix, sub_c['groups'], [cid], rec['seed'], draws=32, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75)
                    _, sj, _ = cal_residual_shrinkage(packs['Cal'], dc, pj, ix, sub_c['groups'], [cid], rec['seed'], draws=32, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75)
                else:
                    sm, sj = pm, pj
                g_m.append(_safe_gap(pm, t_cls, task)); g_j.append(_safe_gap(pj, t_cls, task))
                g_dc.append(_safe_gap(dc, t_cls, task) if ok else np.nan)
                g_sm.append(_safe_gap(sm, t_cls, task)); g_sj.append(_safe_gap(sj, t_cls, task))
            jm_d, jm_p, _ = _paired(g_j, g_m); sjm_d, sjm_p, _ = _paired(g_sj, g_sm); sjdc_d, sjdc_p, _ = _paired(g_sj, g_dc)
            cls_rows.append({
                'stage': 'Stage3_unseen_6m', 'case': case, 'budget': 256, 'n_models': len(models), 'n_designs': len(frozen_list),
                'class_id': cid, 'class_name': names.get(cid, f'c{cid}'),
                'Source_GT': int(round(_gt_sum(packs['Source'][ref_m], 'all', cid))),
                'Cal_GT': int(round(_gt_sum(packs['Cal'][ref_m], 'all', cid))),
                'Eval_GT': int(round(_gt_sum(packs['Eval'][ref_m], 'all', cid))),
                'Target_AP_mean': float(np.nanmean(list(t_cls.values()))),
                'Target_AP_std': float(np.nanstd(list(t_cls.values()))),
                'DirectCal_avail_rate': dc_ok / max(len(frozen_list), 1),
                'Unweighted_Gap': g_unw, 'Controlled_M_Gap': float(np.nanmean(g_m)), 'Controlled_J_Gap': float(np.nanmean(g_j)),
                'DirectCal_Gap': float(np.nanmean(g_dc)) if np.isfinite(g_dc).any() else np.nan,
                'CalResShr_M_Gap': float(np.nanmean(g_sm)), 'CalResShr_J_Gap': float(np.nanmean(g_sj)),
                'J_minus_M_Gap': jm_d, 'J_minus_M_p': jm_p,
                'CalResShr_J_minus_M_Gap': sjm_d, 'CalResShr_J_minus_M_p': sjm_p,
                'CalResShr_J_minus_DirectCal_Gap': sjdc_d, 'CalResShr_J_minus_DirectCal_p': sjdc_p,
            })

        tot_src = max(float(_gt_vec(packs['Source'][ref_m], 'all', panel).sum()), 1.0)
        tot_ev = max(float(_gt_vec(packs['Eval'][ref_m], 'all', panel).sum()), 1.0)
        for area in ['all'] + NATIVE_SCALES:
            t_sc = _ap_map(packs['Eval'], w_ev_unw, panel, area)
            g_unw = _safe_gap(_ap_map(packs['Source'], w_src_unw, panel, area), t_sc, task)
            sc_s, sc_c, sc_e = _gt_vec(packs['Source'][ref_m], area, panel), _gt_vec(packs['Cal'][ref_m], area, panel), _gt_vec(packs['Eval'][ref_m], area, panel)
            g_m, g_j, g_dc, g_sm, g_sj = [], [], [], [], []
            dc_ok = 0
            for rec, ix, sub_c, wcal, wm, wj in frozen_list:
                pm, pj, dc = _ap_map(packs['Source'], wm, panel, area), _ap_map(packs['Source'], wj, panel, area), _ap_map(packs['Cal'], wcal, panel, area)
                ok = all(np.isfinite(list(dc.values())))
                if ok:
                    dc_ok += 1
                    _, sm, _ = cal_residual_shrinkage(packs['Cal'], dc, pm, ix, sub_c['groups'], panel, rec['seed'], draws=32, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75, area=area)
                    _, sj, _ = cal_residual_shrinkage(packs['Cal'], dc, pj, ix, sub_c['groups'], panel, rec['seed'], draws=32, minimum_groups=20, minimum_valid_draws=10, max_shrinkage=0.75, area=area)
                else:
                    sm, sj = pm, pj
                g_m.append(_safe_gap(pm, t_sc, task)); g_j.append(_safe_gap(pj, t_sc, task))
                g_dc.append(_safe_gap(dc, t_sc, task) if ok else np.nan)
                g_sm.append(_safe_gap(sm, t_sc, task)); g_sj.append(_safe_gap(sj, t_sc, task))
            jm_d, jm_p, _ = _paired(g_j, g_m); sjm_d, sjm_p, _ = _paired(g_sj, g_sm)
            scale_rows.append({
                'stage': 'Stage3_unseen_6m', 'case': case, 'budget': 256, 'n_models': len(models), 'n_designs': len(frozen_list),
                'scale_bucket': area,
                'Source_GT': int(round(sc_s.sum())), 'Cal_GT': int(round(sc_c.sum())), 'Eval_GT': int(round(sc_e.sum())),
                'Source_share': float(sc_s.sum()) / tot_src, 'Eval_share': float(sc_e.sum()) / tot_ev,
                'Eval_to_Source_share_ratio': (float(sc_e.sum()) / tot_ev) / max(float(sc_s.sum()) / tot_src, 1e-12),
                'Target_AP_mean': float(np.nanmean(list(t_sc.values()))),
                'scale_GT_gESS_Unw': float(group_ess(w_src_unw * sc_s, f_src['groups'])['group_ESS']) if sc_s.sum() > 0 else 0.0,
                'scale_GT_gESS_M': np.nan, 'scale_GT_gESS_J': np.nan,
                'DirectCal_avail_rate': dc_ok / max(len(frozen_list), 1),
                'Unweighted_Gap': g_unw, 'Controlled_M_Gap': float(np.nanmean(g_m)), 'Controlled_J_Gap': float(np.nanmean(g_j)),
                'DirectCal_Gap': float(np.nanmean(g_dc)) if np.isfinite(g_dc).any() else np.nan,
                'CalResShr_M_Gap': float(np.nanmean(g_sm)), 'CalResShr_J_Gap': float(np.nanmean(g_sj)),
                'J_minus_M_Gap': jm_d, 'J_minus_M_p': jm_p,
                'CalResShr_J_minus_M_Gap': sjm_d, 'CalResShr_J_minus_M_p': sjm_p,
            })


def _process_stage7d_seg(s7d_dir: Path, cls_rows: list):
    print('[Audit] Stage7D_instance_seg (Mask AP per class)...', flush=True)
    packs = {r: {p.stem: load_pack(p) for p in sorted((s7d_dir / 'seg_packs' / r).glob('*.npz'))} for r in ('Source', 'Cal', 'Eval')}
    if not packs['Source']:
        return
    models = sorted(packs['Source'])
    ref_m = models[0]
    cids = sorted({int(k.split('__c')[1].split('_')[0]) for k in packs['Eval'][ref_m] if k.startswith('all__c') and k.endswith('_gt')})
    coco_names = {1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 6: 'bus', 9: 'boat',
                  17: 'cat', 18: 'dog', 44: 'bottle', 47: 'cup', 62: 'chair', 67: 'dining table'}
    task = [{'id': 'Stage7D_MaskAP', 'type': 'complete_bank', 'candidates': models}]
    w_src = np.ones(len(packs['Source'][ref_m]['image_ids']), float)
    w_cal = np.ones(len(packs['Cal'][ref_m]['image_ids']), float)
    w_ev = np.ones(len(packs['Eval'][ref_m]['image_ids']), float)
    for cid in cids:
        t_c = _ap_map(packs['Eval'], w_ev, [cid], 'all')
        u_c = _ap_map(packs['Source'], w_src, [cid], 'all')
        d_c = _ap_map(packs['Cal'], w_cal, [cid], 'all')
        cls_rows.append({
            'stage': 'Stage7D_instance_seg', 'case': 'coco_mask_shift_12cls', 'budget': len(w_cal),
            'n_models': len(models), 'n_designs': 1, 'class_id': cid, 'class_name': coco_names.get(cid, f'c{cid}'),
            'Source_GT': int(round(_gt_sum(packs['Source'][ref_m], 'all', cid))),
            'Cal_GT': int(round(_gt_sum(packs['Cal'][ref_m], 'all', cid))),
            'Eval_GT': int(round(_gt_sum(packs['Eval'][ref_m], 'all', cid))),
            'Target_AP_mean': float(np.nanmean(list(t_c.values()))),
            'Target_AP_std': float(np.nanstd(list(t_c.values()))),
            'DirectCal_avail_rate': 1.0 if all(np.isfinite(list(d_c.values()))) else 0.0,
            'Unweighted_Gap': _safe_gap(u_c, t_c, task),
            'Controlled_M_Gap': np.nan, 'Controlled_J_Gap': np.nan,
            'DirectCal_Gap': _safe_gap(d_c, t_c, task),
            'CalResShr_M_Gap': np.nan, 'CalResShr_J_Gap': np.nan,
            'J_minus_M_Gap': np.nan, 'J_minus_M_p': np.nan,
            'CalResShr_J_minus_M_Gap': np.nan, 'CalResShr_J_minus_M_p': np.nan,
            'CalResShr_J_minus_DirectCal_Gap': np.nan, 'CalResShr_J_minus_DirectCal_p': np.nan,
        })


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--max-designs', type=int, default=20)
    args = ap.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    run_id = args.run_id or f'stage7_gt_class_scale_audit_{ts}'
    out_dir = ROOT / 'runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    dist_rows, cls_rows, scale_rows, cross_rows = [], [], [], []
    t0 = time.time()
    for stage_tag, rel_run, cases, budget in STANDARD_RUNS:
        rdir = ROOT / rel_run
        if not rdir.is_dir():
            print(f'[Audit] Skipping missing {rel_run}', flush=True)
            continue
        for case in cases:
            _process_standard_case(stage_tag, rdir, case, budget, dist_rows, cls_rows, scale_rows, cross_rows, max_designs=args.max_designs)

    s2_dir = ROOT / 'runs/stage2_multidomain_12m_20261203_221600'
    s3_dir = ROOT / 'runs/stage3_blind_test_20261205_075752'
    if s2_dir.is_dir() and s3_dir.is_dir():
        _process_stage3_unseen(s2_dir, s3_dir, cls_rows, scale_rows, max_designs=args.max_designs)

    s7d_dir = ROOT / 'runs/stage7d_instance_seg_20261206_100200'
    if s7d_dir.is_dir():
        _process_stage7d_seg(s7d_dir, cls_rows)

    write_csv(out_dir / 'GT_CLASS_SCALE_DISTRIBUTION.csv', dist_rows)
    write_csv(out_dir / 'PER_CLASS_AP_AND_GAP.csv', cls_rows)
    write_csv(out_dir / 'PER_SCALE_AP_AND_GAP.csv', scale_rows)
    write_csv(out_dir / 'CLASS_X_SCALE_CROSS_BREAKDOWN.csv', cross_rows)
    write_json(out_dir / 'AUDIT_SUMMARY.json', {
        'run_id': run_id, 'completed': True, 'elapsed_sec': round(time.time() - t0, 1),
        'n_dist_rows': len(dist_rows), 'n_class_rows': len(cls_rows),
        'n_scale_rows': len(scale_rows), 'n_cross_rows': len(cross_rows),
    })
    print(f'[Audit] ALL COMPLETE in {time.time() - t0:.1f}s -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
