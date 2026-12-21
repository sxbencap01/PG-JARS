"""Stage 10B-1: Matched-Architecture Pretrained vs. From-Scratch Low-Light Study (#12)
and Complete 2x2 Factorial + Image-Disjoint Clean-Source vs. Dark-Target Study (#13).

Eliminates architecture confounding by comparing identical Ultralytics architectures
(YOLO11s, YOLOv10s [if official checkpoint available], RT-DETR-L across {480, 640, 800, 1280} px)
initialized with official COCO pretrained weights vs. random initialization (50 epochs on COCO TrainCore).

Outputs under `runs/stage10_tpami_revisions_20261220/`:
  - STAGE10B_MATCHED_ARCH_DARK_OVERALL.csv        (pure appearance L0..L3 AP retention, matched arch)
  - STAGE10B_MATCHED_ARCH_STRATUM_DRIFT.csv       (4-quadrant conditional invariance drift, matched arch)
  - STAGE10B_FACTORIAL_2X2_FIXED_GT.csv           (4 settings x 4 methods x L0..L3 with 95% CI, 500 fixed-GT)
  - STAGE10B_FACTORIAL_2X2_IMAGE_DISJOINT.csv     (4 settings x 4 methods x L0..L3 with 95% CI, 250 Src vs 250 Target)
"""
from __future__ import annotations

import gc
import sys
import time
import urllib.request
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

from paper1.features import build as build_features, take as feat_take
from paper1.io import read, write_csv
from paper1.metrics import weighted_ap
from paper1.statistics import paired_t_interval
from paper1.strategies import fit_candidates, pre_eval_composition_alignment_gate

import run_stage8_unified as s8

RUNS = ROOT / 'runs'
OUT = RUNS / 'stage10_tpami_revisions_20261220'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / '_tmp_cache'


def _ensure_official_yolov10s() -> Path | None:
    dst = ROOT / 'assets/pretrained_v141/official_yolov10s.pt'
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
    return None


def _build_matched_bank_specs() -> tuple[list[dict], list[dict], str]:
    scr_all = read(ROOT / 'configs/models_coco_from_scratch_12m.json')['coco']
    unseen = {sp['id']: sp for sp in read(ROOT / 'configs/models_unseen_stage3.json')['coco']}
    coco_80_ids = scr_all[0]['output_category_ids']

    y10_pre = _ensure_official_yolov10s()
    arch_weights_pre = {
        'YOLO11s': 'assets/pretrained_v141/official_yolo11s.pt',
        'RTDETR_L': 'assets/pretrained_v141/official_rtdetr-l.pt',
    }
    if y10_pre is not None:
        arch_weights_pre['YOLOv10s'] = 'assets/pretrained_v141/official_yolov10s.pt'

    pre_specs, scr_specs = [], []
    from paper1.io import sha as file_sha
    for sp in scr_all:
        arch = sp['architecture']
        if arch not in arch_weights_pre:
            continue
        scr_specs.append(deepcopy(sp))
        psp = deepcopy(sp)
        psp['id'] = sp['id'].replace('_s17_', '_pre_')
        psp['weights'] = arch_weights_pre[arch]
        psp['weights_sha256'] = file_sha(ROOT / psp['weights'])
        psp['status'] = 'matched_arch_official_pretrained'
        pre_specs.append(psp)

    label = f'{len(arch_weights_pre)}arch_{len(pre_specs)}m'
    print(f'[10B-1] Matched-architecture banks ready: {label} ({sorted(arch_weights_pre.keys())} x 4 resolutions)', flush=True)
    return pre_specs, scr_specs, label


def _gap_mae(ap_pred: dict[str, float], ap_true: dict[str, float], mids: list[str]) -> float:
    v = np.array([ap_pred[m] for m in mids], float)
    t = np.array([ap_true[m] for m in mids], float)
    if not (np.isfinite(v).all() and np.isfinite(t).all()):
        return float('nan')
    a, b = np.array(list(combinations(range(len(mids)), 2))).T
    return float(np.mean(np.abs((v[a] - v[b]) - (t[a] - t[b]))))


def _ap_map_subset(packs: dict, weights: np.ndarray, panel: list[int]) -> dict[str, float]:
    out = {}
    for m, p in packs.items():
        r = weighted_ap(p, weights, area='all', panel=panel)
        out[m] = float(r['ap']) if r.get('evaluable') else float('nan')
    return out


def _build_disjoint_split(sub_ds: dict, stratum_map: dict[int, str], seed: int = 20261220) -> tuple[np.ndarray, np.ndarray]:
    """Stratified 50/50 image-disjoint split (250 Clean Source vs 250 Target) preserving 4-quadrant balance."""
    rng = np.random.default_rng(seed)
    imgs = sorted(sub_ds['images'], key=lambda x: x['id'])
    src_ix, tgt_ix = [], []
    by_st: dict[str, list[int]] = {}
    for i, im in enumerate(imgs):
        st = stratum_map[int(im['id'])]
        by_st.setdefault(st, []).append(i)
    for st in sorted(by_st):
        arr = np.array(by_st[st], dtype=int)
        rng.shuffle(arr)
        half = len(arr) // 2
        src_ix.extend(arr[:half].tolist())
        tgt_ix.extend(arr[half:].tolist())
    return np.array(sorted(src_ix), dtype=int), np.array(sorted(tgt_ix), dtype=int)


def _subset_dataset(ds: dict, keep_indices: np.ndarray) -> dict:
    imgs_sorted = sorted(ds['images'], key=lambda x: x['id'])
    kept_imgs = [imgs_sorted[int(i)] for i in keep_indices]
    kept_ids = {int(im['id']) for im in kept_imgs}
    kept_anns = [a for a in ds['annotations'] if int(a['image_id']) in kept_ids]
    return {
        'images': kept_imgs,
        'annotations': kept_anns,
        'categories': ds['categories'],
    }


def _make_target_weights_for_exdark_comp(sub_f: dict, f_exdark_cal: dict, reg_cfg: dict, seed: int = 77) -> np.ndarray:
    """Compute realistic ExDark-like target weights on the target image subset to induce composition shift."""
    cands, _, _ = fit_candidates(sub_f, f_exdark_cal, reg_cfg, seed=seed, include_ess_ablation=False, include_extended=False)
    w = np.asarray(cands['Controlled_J']['weights'], float)
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones(len(sub_f['ids']), float)
    return w


def run_all():
    t0 = time.time()
    paths = read(ROOT / 'configs/paths.json')
    s2 = RUNS / 'stage2_multidomain_12m_20261203_221600'
    s2_conf = read(s2 / 'protocol.json')['contract']['config']
    case_cfg = s2_conf['cases']['coco_exdark']
    panel = case_cfg['panel']
    inf_conf = s2_conf['inference']
    scale_edges = tuple(s2_conf['feature_schema']['scale_edges'])
    reg_cfg = deepcopy(s2_conf['regimes'][s2_conf['primary_regime']])

    pre_specs, scr_specs, arch_tag = _build_matched_bank_specs()
    all_specs = pre_specs + scr_specs

    # Build deterministic 500-image COCO subset & L1..L3 dark images (exact Stage 8C protocol)
    sub_ds, stratum_map, override_maps = s8._build_stage8c_subset_and_images(CACHE, paths)
    imgs_500 = sorted(sub_ds['images'], key=lambda x: x['id'])
    n500 = len(imgs_500)
    f_500 = build_features(sub_ds, s2_conf['feature_schema'], panel, s2_conf['feature_mode'])
    sm_500, lg_500 = s8._per_image_scale_counts(sub_ds, panel)

    # Also load ExDark Cal pool for composition-shift target specification
    ds_ex_cal = read(s2 / 'datasets/coco_exdark/Cal.json.gz')
    f_ex_cal = build_features(ds_ex_cal, s2_conf['feature_schema'], panel, s2_conf['feature_mode'])

    # Step 1: GPU inference & matched packs on 500 images x 4 dark levels x matched banks
    print(f'[10B-1] Running GPU inference on {n500} images x 4 levels x {len(all_specs)} matched models...', flush=True)
    packs_by_lvl: dict[str, dict[str, dict]] = {}
    for lvl_name, _, _, _ in s8.DARK_LEVELS:
        omap = None if lvl_name == 'L0_Clean' else override_maps[lvl_name]
        raw_tag = f's10_matched_{lvl_name}'
        pack_tag = f's10_matched_pack_{lvl_name}'
        packs_by_lvl[lvl_name] = {}
        for sp in all_specs:
            packs_by_lvl[lvl_name][sp['id']] = s8._get_or_build_pack(
                CACHE, raw_tag, pack_tag, sub_ds, sp, paths, inf_conf,
                case_cfg['source_map'], panel, scale_edges, image_override_map=omap
            )

    banks = [
        (f'Matched_Pretrained ({arch_tag})', [sp['id'] for sp in pre_specs]),
        (f'Matched_FromScratch ({arch_tag})', [sp['id'] for sp in scr_specs]),
    ]

    # Step 2: Pure appearance vulnerability (L0..L3, TV=0) & 4-quadrant conditional invariance drift (#12)
    overall_rows = []
    drift_rows = []
    w_all = np.ones(n500, float)
    quads = ['LowN_Large', 'HighN_Large', 'LowN_Small', 'HighN_Small']
    quad_masks = {q: np.array([1.0 if stratum_map[int(im['id'])] == q else 0.0 for im in imgs_500], float) for q in quads}

    for bname, mids in banks:
        ap_l0 = _ap_map_subset({m: packs_by_lvl['L0_Clean'][m] for m in mids}, w_all, panel)
        mean_l0 = float(np.mean(list(ap_l0.values())))
        for lvl_name, gain, gamma, noise in s8.DARK_LEVELS:
            ap_l = _ap_map_subset({m: packs_by_lvl[lvl_name][m] for m in mids}, w_all, panel)
            mean_l = float(np.mean(list(ap_l.values())))
            overall_rows.append({
                'bank': bname, 'level': lvl_name, 'gain': gain, 'gamma': gamma, 'noise': noise,
                'n_models': len(mids), 'mean_AP': mean_l, 'retention_pct': 100.0 * mean_l / max(mean_l0, 1e-6),
                'gap_drift_vs_L0': _gap_mae(ap_l0, ap_l, mids),
            })

        # 4-quadrant L0 -> L3 conditional drift (evaluate on each quadrant's observed class panel, matching Stage 8C)
        for q in quads:
            wq = quad_masks[q]
            q_panel = s8._observed_panel_in_cal({m: packs_by_lvl['L0_Clean'][m] for m in mids}, wq, panel)
            ap_q0 = _ap_map_subset({m: packs_by_lvl['L0_Clean'][m] for m in mids}, wq, q_panel)
            ap_q3 = _ap_map_subset({m: packs_by_lvl['L3_ExtremeDark'][m] for m in mids}, wq, q_panel)
            m0 = float(np.nanmean(list(ap_q0.values())))
            m3 = float(np.nanmean(list(ap_q3.values())))
            drift_rows.append({
                'bank': bname, 'quadrant': q, 'n_images': int(wq.sum()), 'n_obs_classes': len(q_panel),
                'L0_mean_AP': m0, 'L3_mean_AP': m3,
                'rel_drop_pct': 100.0 * (m3 - m0) / max(m0, 1e-6),
                'cond_gap_drift_L0_L3': _gap_mae(ap_q0, ap_q3, mids),
            })
            print(f'  [10B-12] {bname:36s} {q:12s} (|C|={len(q_panel):2d}) L0={m0:5.2f} L3={m3:5.2f} drift={drift_rows[-1]["cond_gap_drift_L0_L3"]:.3f}', flush=True)

    write_csv(OUT / 'STAGE10B_MATCHED_ARCH_DARK_OVERALL.csv', overall_rows)
    write_csv(OUT / 'STAGE10B_MATCHED_ARCH_STRATUM_DRIFT.csv', drift_rows)

    # Step 3: Complete 2x2 Factorial (4 Settings x 4 Methods x L0..L3 with 20 repeated calibration draws -> mean & 95% CI)
    # Run BOTH (A) 500 Fixed-GT and (B) 250-Source vs 250-Target Image-Disjoint (#13)!
    src_ix, tgt_ix = _build_disjoint_split(sub_ds, stratum_map, seed=20261220)
    ds_src_250 = _subset_dataset(sub_ds, src_ix)
    ds_tgt_250 = _subset_dataset(sub_ds, tgt_ix)
    f_src_250 = build_features(ds_src_250, s2_conf['feature_schema'], panel, s2_conf['feature_mode'])
    f_tgt_250 = build_features(ds_tgt_250, s2_conf['feature_schema'], panel, s2_conf['feature_mode'])
    sm_src_250, lg_src_250 = s8._per_image_scale_counts(ds_src_250, panel)
    sm_tgt_250, lg_tgt_250 = s8._per_image_scale_counts(ds_tgt_250, panel)

    # Build 250-image disjoint Source & Target packs directly from cached 500-image raw .npz (filtered to kept image IDs!)
    from paper1.artifacts import load_pack as _load_pack
    from paper1.evaluation import match as _match_eval
    from paper1.inference import raw_to_predictions as _raw2pred
    from paper1.io import save_npz as _save_npz

    def _build_filtered_pack(raw_tag: str, pack_tag: str, sub_dataset: dict, sp: dict) -> dict:
        ppath = CACHE / 'packs' / pack_tag / f'{sp["id"]}.npz'
        if ppath.is_file():
            return _load_pack(ppath)
        raw_npz = CACHE / 'raw' / raw_tag / f'{sp["id"]}.npz'
        with np.load(raw_npz, allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
        preds_all = _raw2pred(raw, case_cfg['source_map'], panel)
        keep_ids = {int(im['id']) for im in sub_dataset['images']}
        preds = [d for d in preds_all if int(d['image_id']) in keep_ids]
        pk = _match_eval(
            sub_dataset, preds, max_det=inf_conf['max_det'], score_floor=inf_conf['score_floor'],
            ignore_mode=inf_conf['ignore_mode'], input_size=sp['input_size'],
            scale_edges=scale_edges, architecture=sp['architecture'],
        )
        _save_npz(ppath, **pk)
        return pk

    disj_src_packs = {sp['id']: _build_filtered_pack('s10_matched_L0_Clean', 's10_disj_src250', ds_src_250, sp) for sp in all_specs}
    disj_tgt_packs: dict[str, dict[str, dict]] = {}
    for lvl_name, _, _, _ in s8.DARK_LEVELS:
        disj_tgt_packs[lvl_name] = {
            sp['id']: _build_filtered_pack(f's10_matched_{lvl_name}', f's10_disj_tgt250_{lvl_name}', ds_tgt_250, sp)
            for sp in all_specs
        }

    # Build target composition weights (ExDark-like target composition) on 500 and 250-target
    w_excomp_500 = _make_target_weights_for_exdark_comp(f_500, f_ex_cal, reg_cfg, seed=101)
    w_excomp_250 = _make_target_weights_for_exdark_comp(f_tgt_250, f_ex_cal, reg_cfg, seed=102)
    p_excomp_500 = w_excomp_500 / w_excomp_500.sum()
    p_excomp_250 = w_excomp_250 / w_excomp_250.sum()

    def _run_factorial_suite(mode_name: str, src_f: dict, tgt_f: dict, src_packs_all: dict, tgt_packs_by_lvl: dict,
                             src_sm_tot: int, src_lg_tot: int, tgt_sm_arr: np.ndarray, tgt_lg_arr: np.ndarray,
                             w_tgt_comp: np.ndarray, p_tgt_comp: np.ndarray, n_reps: int = 20, B_cal: int = 128):
        n_src = len(src_f['ids'])
        n_tgt = len(tgt_f['ids'])
        w_src_unw = np.ones(n_src, float)
        w_tgt_unif = np.ones(n_tgt, float)
        rng = np.random.default_rng(20261220 if mode_name == 'fixed_gt' else 20261221)

        # Pre-draw calibration index sets for No-Comp-Shift (uniform) and Yes-Comp-Shift (ExDark-weighted resampling)
        cal_draws_nocomp = [rng.choice(n_tgt, size=min(B_cal, n_tgt), replace=False) for _ in range(n_reps)]
        cal_draws_comp = [rng.choice(n_tgt, size=B_cal, replace=True, p=p_tgt_comp) for _ in range(n_reps)]

        # Pre-solve Stage-1 M & J weights per draw (shared across all levels & banks!)
        fitted = {}
        for comp_flag, draws in ((False, cal_draws_nocomp), (True, cal_draws_comp)):
            flist = []
            for r_idx, ix in enumerate(draws):
                sub_cal = feat_take(tgt_f, ix)
                cands, _, _ = fit_candidates(src_f, sub_cal, reg_cfg, seed=300 + r_idx, include_ess_ablation=False, include_extended=False)
                flist.append((ix, cands['Controlled_M']['weights'], cands['Controlled_J']['weights'], cands['Controlled_J'].get('fallback') == 'none'))
            fitted[comp_flag] = flist

        rows = []
        # 4 Settings: (Setting label, comp_shift, dark_levels_to_run)
        settings = [
            ('S1_NoComp_NoDark', False, ['L0_Clean']),
            ('S2_YesComp_NoDark', True, ['L0_Clean']),
            ('S3_NoComp_YesDark', False, ['L1_MildDark', 'L2_SevereDark', 'L3_ExtremeDark']),
            ('S4_YesComp_YesDark', True, ['L1_MildDark', 'L2_SevereDark', 'L3_ExtremeDark']),
        ]
        for bname, mids in banks:
            sp_bank = {m: src_packs_all[m] for m in mids}
            ap_unw = _ap_map_subset(sp_bank, w_src_unw, panel)
            # Precompute ap_m and ap_j per (comp_flag, rep)
            src_ap_cache = {}
            for comp_flag in (False, True):
                src_ap_cache[comp_flag] = [
                    (_ap_map_subset(sp_bank, wm, panel), _ap_map_subset(sp_bank, wj, panel), j_ok)
                    for _, wm, wj, j_ok in fitted[comp_flag]
                ]

            for s_label, comp_flag, lvls in settings:
                w_eval = w_tgt_comp if comp_flag else w_tgt_unif
                for lvl_name in lvls:
                    tp_bank = {m: tgt_packs_by_lvl[lvl_name][m] for m in mids}
                    ap_eval = _ap_map_subset(tp_bank, w_eval, panel)
                    gaps = {'Unweighted': [], 'Controlled_M': [], 'Controlled_J': [], 'Gated_J': []}
                    gate_fire = []
                    for r_idx, (ix, _, _, j_ok) in enumerate(fitted[comp_flag]):
                        ap_m, ap_j, _ = src_ap_cache[comp_flag][r_idx]
                        wcal = np.bincount(ix, minlength=n_tgt).astype(float)
                        obs_p = s8._observed_panel_in_cal(tp_bank, wcal, panel)
                        ap_cal_obs = _ap_map_subset(tp_bank, wcal, obs_p)
                        ap_j_obs = _ap_map_subset(sp_bank, fitted[comp_flag][r_idx][2], obs_p)
                        ap_u_obs = _ap_map_subset(sp_bank, w_src_unw, obs_p)
                        cal_sm = int(tgt_sm_arr[ix].sum())
                        cal_lg = int(tgt_lg_arr[ix].sum())
                        use_j, _gdiag = pre_eval_composition_alignment_gate(
                            j_feasible=j_ok,
                            source_small_count=src_sm_tot, source_large_count=src_lg_tot,
                            cal_small_count=cal_sm, cal_large_count=cal_lg,
                            cal_scores_obs=ap_cal_obs, proxy_j_scores_obs=ap_j_obs, proxy_unw_scores_obs=ap_u_obs,
                            flip_threshold=2.0, residual_ratio_threshold=0.70,
                        )
                        use_j = bool(use_j)
                        gate_fire.append(float(use_j))
                        ap_gated = ap_j if use_j else ap_unw

                        gaps['Unweighted'].append(_gap_mae(ap_unw, ap_eval, mids))
                        gaps['Controlled_M'].append(_gap_mae(ap_m, ap_eval, mids))
                        gaps['Controlled_J'].append(_gap_mae(ap_j, ap_eval, mids))
                        gaps['Gated_J'].append(_gap_mae(ap_gated, ap_eval, mids))

                    for mname in ('Unweighted', 'Controlled_M', 'Controlled_J', 'Gated_J'):
                        arr = np.asarray(gaps[mname], float)
                        ci = paired_t_interval(arr) if np.std(arr) > 1e-12 else {'lower': float(arr.mean()), 'upper': float(arr.mean())}
                        diff_unw = s8._paired(gaps[mname], gaps['Unweighted'])
                        diff_m = s8._paired(gaps[mname], gaps['Controlled_M'])
                        rows.append({
                            'mode': mode_name, 'bank': bname, 'setting': s_label,
                            'comp_shift': comp_flag, 'level': lvl_name, 'method': mname,
                            'n_reps': n_reps, 'gate_enable_rate': float(np.mean(gate_fire)),
                            'Gap_mean': float(arr.mean()), 'Gap_SD': float(arr.std(ddof=1)),
                            'ci_lo': float(ci['lower']), 'ci_hi': float(ci['upper']),
                            'diff_vs_Unw': diff_unw['diff'], 'diff_vs_Unw_ci_lo': diff_unw['ci_lo'], 'diff_vs_Unw_ci_hi': diff_unw['ci_hi'],
                            'diff_vs_M': diff_m['diff'], 'diff_vs_M_ci_lo': diff_m['ci_lo'], 'diff_vs_M_ci_hi': diff_m['ci_hi'],
                        })
                    print(f'  [{mode_name:8s}] {bname[:20]:20s} {s_label:18s} {lvl_name:14s} '
                          f'Unw={np.mean(gaps["Unweighted"]):.3f} M={np.mean(gaps["Controlled_M"]):.3f} '
                          f'J={np.mean(gaps["Controlled_J"]):.3f} GatedJ={np.mean(gaps["Gated_J"]):.3f} '
                          f'(fire={100*np.mean(gate_fire):.0f}%)', flush=True)
        return rows

    rows_fixed = _run_factorial_suite(
        'fixed_gt', f_500, f_500, packs_by_lvl['L0_Clean'], packs_by_lvl,
        int(sm_500.sum()), int(lg_500.sum()), sm_500, lg_500, w_excomp_500, p_excomp_500, n_reps=20, B_cal=128
    )
    write_csv(OUT / 'STAGE10B_FACTORIAL_2X2_FIXED_GT.csv', rows_fixed)

    rows_disj = _run_factorial_suite(
        'disjoint', f_src_250, f_tgt_250, disj_src_packs, disj_tgt_packs,
        int(sm_src_250.sum()), int(lg_src_250.sum()), sm_tgt_250, lg_tgt_250, w_excomp_250, p_excomp_250, n_reps=20, B_cal=128
    )
    write_csv(OUT / 'STAGE10B_FACTORIAL_2X2_IMAGE_DISJOINT.csv', rows_disj)
    print(f'[10B-1] Completed in {(time.time() - t0) / 60.0:.1f} min!', flush=True)


if __name__ == '__main__':
    run_all()
