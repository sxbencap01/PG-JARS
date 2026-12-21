"""Finish Stage 10B-2 remaining two audits (#18 Full PG-JARS + SoftDamp and #5 External Baselines on BDD/UAVDT)
using 100% already-cached match packs in runs/stage10_tpami_revisions_20261220/_tmp_cache!
"""
from __future__ import annotations

import pathlib
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

import tools.run_stage8_unified as s8
import tools.run_stage10b_core_revisions as c10
from paper1.artifacts import load_pack
from paper1.features import take as feat_take
from paper1.io import read, write_csv
from paper1.metrics import weighted_ap
from paper1.stage9 import small_stratum_damped_weights
from paper1.strategies import fit_candidates
from paper1.inference import frozen_embeddings

OUT = c10.OUT
CACHE = c10.CACHE


def run_finish():
    t0 = time.time()
    paths = read(ROOT / 'configs/paths.json')
    specs = c10._load_all_specs()

    # ------------------------------------------------------------------
    # EXP #18: Full PG-JARS with vs. without SoftDamp (ExDark & VOC, B=64, 128, 256)
    # ------------------------------------------------------------------
    # EXP #18 already completed and saved to STAGE10B_FULL_PGJARS_SOFTDAMP.csv!
    assert (OUT / 'STAGE10B_FULL_PGJARS_SOFTDAMP.csv').is_file()
    print('[10B-#18] Verified existing STAGE10B_FULL_PGJARS_SOFTDAMP.csv; running #5...', flush=True)

    # ------------------------------------------------------------------
    # EXP #5: External Competitive Baselines on BDD Day->Night & VisDrone->UAVDT (B=32, 64, 128, 256)
    # ------------------------------------------------------------------
    ext_rows = []
    for tk, rname, case, btag, rsrc, rcal in [
        ('BDD_Day2Night_Pre12', 'stage7c_bdd_shifts_12m_20261206_100200', 'bdd_day_to_night', 'pre12', 'bdd_day_src_pre12', 'bdd_night_cal_pre12'),
        ('VisDrone_UAVDT_Aer12', 'stage1_aerial_uavdt_20261203_221601', 'aerial_uavdt', 'aerial12', 'visdrone_src_aer12', 'uavdt_cal_aer12'),
    ]:
        tb = c10._build_task_bundle(tk, rname, case, btag, rsrc, rcal, specs, paths)
        mids, tgt, unw, panel = tb['mids'], tb['target_ap'], tb['ap_unw'], tb['panel']
        print(f'[10B-#5] Extracting ResNet-18 embeddings & running external baselines on {tk}...', flush=True)
        src_emb = frozen_embeddings(CACHE / 'emb', tb['ds_src'], paths, f'{tk}_src', f'{tk}_src')
        cal_emb = frozen_embeddings(CACHE / 'emb', tb['ds_cal'], paths, f'{tk}_cal', f'{tk}_cal')
        f_src, f_cal = tb['f_src'], tb['f_cal']

        recs64 = [r for r in tb['recs'] if r.get('sampling', 'image') == 'image' and int(r['budget']) == 64]
        for B in (32, 64, 128, 256):
            sub_r = [r for r in tb['recs'] if r.get('sampling', 'image') == 'image' and int(r['budget']) == B]
            if sub_r:
                ix_list = [(np.asarray(r['indices'], int), int(r['seed'])) for r in sub_r]
            else:
                ix_list = [(np.asarray(r['indices'], int)[:B], int(r['seed'])) for r in recs64]

            m_collect: dict[str, list[dict[str, float]]] = {
                'Unweighted': [], 'IPF_Marginal': [], 'KMM': [], 'DC_IW': [], 'Sinkhorn_OT': [],
                'Controlled_M': [], 'Controlled_J': [], 'DirectCal': [],
                'Linear_GroupAdapt': [], 'Fixed_0.75_J': [], 'PG_JARS': [],
            }
            for ix, sd in ix_list:
                d = c10._evaluate_draw_rich(tb, ix, sd, need_cov=True, min_g_for_cov=8)
                sub_cal = feat_take(f_cal, ix)
                c_emb = cal_emb[ix]
                c_ext, _, _ = fit_candidates(
                    f_src, sub_cal, tb['reg_cfg'],
                    source_embeddings=src_emb, cal_embeddings=c_emb,
                    seed=sd, include_ess_ablation=False, include_extended=True,
                )
                s3_ok = d['d_ok'] and d['G'] >= 20 and d['cov_sample'] is not None
                gmax = d['G'] / (d['G'] + 25.0)
                anc_pg = d['ap_j'] if d['use_j_full'] else d['ap_unw']
                y_pg = c10._apply_shrinkage_cov(mids, d['direct_full'], anc_pg, d['cov_sample'], gmax, s3_ok)
                y_f75 = c10._apply_shrinkage_cov(mids, d['direct_full'], d['ap_j'], d['cov_sample'], 0.75, s3_ok)

                vecs = {
                    'Unweighted': d['ap_unw'],
                    'IPF_Marginal': s8._ap_map(tb['src_packs'], c_ext['IPF_Marginal']['weights'], panel),
                    'KMM': s8._ap_map(tb['src_packs'], c_ext['KMM']['weights'], panel),
                    'DC_IW': s8._ap_map(tb['src_packs'], c_ext['DC_IW']['weights'], panel),
                    'Sinkhorn_OT': s8._ap_map(tb['src_packs'], c_ext['OT_Sinkhorn']['weights'], panel),
                    'Controlled_M': d['ap_m'],
                    'Controlled_J': d['ap_j'],
                    'DirectCal': d['direct_fb'],
                    'Linear_GroupAdapt': c10._linear_blend(mids, d['ap_unw'], d['direct_full'], gmax, d['d_ok']),
                    'Fixed_0.75_J': y_f75,
                    'PG_JARS': y_pg,
                }
                for mn, vc in vecs.items():
                    m_collect[mn].append(c10._eval_vec_metrics(vc, tgt, unw, mids))

            for mn, ml in m_collect.items():
                ext_rows.append({
                    'task': tk, 'budget': B, 'method': mn, 'n_designs': len(ml),
                    'Gap_MAE': float(np.mean([x['Gap'] for x in ml])),
                    'Gap_SD': float(np.std([x['Gap'] for x in ml], ddof=1)),
                    'Top1_Regret': float(np.mean([x['Top1_Regret'] for x in ml])),
                    'AP_MAE': float(np.mean([x['AP_MAE'] for x in ml])),
                })
            print(f'  [10B-#5] {tk:20s} B={B:3d}: Unw={np.mean([x["Gap"] for x in m_collect["Unweighted"]]):.3f} '
                  f'KMM={np.mean([x["Gap"] for x in m_collect["KMM"]]):.3f} '
                  f'OT={np.mean([x["Gap"] for x in m_collect["Sinkhorn_OT"]]):.3f} '
                  f'DC={np.mean([x["Gap"] for x in m_collect["DirectCal"]]):.3f} '
                  f'Lin={np.mean([x["Gap"] for x in m_collect["Linear_GroupAdapt"]]):.3f} '
                  f'PG={np.mean([x["Gap"] for x in m_collect["PG_JARS"]]):.3f}', flush=True)

    write_csv(OUT / 'STAGE10B_EXTERNAL_BASELINES.csv', ext_rows)
    print(f'[10B-FINISH] #18 and #5 complete in {(time.time() - t0) / 60.0:.1f} min!', flush=True)


if __name__ == '__main__':
    run_finish()
