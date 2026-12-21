"""Unit tests for Theorems 1-3 error bounds, IPF, Entropy Balancing, OT-Sinkhorn, Hybrid QP, PPI, and NS_class_scale."""
import numpy as np
import pytest
from paper1.features import build
from paper1.optimization import reference, solve_entropy, solve_hybrid_meta_feat
from paper1.strategies import ipf_marginal_weights, sinkhorn_ot_weights, fit_candidates, cal_debiased_ppi_and_optvar
from paper1.evaluation import match
from paper1.theory import evaluate_theory_bounds
from paper1.io import ROOT, read


def _toy_dataset(n=24, small_ratio=0.5, seed=17):
    rng = np.random.default_rng(seed)
    images = []; anns = []; aid = 1
    for i in range(1, n + 1):
        images.append({'id': i, 'width': 200, 'height': 200, 'group_id': f'g{i}', 'ignore_regions': []})
        is_small = rng.random() < small_ratio
        for c in [1, 2]:
            sz = 10.0 if is_small else 110.0
            anns.append({'id': aid, 'image_id': i, 'category_id': c, 'bbox': [10.0, 10.0, sz, sz], 'area': sz * sz, 'iscrowd': 0})
            aid += 1
    return {'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'c1'}, {'id': 2, 'name': 'c2'}]}


def test_modern_baselines_ipf_entropy_ot_hybrid():
    cfg = read(ROOT / 'configs/paper1.json')
    schema = cfg['feature_schema']; regime = cfg['regimes']['R_sensitivity']
    src = build(_toy_dataset(30, 0.3, seed=1), schema, [1, 2], 'NS_only')
    cal = build(_toy_dataset(16, 0.7, seed=2), schema, [1, 2], 'NS_only')
    q = reference(cal)
    # 1. IPF marginal
    wipf = ipf_marginal_weights(src, q, (0.0, 5.0), zero_share=0.0)
    assert np.isfinite(wipf).all() and abs(wipf.sum() - 30.0) < 1e-6
    # 2. Entropy balancing (KL projection)
    em = solve_entropy(src, q, regime, float(cal['gt'].mean()), 0.0)
    assert em['weights'] is not None and em['status'] == 'feasible_verified'
    # 3. Semi-relaxed Sinkhorn OT
    rng = np.random.default_rng(7)
    Xs = rng.normal(0, 1, (30, 16)); Xc = rng.normal(0.5, 1, (16, 16))
    wot, ot_st = sinkhorn_ot_weights(Xs, Xc, (0.0, 5.0))
    assert wot is not None and 'sinkhorn' in ot_st and abs(wot.sum() - 30.0) < 1e-6
    # 4. Hybrid Metadata + Feature QP
    hyb = solve_hybrid_meta_feat(src, q, regime, float(cal['gt'].mean()), 0.0, Xs, Xc)
    assert hyb['weights'] is not None and hyb['status'] == 'feasible_verified'
    # 5. Full fit_candidates includes all extended & feature baselines
    cands, _, _ = fit_candidates(src, cal, regime, source_embeddings=Xs, cal_embeddings=Xc, seed=17, include_extended=True)
    for k in ['IPF_Marginal', 'Entropy_M', 'Entropy_J', 'DC_IW', 'KMM', 'OT_Sinkhorn', 'Hybrid_MetaFeat_J']:
        assert k in cands and len(cands[k]['weights']) == 30


def test_ns_class_scale_feature_mode():
    cfg = read(ROOT / 'configs/paper1.json')
    f = build(_toy_dataset(12, 0.5, seed=3), cfg['feature_schema'], [1, 2], 'NS_class_scale')
    assert f['mode'] == 'NS_class_scale'
    assert f['blocks']['GT_joint'].shape == (12, 6)
    assert np.array_equal(f['blocks']['GT_joint'].sum(1), f['gt'])


def test_ppi_and_optvar_cal_only_estimators():
    ds = _toy_dataset(12, 0.5, seed=5)
    preds_m1 = [{'image_id': i, 'category_id': c, 'bbox': [10, 10, 10, 10], 'score': 0.9} for i in range(1, 13) for c in [1, 2]]
    preds_m2 = [{'image_id': i, 'category_id': c, 'bbox': [10, 10, 110, 110], 'score': 0.9} for i in range(1, 13) for c in [1, 2]]
    packs = {'m1': match(ds, preds_m1), 'm2': match(ds, preds_m2)}
    direct = {'m1': 55.0, 'm2': 45.0}
    proxy_j = {'m1': 65.0, 'm2': 50.0}
    _, _, diag_default = cal_debiased_ppi_and_optvar(packs, direct, proxy_j, np.arange(12), np.array([f'g{i}' for i in range(12)]), [1, 2], seed=17, draws=32)
    assert diag_default['status'] == 'too_few_cal_groups'
    optvar, ppi, diag = cal_debiased_ppi_and_optvar(packs, direct, proxy_j, np.arange(12), np.array([f'g{i}' for i in range(12)]), [1, 2], seed=17, draws=32, minimum_groups=10)
    assert diag['status'] == 'ok'
    assert all(np.isfinite(list(optvar.values()))) and all(np.isfinite(list(ppi.values())))
    assert all(0<=v<=100 for v in ppi.values())
    assert 0<=diag['common_shrinkage_factor']<=1
    assert diag['PPI_validity_or_JS_optimality_claimed'] is False
    assert np.mean(list(ppi.values())) == pytest.approx(np.mean(list(proxy_j.values()))+diag['common_shrinkage_factor']*diag['common_cal_delta'])


def test_theory_bounds_and_phase_ratio():
    cfg = read(ROOT / 'configs/paper1.json')
    ds_s = _toy_dataset(16, 0.3, seed=11)
    ds_t = _toy_dataset(16, 0.7, seed=12)
    fs = build(ds_s, cfg['feature_schema'], [1, 2], 'NS_only')
    ft = build(ds_t, cfg['feature_schema'], [1, 2], 'NS_only')
    p1 = [{'image_id': i, 'category_id': c, 'bbox': [10, 10, 10, 10], 'score': 0.9} for i in range(1, 17) for c in [1, 2]]
    p2 = [{'image_id': i, 'category_id': c, 'bbox': [10, 10, 110, 110], 'score': 0.9} for i in range(1, 17) for c in [1, 2]]
    sp = {'m1': match(ds_s, p1), 'm2': match(ds_s, p2)}
    ep = {'m1': match(ds_t, p1), 'm2': match(ds_t, p2)}
    specs = [{'id': 'm1', 'architecture': 'YOLO11s'}, {'id': 'm2', 'architecture': 'RTDETR_L'}]
    target = {'m1': 65.0, 'm2': 35.0}
    proxies = {'Unweighted': {'m1': 35.0, 'm2': 65.0}}
    weights = {'Unweighted': np.ones(16)}
    b_rows, p_rows = evaluate_theory_bounds('toy', sp, ep, fs, ft, [1, 2], specs, weights, proxies, target)
    assert len(b_rows) == 1 and len(p_rows) == 1
    assert b_rows[0]['Gap_observed_triangle_envelope'] >= b_rows[0]['empirical_Gap']-1e-8
    assert b_rows[0]['Score_observed_triangle_envelope'] >= b_rows[0]['empirical_Score']-1e-8
    assert b_rows[0]['Score_identity_max_error']<1e-8
    assert b_rows[0]['Gap_identity_max_error']<1e-8
    assert b_rows[0]['deployment_routing_allowed'] is False
    assert b_rows[0]['selection_algebra_bound_holds'] is True


def test_adaptive_shrinkage_exact_theorem2_ceiling():
    from paper1.strategies import cal_residual_shrinkage_adaptive
    ds = _toy_dataset(12, 0.5, seed=5)
    preds_m1 = [{'image_id': i, 'category_id': c, 'bbox': [10, 10, 10, 10], 'score': 0.9} for i in range(1, 13) for c in [1, 2]]
    preds_m2 = [{'image_id': i, 'category_id': c, 'bbox': [10, 10, 110, 110], 'score': 0.9} for i in range(1, 13) for c in [1, 2]]
    packs = {'m1': match(ds, preds_m1), 'm2': match(ds, preds_m2)}
    direct = {'m1': 55.0, 'm2': 45.0}
    proxy_j = {'m1': 65.0, 'm2': 50.0}
    groups = np.array([f'g{i}' for i in range(12)])
    _, _, diag = cal_residual_shrinkage_adaptive(packs, direct, proxy_j, np.arange(12), groups, [1, 2], seed=17, draws=32, minimum_groups=10, c0=0.1)
    assert diag['status'] == 'ok'
    assert diag['adaptive_max_ceiling'] == pytest.approx(1.0)
    assert diag['adaptive_gamma_max'] == pytest.approx(12.0 / 12.1)
    assert diag['adaptive_gamma_max'] > 0.98
