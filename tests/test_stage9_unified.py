"""Unit & integration tests for Stage 9 extensions."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.evaluation import match
from paper1.metrics import weighted_ap
from paper1.stage9 import (
    _ledoit_wolf_diag_shrinkage,
    _parse_voc_like_xml,
    DRONEVEHICLE_TO_COCO,
    cal_residual_shrinkage_ledoit_wolf,
    decompose_pair_mse,
    select_cal_indices,
    small_stratum_damped_weights,
    weighted_ap_iou_slice,
)


def test_cal_samplers_valid_and_deterministic():
    n = 120
    rng = np.random.default_rng(42)
    emb = rng.normal(size=(n, 16))
    dis = rng.uniform(0, 1, size=n)
    J = np.zeros((n, 4), float)
    for i in range(n):
        J[i, i % 4] = 2.0
    feats = {'blocks': {'GT_joint': J}}

    for method in ('random', 'visual_coreset', 'active_disagree', 'ns_stratified'):
        ix1 = select_cal_indices(method, n, 32, 777, embeddings=emb, disagreement_scores=dis, cal_features=feats)
        ix2 = select_cal_indices(method, n, 32, 777, embeddings=emb, disagreement_scores=dis, cal_features=feats)
        assert len(ix1) == 32
        assert len(np.unique(ix1)) == 32
        assert np.array_equal(ix1, ix2)


def test_small_stratum_mitigation_has_zero_eval_access_and_recovers_gess():
    sig = inspect.signature(small_stratum_damped_weights)
    for p in sig.parameters:
        assert 'eval' not in p.lower() and 'target' not in p.lower()

    n = 100
    S = np.zeros((n, 3), float)
    S[:20, 0] = 5.0  # small GT in first 20 images
    S[20:, 2] = 5.0  # large GT in remaining 80
    feats = {'blocks': {'GT_S': S}, 'groups': np.array([f'g{i}' for i in range(n)])}
    w_j = np.full(n, 1.0)
    w_j[:20] = np.where(np.arange(20) < 2, 0.25, 0.01)  # skewed small-GT collapse (ESS < 4)
    w_j /= w_j.mean()

    w_gate, d_gate = small_stratum_damped_weights(feats, w_j, mode='hard_gate', min_small_gess=15.0)
    assert d_gate['small_mitigation_triggered'] is True
    assert np.allclose(w_gate, 1.0)

    w_damp, d_damp = small_stratum_damped_weights(feats, w_j, mode='soft_damp', blend_lam=0.5, min_small_gess=15.0)
    assert d_damp['small_mitigation_triggered'] is True
    assert abs(w_damp.mean() - 1.0) < 1e-8
    assert d_damp['small_gess_after'] > d_damp['small_gess_w']


def test_ledoit_wolf_handles_low_group_regime():
    rng = np.random.default_rng(123)
    boot = rng.normal(size=(60, 4))
    cov_lw, delta = _ledoit_wolf_diag_shrinkage(boot)
    assert 0.0 <= delta <= 1.0
    assert cov_lw.shape == (4, 4)

    # Synthetic 11-group Cal pack (<20 groups)
    ds = {
        'images': [{'id': i + 1, 'width': 640, 'height': 480} for i in range(22)],
        'annotations': [{'id': i + 1, 'image_id': i + 1, 'category_id': 1, 'bbox': [10, 10, 40, 40], 'area': 1600, 'iscrowd': 0} for i in range(22)],
        'categories': [{'id': 1, 'name': 'car'}],
    }
    packs = {}
    for m, sc in (('m1', 0.9), ('m2', 0.7), ('m3', 0.5)):
        preds = [{'image_id': i + 1, 'category_id': 1, 'bbox': [10, 10, 40, 40], 'score': sc if i % 2 == 0 else 0.2} for i in range(22)]
        packs[m] = match(ds, preds, max_det=20, score_floor=0.01, ignore_mode='none', input_size=640, scale_edges=(8, 16, 24, 32, 64, 96), architecture='YOLO11s')

    w1 = np.ones(22)
    direct = {m: weighted_ap(packs[m], w1, panel=[1])['ap'] for m in packs}
    proxy = {m: direct[m] - 8.0 + (2.0 if m == 'm1' else 0.0) for m in packs}
    groups = np.array([f'seq_{i // 2}' for i in range(22)])
    corr, diag = cal_residual_shrinkage_ledoit_wolf(packs, direct, proxy, np.arange(22), groups, [1], seed=7, draws=48, minimum_groups=8)
    assert diag['correction_evaluable'] is True
    assert diag['n_groups'] == 11
    assert abs(diag['gamma_max'] - 11.0 / 36.0) < 1e-6


def test_weighted_ap_iou_slice_and_bias_variance():
    ds = {
        'images': [{'id': i + 1, 'width': 640, 'height': 480} for i in range(10)],
        'annotations': [{'id': i + 1, 'image_id': i + 1, 'category_id': 1, 'bbox': [20, 20, 50, 50], 'area': 2500, 'iscrowd': 0} for i in range(10)],
        'categories': [{'id': 1, 'name': 'car'}],
    }
    preds = [{'image_id': i + 1, 'category_id': 1, 'bbox': [20, 20, 50, 50] if i < 7 else [20, 20, 38, 38], 'score': 0.9} for i in range(10)]
    pack = match(ds, preds, max_det=20, score_floor=0.01, ignore_mode='none', input_size=640, scale_edges=(8, 16, 24, 32, 64, 96), architecture='YOLO11s')
    w = np.ones(10)
    r_ref = weighted_ap(pack, w, area='all', panel=[1])['ap']
    r_all = weighted_ap_iou_slice(pack, w, [1], iou_mode='all')['ap']
    r_50 = weighted_ap_iou_slice(pack, w, [1], iou_mode='AP50')['ap']
    r_75 = weighted_ap_iou_slice(pack, w, [1], iou_mode='AP75')['ap']
    assert abs(r_ref - r_all) < 1e-9
    assert r_50 >= r_75

    bv = decompose_pair_mse([{'a': 52.0, 'b': 48.0}, {'a': 50.0, 'b': 49.0}], {'a': 51.0, 'b': 48.5})
    assert bv['n_valid'] == 2
    assert np.isclose(bv['MSE_mean'], bv['Bias2_mean'] + 0.5 * bv['Var_mean'])


def test_dronevehicle_xml_parser_handles_polygon_if_present():
    sample = Path(r'D:\visdronedectection\dataset\DroneVehicle\val\vallabel\00001.xml')
    if sample.is_file():
        items = _parse_voc_like_xml(sample, DRONEVEHICLE_TO_COCO)
        assert len(items) > 0
