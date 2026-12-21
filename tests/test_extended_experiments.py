import numpy as np
from paper1.extended_experiments import (
    feasible_weight_consistency,
    new_architecture_generalization,
    eval_measurement_stability,
    pair_error_attribution,
    group_influence_analysis,
)


def _mock_pack(n_img, tp_prob, seed=0):
    rng = np.random.default_rng(seed)
    gt = np.ones(n_img, dtype=np.int32)
    matched = (rng.random(n_img) < tp_prob)
    tp = np.tile(matched[None, :].astype(np.int32), (10, 1))
    fp = 1 - tp
    return {
        'image_ids': np.arange(1, n_img + 1, dtype=np.int64),
        'category_ids': np.array([1], dtype=np.int32),
        'all__c1_gt': gt,
        'all__c1_image': np.arange(n_img, dtype=np.int32),
        'all__c1_tp': tp,
        'all__c1_fp': fp,
    }


def test_feasible_weight_consistency_and_scope():
    packs = {'m1': _mock_pack(40, 0.8, 1), 'm2': _mock_pack(40, 0.5, 2)}
    w1 = np.ones(40); w2 = np.linspace(0.5, 1.5, 40)
    cands = {'Controlled_J': {'weights': w1, 'fallback': 'none'}, 'Entropy_J': {'weights': w2, 'fallback': 'none'}}
    rows = feasible_weight_consistency(packs, {'m1': 70.0, 'm2': 50.0}, cands, [1], case='c', budget=20, regime_name='R', rep=0)
    assert len(rows) == 1 and rows[0]['n_compliant_weights'] == 5
    assert rows[0]['scope'] == 'observed_feasible_sensitivity_range_not_global_extrema'


def test_new_architecture_generalization():
    specs = [{'id': 'm1', 'architecture': 'FasterRCNN'}, {'id': 'm2', 'architecture': 'FCOS'}]
    pm = [
        {'budget': 64, 'regime': 'R', 'rep': 0, 'method': 'Controlled_J', 'model': 'm1', 'proxy_AP': 42.0},
        {'budget': 64, 'regime': 'R', 'rep': 0, 'method': 'Controlled_J', 'model': 'm2', 'proxy_AP': 35.0},
    ]
    rows = new_architecture_generalization(pm, specs, {'m1': 40.0, 'm2': 36.0}, case='c', budget=64, regime_name='R')
    assert len(rows) == 2 and all(r['new_vs_old_rank_flip_rate'] == 0.0 for r in rows)


def test_eval_stability_and_influence_and_attribution():
    packs = {'m1': _mock_pack(40, 0.85, 3), 'm2': _mock_pack(40, 0.55, 4)}
    groups = np.repeat(np.arange(10), 4)
    stab = eval_measurement_stability(packs, groups, [1], case='c', splits=4, seed=1)
    assert len(stab) == 1 and np.isfinite(stab[0]['split_half_abs_gap_diff_mean'])
    infl = group_influence_analysis(packs, groups, np.ones(40), np.linspace(0.7, 1.3, 40), {'m1': 80.0, 'm2': 50.0}, [1], case='c', budget=20, regime_name='R', max_groups=5)
    assert len(infl) == 5 and all(np.isfinite(r['abs_influence']) for r in infl)
    attr = pair_error_attribution(packs, np.ones(40), np.linspace(0.7, 1.3, 40), {'m1': 80.0, 'm2': 50.0}, [1], case='c', budget=20, regime_name='R')
    assert len(attr) >= 1 and 'delta_Gap_J_minus_M' in attr[0]


def test_active_sampling_3x3_and_unseen_resize_geometry():
    from paper1.extended_experiments import active_sampling_2x2
    from paper1.evaluation import input_resize_factors
    # Unseen Stage 3 architecture resize geometry
    im = {'width': 1280, 'height': 720}
    assert np.allclose(input_resize_factors(im, 300, 'SSD300_VGG16'), (300 / 1280, 300 / 720))
    assert np.allclose(input_resize_factors(im, 320, 'SSDLite320_MobileNetV3'), (320 / 1280, 320 / 720))
    rx, ry = input_resize_factors(im, 800, 'FasterRCNN_MobileNetV3_FPN')
    assert rx > 0 and ry > 0
    # 3x3 sampling x estimator check
    n = 40
    packs = {'m1': _mock_pack(n, 0.8, 5), 'm2': _mock_pack(n, 0.5, 6)}
    feat = {
        'mode': 'NS_only', 'ids': np.arange(n), 'groups': np.array([f'g{i}' for i in range(n)]),
        'gt': np.full(n, 2.0), 'class_scale': np.zeros((n, 2)), 'images': [{'id': i} for i in range(n)],
        'blocks': {
            'image_N': np.ones((n, 1)), 'GT_N': np.full((n, 1), 2.0),
            'GT_S': np.tile([1.0, 1.0], (n, 1)), 'GT_class': np.full((n, 1), 2.0),
            'GT_joint': np.tile([1.0, 1.0], (n, 1)),
        },
    }
    regime = {
        'clip': [0.0, 5.0], 'ess_ratio_min': 0.25,
        'marginal_tv': {'image_N': 0.1, 'GT_N': 0.1, 'GT_S': 0.1, 'GT_class': 0.1},
        'gt_mean_relative_band': 0.1, 'zero_share_absolute_band': 0.1, 'zero_weight_rule': 'all_images',
    }
    rows = active_sampling_2x2(feat, feat, packs, packs, {'m1': 75.0, 'm2': 45.0}, [1], regime,
                               case='c', budget=24, regime_name='R', reps=1, seed=11)
    assert len(rows) == 9
    assert {r['sampling'] for r in rows} == {'Uniform', 'Stratified_PredDensity', 'Stratified_ModelDisagreement'}
    assert {r['estimator'] for r in rows} == {'DirectCal_HT', 'Controlled_J', 'CalResidualShrinkage'}
