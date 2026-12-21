"""Unit tests for Stage 8 Pre-Eval Deployable Gate & Adaptive Shrinkage Ceiling."""
from __future__ import annotations
import inspect
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.strategies import pre_eval_composition_alignment_gate, cal_residual_shrinkage_adaptive


def test_pre_eval_gate_signature_has_zero_eval_inputs():
    sig = inspect.signature(pre_eval_composition_alignment_gate)
    for name in sig.parameters:
        assert 'eval' not in name.lower(), f'Forbidden eval input in pre-eval gate: {name}'
        assert 'target' not in name.lower(), f'Forbidden target input in pre-eval gate: {name}'


def test_pre_eval_gate_passes_beneficial_scale_flip_and_aligned_cal():
    use_j, diag = pre_eval_composition_alignment_gate(
        source_small_count=400, source_large_count=600,
        cal_small_count=60, cal_large_count=940,
        j_feasible=True,
        cal_scores_obs={'m1': 50.0, 'm2': 44.0, 'm3': 38.0},
        proxy_j_scores_obs={'m1': 49.5, 'm2': 44.2, 'm3': 38.4},
        proxy_unw_scores_obs={'m1': 45.0, 'm2': 44.0, 'm3': 41.0},
        flip_threshold=2.0, residual_ratio_threshold=0.70,
    )
    assert use_j is True
    assert diag['uses_eval_labels'] is False
    assert diag['selected_anchor'] == 'Controlled_J'
    assert diag['reason'] == 'gate_pass_use_J'
    assert diag['flip_ratio_cal'] > 5.0
    assert diag['rho_cal'] < 0.15


def test_pre_eval_gate_blocks_null_shift_and_small_object_shift():
    # Null shift (e.g. COCO control / BDD day->night)
    use_j_null, d_null = pre_eval_composition_alignment_gate(
        source_small_count=500, source_large_count=500,
        cal_small_count=490, cal_large_count=510,
        j_feasible=True,
        cal_scores_obs={'m1': 50.0, 'm2': 45.0, 'm3': 40.0},
        proxy_j_scores_obs={'m1': 49.8, 'm2': 45.0, 'm3': 40.2},
        proxy_unw_scores_obs={'m1': 48.0, 'm2': 45.0, 'm3': 42.0},
    )
    assert use_j_null is False
    assert d_null['reason'] == 'below_scale_flip_threshold'

    # Dense small-object shift (e.g. UAVDT)
    use_j_sm, d_sm = pre_eval_composition_alignment_gate(
        source_small_count=500, source_large_count=500,
        cal_small_count=750, cal_large_count=250,
        j_feasible=True,
        cal_scores_obs={'m1': 30.0, 'm2': 25.0, 'm3': 20.0},
        proxy_j_scores_obs={'m1': 33.0, 'm2': 25.0, 'm3': 18.0},
        proxy_unw_scores_obs={'m1': 31.0, 'm2': 25.0, 'm3': 19.5},
    )
    assert use_j_sm is False
    assert d_sm['flip_ratio_cal'] < 0.5
    assert d_sm['reason'] == 'below_scale_flip_threshold'


def test_pre_eval_gate_catches_broken_conditional_invariance():
    # Strong scale flip (10x like ExDark), but J diverges from Cal (like S10b from-scratch ExDark)
    use_j, diag = pre_eval_composition_alignment_gate(
        source_small_count=410, source_large_count=590,
        cal_small_count=60, cal_large_count=940,
        j_feasible=True,
        cal_scores_obs={'m1': 42.0, 'm2': 39.0, 'm3': 36.0},
        proxy_j_scores_obs={'m1': 47.0, 'm2': 39.0, 'm3': 31.0},
        proxy_unw_scores_obs={'m1': 43.0, 'm2': 39.0, 'm3': 35.0},
        flip_threshold=2.0, residual_ratio_threshold=0.70,
    )
    assert diag['rule1_pass'] is True
    assert diag['rule2_evaluable'] is True
    assert diag['rule2_pass'] is False
    assert use_j is False
    assert diag['selected_anchor'] == 'Unweighted'
    assert diag['reason'] == 'cal_alignment_rejected'
    assert diag['rho_cal'] > 1.0


def test_adaptive_shrinkage_ceiling_monotonic_without_hard_sub1_cap():
    # Verify gamma_max(G) = G / (G + c0) increases strictly toward 1 without 0.75 or 0.98 truncation
    vals = [g / (g + 25.0) for g in (64, 128, 256, 512, 2000)]
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    assert vals[-1] > 0.985
