"""Extended method & completeness experiments for fixed-bank evaluation.

Implements seven post-hoc / controlled analyses reusing cached prediction packs and frozen weights:

Method extensions (Priority 1-3):
1. feasible_weight_consistency   - Compare model-pair AP differences across multiple constraint-compliant
                                   weight vectors (Controlled_J, Entropy_J, Controlled_J_high_ESS_floor,
                                   and directional feasible perturbations). Explicitly scoped as an observed
                                   sensitivity range, not global extrema over the feasible set.
2. active_sampling_2x2           - 2x2 factorial design on a shared unlabeled Cal pool:
                                   {Uniform, Stratified_Density_Disagreement} x {DirectCal_HT, CompMatch_J},
                                   with exact inclusion probabilities pi_i and inverse-probability correction.
3. new_architecture_generalization - Freeze weights/rules on a development architecture subset, then evaluate
                                   pairwise Gap / rank-flip / regret specifically on (new_arch vs old_arch)
                                   pairs without refitting.

Completeness evidence (1-4):
4. eval_measurement_stability    - Group-level split-half stability of target Eval AP gaps and winner identity,
                                   relative to the 0.1 AP practical margin.
5. pair_error_attribution        - TIDE-style error count/rate breakdown (TP, FN, low-IoU/FP, background FP)
                                   for the predeclared best-improved, worst-degraded, and median J-vs-M pairs.
6. group_influence_analysis      - Leave-one-group-out influence on J - M proxy Gap under fixed weights.
7. secondary_shift_sensitivity   - Cal -> Eval secondary shift (same-stratum vs cross-stratum by scene
                                   density / official attributes) holding Source and detectors fixed.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from .io import read, write_csv
from .metrics import weighted_ap, bank_utility
from .optimization import reference, diagnose


def _ap_map(packs, weights, panel):
    out = {}
    for mid, pack in packs.items():
        res = weighted_ap(pack, weights, area='all', panel=panel)
        ap = res['ap'] if res.get('evaluable') else np.nan
        out[mid] = float(ap) if np.isfinite(ap) else np.nan
    return out


# --------------------------------------------------------------------------- 1. Feasible weight consistency
def _solve_directional_feasible(source_feat, q, regime, cal_gt_mean, cal_zero_share, joint_eps, direction, tolerance=1e-7):
    """Solve min (c^T w)/n + 1e-3*||w-1||^2/(2n) subject to exact declared J constraints."""
    import cvxpy as cp
    from .optimization import constraints_for, _finalize_solution
    n = len(source_feat['ids'])
    c = np.asarray(direction, float)
    if len(c) != n or not np.isfinite(c).all() or np.ptp(c) <= 1e-12:
        return None
    c = (c - c.mean()) / max(float(c.std()), 1e-12)
    w = cp.Variable(n)
    obj = cp.Minimize((c @ w) / n + 1e-3 * cp.sum_squares(w - 1) / (2 * n))
    try:
        conds = constraints_for(w, source_feat, q, regime, cal_gt_mean, cal_zero_share, joint_eps)
    except ValueError:
        return None
    prob = cp.Problem(obj, conds)
    for solver, opts in [('CLARABEL', {'max_iter': 300, 'tol_gap_abs': tolerance, 'tol_gap_rel': tolerance, 'tol_feas': tolerance}),
                         ('SCS', {'eps': tolerance, 'max_iters': 50000})]:
        try:
            prob.solve(solver=solver, **opts)
        except cp.error.SolverError:
            continue
        res = _finalize_solution(prob, w, source_feat, q, regime, cal_gt_mean, cal_zero_share, joint_eps, tolerance, solver)
        if res['status'] == 'feasible_verified' and res.get('weights') is not None:
            return res['weights']
    return None


def feasible_weight_consistency(source_packs, target_ap, candidates, panel, *,
                                case, budget, regime_name, rep, practical_margin=0.1, seed=0,
                                source_feat=None, cal_feat=None, regime=None, cap=None):
    """Compare pairwise proxy AP differences across multiple compliant weight solutions for the same Cal design.

    Includes L2 (Controlled_J), KL (Entropy_J), high-ESS J, convex mixtures, and (when source_feat/cal_feat/regime/cap
    are provided) predeclared directional feasible perturbations strictly satisfying the identical constraint set.
    """
    compliant = {}
    for name in ('Controlled_J', 'Entropy_J', 'Controlled_J_high_ESS_floor', 'Controlled_M', 'Entropy_M'):
        entry = candidates.get(name)
        if entry is not None and entry.get('fallback') == 'none' and entry.get('weights') is not None:
            compliant[name] = np.asarray(entry['weights'], float)
    # Add predeclared directional feasible perturbations inside the exact Controlled_J constraint set.
    n_directional = 0
    if (source_feat is not None and cal_feat is not None and regime is not None
            and cap is not None and cap.get('grid') and '1.0' in cap['grid']):
        q = reference(cal_feat)
        cal_gt_mean = float(np.mean(cal_feat['gt']))
        cal_zero_share = float(np.mean(cal_feat['gt'] == 0))
        joint_eps = float(cap['grid']['1.0'])
        gt = np.asarray(source_feat['gt'], float)
        gt_s = source_feat['blocks'].get('GT_S')
        small_share = (gt_s[:, 0] / np.maximum(gt, 1.0)) if (gt_s is not None and gt_s.shape[1] > 0) else np.zeros_like(gt)
        rng_dir = np.random.default_rng(int(seed) + 503)
        uniq_g, inv_g = np.unique(source_feat['groups'], return_inverse=True)
        grp_sign = rng_dir.choice(np.array([-1.0, 1.0]), size=len(uniq_g))[inv_g]
        directions = [
            ('dir_pos_gt_density', gt),
            ('dir_neg_gt_density', -gt),
            ('dir_pos_small_share', small_share),
            ('dir_neg_small_share', -small_share),
            ('dir_pos_group_split', grp_sign),
            ('dir_neg_group_split', -grp_sign),
        ]
        for dname, dvec in directions:
            wd = _solve_directional_feasible(source_feat, q, regime, cal_gt_mean, cal_zero_share, joint_eps, dvec)
            if wd is not None:
                compliant[dname] = wd
                n_directional += 1
    # Add convex interpolations between compliant J-family solutions (convexity preserves linear/L2 constraints).
    j_names = [k for k in ('Controlled_J', 'Entropy_J', 'Controlled_J_high_ESS_floor') if k in compliant]
    for a, b in combinations(j_names, 2):
        for alpha in (0.25, 0.5, 0.75):
            compliant[f'mix_{a}_{b}_{alpha:.2f}'] = alpha * compliant[a] + (1.0 - alpha) * compliant[b]
    if len(compliant) < 2:
        return []
    ap_by_w = {wname: _ap_map(source_packs, w, panel) for wname, w in compliant.items()}
    models = sorted(target_ap)
    rows = []
    for m1, m2 in combinations(models, 2):
        diffs = [ap_by_w[wn][m1] - ap_by_w[wn][m2] for wn in compliant
                 if np.isfinite(ap_by_w[wn].get(m1, np.nan)) and np.isfinite(ap_by_w[wn].get(m2, np.nan))]
        if len(diffs) < 2:
            continue
        arr = np.asarray(diffs, float)
        lo, hi = float(arr.min()), float(arr.max())
        tdiff = float(target_ap[m1] - target_ap[m2])
        rows.append({
            'case': case, 'budget': budget, 'regime': regime_name, 'rep': rep,
            'model_a': m1, 'model_b': m2, 'n_compliant_weights': len(diffs),
            'n_directional_feasible': n_directional,
            'proxy_diff_min': lo, 'proxy_diff_max': hi, 'proxy_diff_span': hi - lo,
            'crosses_zero': bool(lo <= 0.0 <= hi and (lo < 0.0 or hi > 0.0)),
            'crosses_practical_band': bool(lo < practical_margin and hi > -practical_margin and (hi - lo) >= practical_margin),
            'target_diff': tdiff,
            'target_within_observed_range': bool(lo <= tdiff <= hi),
            'scope': 'observed_feasible_sensitivity_range_not_global_extrema',
        })
    return rows


# --------------------------------------------------------------------------- 2. Active / stratified sampling 3x3
def _fit_ht_controlled_j(source_feat, sub_cal, ht_sub_w, regime):
    """Fit Controlled_J matching Source to Horvitz-Thompson weighted Cal composition."""
    from .optimization import capacity, solve_with_fallback
    ht_w = np.asarray(ht_sub_w, float)
    w_sum = float(ht_w.sum())
    if w_sum <= 0:
        return np.ones(len(source_feat['ids']), float), 'empty_ht_weights'
    q_ht = reference(sub_cal, ht_w)
    gt = np.asarray(sub_cal['gt'], float)
    cal_gt_mean = float((ht_w @ gt) / w_sum)
    cal_zero_share = float((ht_w @ (gt == 0).astype(float)) / w_sum)
    if cal_gt_mean <= 0:
        return np.ones(len(source_feat['ids']), float), 'cal_no_eligible_GT'
    cap = capacity(source_feat, q_ht, regime, cal_gt_mean, cal_zero_share)
    wm = cap['M']['weights']
    if cap['grid'] and '1.0' in cap['grid']:
        j = solve_with_fallback(source_feat, q_ht, regime, cal_gt_mean, cal_zero_share, cap['grid']['1.0'])
        if j.get('weights') is not None:
            return j['weights'], 'feasible_verified'
    if wm is not None:
        return wm, 'fallback_M'
    return np.ones(len(source_feat['ids']), float), 'fallback_Unweighted'


def active_sampling_2x2(source_feat, cal_feat, source_packs, cal_packs, target_ap, panel, regime, *,
                        case, budget, regime_name, reps=6, seed=17, cal_corr_kw=None):
    """Factorial design on shared unlabeled Cal pool:
    {Uniform, Stratified_PredDensity, Stratified_ModelDisagreement} x {DirectCal_HT, Controlled_J, CalResidualShrinkage},
    with exact known inclusion probabilities pi_i and Horvitz-Thompson correction for both direct and composition estimators.
    """
    n_cal = len(cal_feat['ids'])
    if n_cal < budget or budget < 16:
        return []
    rng = np.random.default_rng(seed)
    # Build label-free per-image signals from bank predictions on unlabeled Cal pool:
    # (1) Mean predicted detection density, (2) Across-model prediction-count std (model disagreement).
    per_model_counts = []
    for pack in cal_packs.values():
        offsets = pack.get('offsets')
        if offsets is not None and len(offsets) == n_cal + 1:
            per_model_counts.append(np.diff(offsets).astype(float))
        else:
            cnt = np.zeros(n_cal, float)
            found = False
            for cid in panel:
                key = f'all__c{int(cid)}_image'
                if key in pack:
                    found = True
                    ix = np.asarray(pack[key], int)
                    if len(ix):
                        cnt += np.bincount(ix, minlength=n_cal)[:n_cal]
            if found:
                per_model_counts.append(cnt)
    if per_model_counts:
        mat = np.vstack(per_model_counts)
        det_density = mat.mean(axis=0)
        det_disagree = mat.std(axis=0)
    else:
        det_density = np.zeros(n_cal, float)
        det_disagree = np.zeros(n_cal, float)
    strata_density = np.digitize(det_density, np.quantile(det_density, [0.33, 0.67]))
    strata_disagree = np.digitize(det_disagree, np.quantile(det_disagree, [0.33, 0.67]))

    def _draw_stratified(strata_vec):
        alloc = [int(round(budget * 0.25)), int(round(budget * 0.35)),
                 budget - int(round(budget * 0.25)) - int(round(budget * 0.35))]
        s_idx = []; s_w = np.zeros(n_cal, float)
        for st, k in enumerate(alloc):
            pool_st = np.flatnonzero(strata_vec == st)
            if len(pool_st) == 0:
                continue
            k_eff = min(k, len(pool_st))
            picked = rng.choice(pool_st, size=k_eff, replace=False)
            s_idx.extend(picked.tolist())
            s_w[picked] = len(pool_st) / float(k_eff)
        return np.sort(np.asarray(s_idx, int)), s_w

    from .strategies import cal_residual_shrinkage
    from .features import take as feat_take
    corr_kw = dict(cal_corr_kw or {'draws': 64, 'minimum_groups': 20, 'minimum_valid_draws': 15, 'max_shrinkage': 0.75})
    models = sorted(target_ap)
    task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
    rows = []
    for rep in range(reps):
        u_idx = np.sort(rng.choice(n_cal, size=budget, replace=False))
        u_w = np.zeros(n_cal, float); u_w[u_idx] = n_cal / float(budget)
        d_idx, d_w = _draw_stratified(strata_density)
        g_idx, g_w = _draw_stratified(strata_disagree)
        for samp_name, idx, ht_w in [
            ('Uniform', u_idx, u_w),
            ('Stratified_PredDensity', d_idx, d_w),
            ('Stratified_ModelDisagreement', g_idx, g_w),
        ]:
            direct_ap = _ap_map(cal_packs, ht_w, panel)
            sub_cal = feat_take(cal_feat, idx)
            ht_sub = ht_w[idx]
            wj, _ = _fit_ht_controlled_j(source_feat, sub_cal, ht_sub, regime)
            j_ap = _ap_map(source_packs, wj, panel)
            direct_ok = all(np.isfinite(list(direct_ap.values())))
            if direct_ok:
                _, shr_ap, _ = cal_residual_shrinkage(
                    cal_packs, direct_ap, j_ap, idx, sub_cal['groups'], panel,
                    seed + 100 * rep + 13, sample_weights=ht_sub, **corr_kw)
            else:
                shr_ap = j_ap
            for est_name, ap_est in [
                ('DirectCal_HT', direct_ap),
                ('Controlled_J', j_ap),
                ('CalResidualShrinkage', shr_ap),
            ]:
                util, _ = bank_utility(ap_est, target_ap, task)
                rows.append({
                    'case': case, 'budget': budget, 'regime': regime_name, 'rep': rep,
                    'sampling': samp_name, 'estimator': est_name, 'n_sampled': int(len(idx)),
                    'Score': util['Score'], 'Gap': util['Gap'], 'Regret': util['Regret'],
                    'MisSelectionRate': util['MisSelectionRate'],
                    'scope': 'shared_unlabeled_pool_3x3_with_HT_correction',
                })
    return rows


# --------------------------------------------------------------------------- 3. New architecture generalization
def new_architecture_generalization(per_model_rows, specs, target_ap, *, case, budget, regime_name):
    """Hold out each architecture family in turn as 'new' and evaluate frozen-weight predictions on new-vs-old pairs."""
    arch_of = {s['id']: s['architecture'] for s in specs}
    archs = sorted(set(arch_of.values()))
    if len(archs) < 2:
        return []
    by_m = defaultdict(lambda: defaultdict(dict))
    for r in per_model_rows:
        if r['budget'] != budget or r['regime'] != regime_name:
            continue
        by_m[r['method']][int(r['rep'])][r['model']] = float(r['proxy_AP'])
    rows = []
    for held_arch in archs:
        new_ms = [m for m, a in arch_of.items() if a == held_arch and m in target_ap]
        old_ms = [m for m, a in arch_of.items() if a != held_arch and m in target_ap]
        if not new_ms or not old_ms:
            continue
        for method in ('Unweighted', 'Controlled_M', 'Controlled_J', 'DirectCal'):
            if method not in by_m:
                continue
            gaps = []; flips = []
            for rep, ap in by_m[method].items():
                for nm in new_ms:
                    for om in old_ms:
                        if not (np.isfinite(ap.get(nm, np.nan)) and np.isfinite(ap.get(om, np.nan))):
                            continue
                        pdiff = ap[nm] - ap[om]
                        tdiff = target_ap[nm] - target_ap[om]
                        gaps.append(abs(pdiff - tdiff))
                        flips.append(float((pdiff > 0) != (tdiff > 0)))
            if gaps:
                rows.append({
                    'case': case, 'budget': budget, 'regime': regime_name,
                    'held_out_architecture': held_arch, 'method': method,
                    'n_new_vs_old_evals': len(gaps),
                    'new_vs_old_Gap_MAE': float(np.mean(gaps)),
                    'new_vs_old_rank_flip_rate': float(np.mean(flips)),
                    'scope': 'frozen_weights_zero_refit_cross_architecture_pair_test',
                })
    return rows


# --------------------------------------------------------------------------- 4. Eval split-half measurement stability
def eval_measurement_stability(eval_packs, eval_groups, panel, *, case, splits=10, practical_margin=0.1, seed=41):
    """Randomly split Eval groups into two disjoint halves and measure gap volatility vs 0.1 AP."""
    uniq = np.unique(eval_groups)
    if len(uniq) < 4:
        return []
    rng = np.random.default_rng(seed)
    models = sorted(eval_packs)
    pair_diffs = defaultdict(list)
    winner_agree = []
    for _ in range(splits):
        perm = rng.permutation(uniq)
        half_a = set(perm[:len(perm) // 2].tolist())
        wa = np.array([1.0 if g in half_a else 0.0 for g in eval_groups], float)
        wb = 1.0 - wa
        apa = _ap_map(eval_packs, wa, panel)
        apb = _ap_map(eval_packs, wb, panel)
        if all(np.isfinite(list(apa.values()))) and all(np.isfinite(list(apb.values()))):
            winner_agree.append(float(max(apa, key=apa.get) == max(apb, key=apb.get)))
        for m1, m2 in combinations(models, 2):
            if np.isfinite(apa[m1]) and np.isfinite(apa[m2]) and np.isfinite(apb[m1]) and np.isfinite(apb[m2]):
                pair_diffs[(m1, m2)].append(abs((apa[m1] - apa[m2]) - (apb[m1] - apb[m2])))
    rows = []
    for (m1, m2), vals in pair_diffs.items():
        arr = np.asarray(vals, float)
        rows.append({
            'case': case, 'model_a': m1, 'model_b': m2, 'n_splits': len(vals),
            'split_half_abs_gap_diff_mean': float(arr.mean()),
            'split_half_abs_gap_diff_std': float(arr.std()),
            'ratio_to_practical_margin': float(arr.mean() / practical_margin),
            'winner_agreement_rate': float(np.mean(winner_agree)) if winner_agree else np.nan,
            'scope': 'eval_group_split_half_measurement_noise_diagnostic',
        })
    return rows


# --------------------------------------------------------------------------- 5. TIDE-style pair error attribution
def pair_error_attribution(source_packs, w_m, w_j, target_ap, panel, *, case, budget, regime_name):
    """Select best-improved, worst-degraded, and median J-vs-M pairs and attribute weighted TP/FP/FN shifts."""
    ap_m = _ap_map(source_packs, w_m, panel)
    ap_j = _ap_map(source_packs, w_j, panel)
    pairs = []
    for m1, m2 in combinations(sorted(target_ap), 2):
        td = target_ap[m1] - target_ap[m2]
        em = abs((ap_m[m1] - ap_m[m2]) - td)
        ej = abs((ap_j[m1] - ap_j[m2]) - td)
        if np.isfinite(em) and np.isfinite(ej):
            pairs.append((ej - em, m1, m2, em, ej))
    if not pairs:
        return []
    pairs.sort(key=lambda x: x[0])
    chosen = [('most_improved', pairs[0]), ('median', pairs[len(pairs) // 2]), ('most_degraded', pairs[-1])]

    def _pack_error_rates(pack, w):
        w = np.asarray(w, float)
        w_gt = w_tp = w_fp = 0.0
        for cid in panel:
            base = f'all__c{int(cid)}_'
            if base + 'gt' not in pack:
                continue
            w_gt += float(pack[base + 'gt'] @ w)
            img_ix = pack[base + 'image']
            if len(img_ix):
                wi = w[img_ix]
                # Use IoU=0.50 (row 0) for TIDE-style TP/FP/FN summary
                w_tp += float(pack[base + 'tp'][0] @ wi)
                w_fp += float(pack[base + 'fp'][0] @ wi)
        return {'weighted_gt': w_gt, 'weighted_tp': w_tp, 'weighted_fp': w_fp, 'weighted_fn': max(0.0, w_gt - w_tp)}

    rows = []
    seen = set()
    for tag, (delta, m1, m2, em, ej) in chosen:
        if (tag, m1, m2) in seen:
            continue
        seen.add((tag, m1, m2))
        e1m, e1j = _pack_error_rates(source_packs[m1], w_m), _pack_error_rates(source_packs[m1], w_j)
        e2m, e2j = _pack_error_rates(source_packs[m2], w_m), _pack_error_rates(source_packs[m2], w_j)
        rows.append({
            'case': case, 'budget': budget, 'regime': regime_name, 'selection_rule': tag,
            'model_a': m1, 'model_b': m2, 'Gap_M': float(em), 'Gap_J': float(ej), 'delta_Gap_J_minus_M': float(delta),
            'model_a_delta_FP': e1j['weighted_fp'] - e1m['weighted_fp'],
            'model_a_delta_FN': e1j['weighted_fn'] - e1m['weighted_fn'],
            'model_b_delta_FP': e2j['weighted_fp'] - e2m['weighted_fp'],
            'model_b_delta_FN': e2j['weighted_fn'] - e2m['weighted_fn'],
        })
    return rows


# --------------------------------------------------------------------------- 6. Leave-one-group-out influence
def group_influence_analysis(source_packs, source_groups, w_m, w_j, target_ap, panel, *,
                             case, budget, regime_name, max_groups=50, seed=7):
    """Fixed-weight leave-one-group-out sensitivity of (Gap_J - Gap_M)."""
    uniq = np.unique(source_groups)
    if len(uniq) < 3:
        return []
    rng = np.random.default_rng(seed)
    # Prioritize groups with highest J weight mass if there are more than max_groups.
    w_j = np.asarray(w_j, float); w_m = np.asarray(w_m, float)
    mass = [(float(w_j[source_groups == g].sum()), g) for g in uniq]
    mass.sort(key=lambda x: -x[0])
    check_groups = [g for _, g in mass[:max_groups]]
    models = sorted(target_ap)
    task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
    base_m, _ = bank_utility(_ap_map(source_packs, w_m, panel), target_ap, task)
    base_j, _ = bank_utility(_ap_map(source_packs, w_j, panel), target_ap, task)
    base_diff = base_j['Gap'] - base_m['Gap']
    rows = []
    for g in check_groups:
        mask = (source_groups != g).astype(float)
        um, _ = bank_utility(_ap_map(source_packs, w_m * mask, panel), target_ap, task)
        uj, _ = bank_utility(_ap_map(source_packs, w_j * mask, panel), target_ap, task)
        diff = uj['Gap'] - um['Gap']
        rows.append({
            'case': case, 'budget': budget, 'regime': regime_name, 'dropped_group': str(g),
            'group_weight_mass_J': float(w_j[source_groups == g].sum()),
            'base_J_minus_M_Gap': float(base_diff), 'loo_J_minus_M_Gap': float(diff),
            'influence_delta_Gap': float(diff - base_diff),
            'abs_influence': float(abs(diff - base_diff)),
        })
    rows.sort(key=lambda r: -r['abs_influence'])
    return rows


# --------------------------------------------------------------------------- 7. Secondary shift (Cal -> Eval mismatch)
def secondary_shift_sensitivity(source_feat, cal_feat, eval_feat, source_packs, eval_packs, panel, regime, *,
                                case, budget, regime_name, seed=29):
    """Compare same-density-stratum vs cross-density-stratum Cal -> Eval shift holding Source & detectors fixed."""
    from .strategies import fit_candidates
    from .features import take as feat_take
    cal_gt = np.asarray(cal_feat['gt'], float)
    eval_gt = np.asarray(eval_feat['gt'], float)
    med = float(np.median(eval_gt))
    cal_lo, cal_hi = np.flatnonzero(cal_gt <= med), np.flatnonzero(cal_gt > med)
    ev_lo, ev_hi = np.flatnonzero(eval_gt <= med), np.flatnonzero(eval_gt > med)
    if min(len(cal_lo), len(cal_hi), len(ev_lo), len(ev_hi)) < 20:
        return []
    rng = np.random.default_rng(seed)
    models = sorted(source_packs)
    task = [{'id': 'Complete_Bank', 'type': 'complete_bank', 'candidates': models}]
    rows = []
    for cal_tag, c_ix in [('low_density_Cal', cal_lo), ('high_density_Cal', cal_hi)]:
        k = min(budget, len(c_ix))
        sub_cal = feat_take(cal_feat, np.sort(rng.choice(c_ix, size=k, replace=False)))
        cand, _, _ = fit_candidates(source_feat, sub_cal, regime, seed=seed, include_extended=False)
        for ev_tag, e_ix in [('low_density_Eval', ev_lo), ('high_density_Eval', ev_hi)]:
            ew = np.zeros(len(eval_gt), float); ew[e_ix] = 1.0
            t_ap = _ap_map(eval_packs, ew, panel)
            if not all(np.isfinite(list(t_ap.values()))):
                continue
            shift_type = 'same_stratum' if cal_tag.split('_')[0] == ev_tag.split('_')[0] else 'cross_stratum_secondary_shift'
            for method in ('Unweighted', 'Controlled_M', 'Controlled_J'):
                p_ap = _ap_map(source_packs, cand[method]['weights'], panel)
                util, _ = bank_utility(p_ap, t_ap, task)
                rows.append({
                    'case': case, 'budget': k, 'regime': regime_name, 'cal_stratum': cal_tag,
                    'eval_stratum': ev_tag, 'shift_type': shift_type, 'method': method,
                    'Score': util['Score'], 'Gap': util['Gap'], 'Regret': util['Regret'],
                })
    return rows


# --------------------------------------------------------------------------- Orchestrator
def run_extended_experiments(out, case, config, f, source_packs, cal_packs, eval_packs, specs,
                             target_ap, per_model_rows, primary_c, primary_regime_name, primary_regime,
                             *, primary_cal=None, primary_cap=None):
    """Run all 7 extended experiments on the primary budget/regime and write CSV tables."""
    cfg = config.get('extended_experiments', {})
    if not cfg.get('enabled', True):
        return
    panel = config['cases'][case]['panel']
    B = int(config['primary_budget'])
    seed = int(config.get('seed', 17))
    margin = float(config.get('statistics', {}).get('minimum_practical_improvement_AP', {}).get('Gap', 0.1))
    cal_corr_kw = {k: v for k, v in config.get('cal_correction', {}).items()
                   if k in {'draws', 'minimum_groups', 'minimum_valid_draws', 'common_shift_shrinkage', 'max_shrinkage'}}

    if primary_c is not None:
        write_csv(out / 'FEASIBLE_WEIGHT_CONSISTENCY.csv',
                  feasible_weight_consistency(source_packs, target_ap, primary_c, panel,
                                              case=case, budget=B, regime_name=primary_regime_name, rep=0,
                                              practical_margin=margin, seed=seed,
                                              source_feat=f['Source'], cal_feat=primary_cal,
                                              regime=primary_regime, cap=primary_cap))
        wm = primary_c['Controlled_M']['weights']; wj = primary_c['Controlled_J']['weights']
        write_csv(out / 'PAIR_ERROR_ATTRIBUTION.csv',
                  pair_error_attribution(source_packs, wm, wj, target_ap, panel,
                                         case=case, budget=B, regime_name=primary_regime_name))
        write_csv(out / 'GROUP_INFLUENCE_ANALYSIS.csv',
                  group_influence_analysis(source_packs, f['Source']['groups'], wm, wj, target_ap, panel,
                                           case=case, budget=B, regime_name=primary_regime_name,
                                           max_groups=int(cfg.get('max_influence_groups', 30)), seed=seed))
    write_csv(out / 'ACTIVE_SAMPLING_2X2.csv',
              active_sampling_2x2(f['Source'], f['Cal'], source_packs, cal_packs, target_ap, panel,
                                  primary_regime, case=case, budget=B, regime_name=primary_regime_name,
                                  reps=int(cfg.get('active_2x2_reps', 6)), seed=seed + 19,
                                  cal_corr_kw=cal_corr_kw or None))
    write_csv(out / 'NEW_ARCHITECTURE_GENERALIZATION.csv',
              new_architecture_generalization(per_model_rows, specs, target_ap,
                                              case=case, budget=B, regime_name=primary_regime_name))
    write_csv(out / 'EVAL_MEASUREMENT_STABILITY.csv',
              eval_measurement_stability(eval_packs, f['Eval']['groups'], panel,
                                         case=case, splits=int(cfg.get('eval_split_half_reps', 8)),
                                         practical_margin=margin, seed=seed + 41))
    write_csv(out / 'SECONDARY_SHIFT_SENSITIVITY.csv',
              secondary_shift_sensitivity(f['Source'], f['Cal'], f['Eval'], source_packs, eval_packs,
                                          panel, primary_regime, case=case, budget=B,
                                          regime_name=primary_regime_name, seed=seed + 29))
