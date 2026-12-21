"""Descriptive stratum-weighted scores and specified-Oracle residual diagnostics.

Stratum identities are for a separate GT-weighted auxiliary score, not COCO all
AP. Oracle residuals do not identify irreducible conditional or causal effects.
"""
from __future__ import annotations
from itertools import combinations
import numpy as np
from .metrics import weighted_ap, bank_utility

STRATUM_AREAS = ('stratum_small', 'stratum_medium', 'stratum_large')

def stratum_score_diagnostics(case_name, source_packs, eval_packs, panel, model_specs, *, areas=STRATUM_AREAS):
    """Linear identity for a descriptive auxiliary score on shared, disjoint strata."""
    arch_of = {m['id']: m['architecture'] for m in model_specs}
    mids = [m['id'] for m in model_specs if m['id'] in source_packs and m['id'] in eval_packs]
    if not mids:
        return [], [], []
    n_src = len(source_packs[mids[0]]['image_ids'])
    n_ev = len(eval_packs[mids[0]]['image_ids'])
    w_src = np.ones(n_src, float); w_ev = np.ones(n_ev, float)

    # GT mass per (class, area) stratum is model-independent (from GT counts in pack)
    ref_s = source_packs[mids[0]]; ref_t = eval_packs[mids[0]]
    strata = [(cid, area) for cid in panel for area in areas]
    gt_s = np.array([float(ref_s[f'{a}__c{int(c)}_gt'].sum()) for c, a in strata], float)
    gt_t = np.array([float(ref_t[f'{a}__c{int(c)}_gt'].sum()) for c, a in strata], float)
    shared = (gt_s > 0) & (gt_t > 0)
    if not shared.any():
        return [], [], []
    p_s = np.zeros_like(gt_s); p_t = np.zeros_like(gt_t)
    p_s[shared] = gt_s[shared] / gt_s[shared].sum()
    p_t[shared] = gt_t[shared] / gt_t[shared].sum()

    stratum_rows = []; model_rows = []
    comp_by_m = {}; cond_by_m = {}; tot_by_m = {}
    for mid in mids:
        ap_s = np.full(len(strata), np.nan); ap_t = np.full(len(strata), np.nan)
        for idx, (cid, area) in enumerate(strata):
            if not shared[idx]:
                continue
            vs = weighted_ap(source_packs[mid], w_src, area=area, panel=[cid])
            vt = weighted_ap(eval_packs[mid], w_ev, area=area, panel=[cid])
            if vs['evaluable'] and vt['evaluable']:
                ap_s[idx] = vs['ap']; ap_t[idx] = vt['ap']
                stratum_rows.append({
                    'case': case_name, 'model': mid, 'architecture': arch_of.get(mid, 'unknown'),
                    'class': int(cid), 'scale_stratum': area,
                    'source_GT': int(gt_s[idx]), 'target_GT': int(gt_t[idx]),
                    'source_share': float(p_s[idx]), 'target_share': float(p_t[idx]),
                    'source_stratum_AP': float(ap_s[idx]), 'target_stratum_AP': float(ap_t[idx]),
                    'conditional_AP_shift_S_minus_T': float(ap_s[idx] - ap_t[idx]),
                    'composition_contribution': float((p_s[idx] - p_t[idx]) * ap_s[idx]),
                    'conditional_contribution': float(p_t[idx] * (ap_s[idx] - ap_t[idx])),
                })
        ok = shared & np.isfinite(ap_s) & np.isfinite(ap_t)
        if not ok.any():
            continue
        ps = p_s[ok] / p_s[ok].sum(); pt = p_t[ok] / p_t[ok].sum()
        # Exact Kitagawa identity:
        #   sum(ps*ap_s) - sum(pt*ap_t) = sum((ps - pt)*ap_s) + sum(pt*(ap_s - ap_t))
        # Also symmetric Shapley/Oaxaca midpoint form for robustness:
        #   comp_sym = sum((ps - pt) * 0.5*(ap_s + ap_t)), cond_sym = sum(0.5*(ps + pt) * (ap_s - ap_t))
        s_score = float(ps @ ap_s[ok]); t_score = float(pt @ ap_t[ok])
        total_shift = s_score - t_score
        comp_shift = float((ps - pt) @ ap_s[ok])
        cond_shift = float(pt @ (ap_s[ok] - ap_t[ok]))
        comp_sym = float((ps - pt) @ (0.5 * (ap_s[ok] + ap_t[ok])))
        cond_sym = float((0.5 * (ps + pt)) @ (ap_s[ok] - ap_t[ok]))
        denom_abs = abs(comp_sym) + abs(cond_sym)
        comp_by_m[mid] = comp_sym; cond_by_m[mid] = cond_sym; tot_by_m[mid] = total_shift
        model_rows.append({
            'case': case_name, 'model': mid, 'architecture': arch_of.get(mid, 'unknown'),
            'n_shared_strata': int(ok.sum()),
            'metric_scope': 'GT_weighted_stratum_AP_not_COCO_all_AP',
            'source_shared_GT_fraction': float(gt_s[ok].sum()/gt_s.sum()),
            'target_shared_GT_fraction': float(gt_t[ok].sum()/gt_t.sum()),
            'Source_COCO_all_AP': weighted_ap(source_packs[mid],w_src,panel=panel)['ap'] if 'all__c'+str(panel[0])+'_gt' in source_packs[mid] else None,
            'Target_COCO_all_AP': weighted_ap(eval_packs[mid],w_ev,panel=panel)['ap'] if 'all__c'+str(panel[0])+'_gt' in eval_packs[mid] else None,
            'stratum_weighted_Source_AP': s_score, 'stratum_weighted_Target_AP': t_score,
            'total_shift_S_minus_T': total_shift,
            'composition_shift_source_base': comp_shift,
            'conditional_shift_target_base': cond_shift,
            'composition_shift_symmetric': comp_sym,
            'conditional_shift_symmetric': cond_sym,
            'composition_abs_share': float(abs(comp_sym) / denom_abs) if denom_abs > 1e-12 else np.nan,
            'conditional_abs_share': float(abs(cond_sym) / denom_abs) if denom_abs > 1e-12 else np.nan,
            'identity_residual': float(abs(total_shift - (comp_sym + cond_sym))),
        })

    # Cross-model / cross-architecture divergence summary
    summary_rows = []
    valid_mids = [m for m in mids if m in tot_by_m]
    if len(valid_mids) >= 2:
        tot = np.array([tot_by_m[m] for m in valid_mids])
        comp = np.array([comp_by_m[m] for m in valid_mids])
        cond = np.array([cond_by_m[m] for m in valid_mids])
        a, b = np.array(list(combinations(range(len(valid_mids)), 2))).T
        # Pairwise gap error decomposition: (tot_a - tot_b) = (comp_a - comp_b) + (cond_a - cond_b)
        pair_tot = np.abs(tot[a] - tot[b]).mean()
        pair_comp = np.abs(comp[a] - comp[b]).mean()
        pair_cond = np.abs(cond[a] - cond[b]).mean()
        # Architecture-level conditional shift heterogeneity
        by_arch = {}
        for m in valid_mids:
            by_arch.setdefault(arch_of.get(m, 'unknown'), []).append(cond_by_m[m])
        arch_means = {k: float(np.mean(v)) for k, v in by_arch.items()}
        arch_spread = float(max(arch_means.values()) - min(arch_means.values())) if len(arch_means) >= 2 else 0.0
        summary_rows.append({
            'case': case_name, 'n_models': len(valid_mids), 'n_architectures': len(by_arch),
            'metric_scope':'GT_weighted_stratum_AP_not_COCO_all_AP; descriptive_not_causal',
            'mean_abs_total_shift': float(np.abs(tot).mean()),
            'mean_abs_composition_shift': float(np.abs(comp).mean()),
            'mean_abs_conditional_shift': float(np.abs(cond).mean()),
            'descriptive_score_composition_magnitude_share': float(np.abs(comp).mean() / (np.abs(comp).mean() + np.abs(cond).mean())) if (np.abs(comp).mean() + np.abs(cond).mean()) > 1e-12 else np.nan,
            'descriptive_score_conditional_magnitude_share': float(np.abs(cond).mean() / (np.abs(comp).mean() + np.abs(cond).mean())) if (np.abs(comp).mean() + np.abs(cond).mean()) > 1e-12 else np.nan,
            'total_CommonBias': float(tot.mean()), 'composition_CommonBias': float(comp.mean()), 'conditional_CommonBias': float(cond.mean()),
            'total_CenteredRMS': float(np.sqrt(np.mean((tot - tot.mean())**2))),
            'composition_CenteredRMS': float(np.sqrt(np.mean((comp - comp.mean())**2))),
            'conditional_CenteredRMS': float(np.sqrt(np.mean((cond - cond.mean())**2))),
            'pairwise_gap_total': float(pair_tot), 'pairwise_gap_composition': float(pair_comp), 'pairwise_gap_conditional': float(pair_cond),
            'descriptive_gap_composition_magnitude_share': float(pair_comp / (pair_comp + pair_cond)) if (pair_comp + pair_cond) > 1e-12 else np.nan,
            'descriptive_gap_conditional_magnitude_share': float(pair_cond / (pair_comp + pair_cond)) if (pair_comp + pair_cond) > 1e-12 else np.nan,
            'cross_arch_conditional_shift_spread_AP': arch_spread,
            'arch_mean_conditional_shifts': '; '.join(f'{k}:{v:.3f}' for k, v in sorted(arch_means.items())),
        })
    return stratum_rows, model_rows, summary_rows

def oracle_residual_decomposition(case_name, scenario, V_unw, V_oracle_m, V_oracle_j, T, tasks, model_specs):
    """Algebraic residual after a specified feasible policy; no irreducibility claim."""
    mids = [m['id'] for m in model_specs if m['id'] in V_unw and m['id'] in T]
    if len(mids) < 2:
        return None
    u_unw, _ = bank_utility(V_unw, T, tasks)
    u_om, _ = bank_utility(V_oracle_m, T, tasks)
    u_oj, _ = bank_utility(V_oracle_j, T, tasks)
    e_unw = np.array([V_unw[m] - T[m] for m in mids], float)
    e_recov = np.array([V_unw[m] - V_oracle_j[m] for m in mids], float)
    e_resid = np.array([V_oracle_j[m] - T[m] for m in mids], float)
    # Pairwise decomposition across all candidate pairs
    a, b = np.array(list(combinations(range(len(mids)), 2))).T
    gap_recov = float(np.abs(e_recov[a] - e_recov[b]).mean())
    gap_resid = float(np.abs(e_resid[a] - e_resid[b]).mean())
    score_unw = u_unw['Score']; score_oj = u_oj['Score']
    gap_unw = u_unw['Gap']; gap_oj = u_oj['Gap']
    return {
        'case': case_name, 'scenario': scenario, 'n_models': len(mids),
        'diagnostic_evaluable':True,'scope':'specified_Oracle_policy_residual_not_causal_or_irreducible',
        'Score_Unweighted': score_unw, 'Score_Oracle_M': u_om['Score'], 'Score_Oracle_J': score_oj,
        'Score_specified_policy_reduction_pct': float((score_unw - score_oj) / score_unw * 100.0) if score_unw > 1e-12 else np.nan,
        'Score_remaining_error_pct': float(score_oj / score_unw * 100.0) if score_unw > 1e-12 else np.nan,
        'Gap_Unweighted': gap_unw, 'Gap_Oracle_M': u_om['Gap'], 'Gap_Oracle_J': gap_oj,
        'Gap_specified_policy_reduction_pct': float((gap_unw - gap_oj) / gap_unw * 100.0) if gap_unw > 1e-12 else np.nan,
        'Gap_remaining_error_pct': float(gap_oj / gap_unw * 100.0) if gap_unw > 1e-12 else np.nan,
        'Regret_Unweighted': u_unw['Regret'], 'Regret_Oracle_M': u_om['Regret'], 'Regret_Oracle_J': u_oj['Regret'],
        'CommonBias_Unweighted': float(e_unw.mean()), 'CommonBias_Oracle_J_residual': float(e_resid.mean()),
        'CenteredRMS_Unweighted': float(np.sqrt(np.mean((e_unw - e_unw.mean())**2))),
        'CenteredRMS_Oracle_J_residual': float(np.sqrt(np.mean((e_resid - e_resid.mean())**2))),
        'pairwise_composition_component': gap_recov, 'pairwise_conditional_residual': gap_resid,
        'oracle_identity_max_err': float(np.max(np.abs(e_unw - (e_recov + e_resid)))),
    }
