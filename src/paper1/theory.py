"""Retrospective auxiliary-score decomposition and exact selection algebra.

Global AP is not a mixture of stratum AP. Observed remainders are retained.
Empirical triangle envelopes are not predictive theorems. ESS scales and ratios
are descriptive heuristics and never route policies.
"""
from __future__ import annotations
from itertools import combinations
import numpy as np
from .metrics import weighted_ap, group_ess
from .optimization import distribution, tv
from .decomposition import STRATUM_AREAS


def _stratum_matrix(packs, panel, areas=STRATUM_AREAS):
    mids = sorted(packs)
    if not mids:
        return [], [], np.zeros((0, 0)), np.zeros(0)
    ref = packs[mids[0]]
    n_img = len(ref['image_ids'])
    w = np.ones(n_img, float)
    strata = [(int(c), a) for c in panel for a in areas]
    gt = np.array([float(ref[f'{a}__c{c}_gt'].sum()) for c, a in strata], float)
    ap = np.full((len(mids), len(strata)), np.nan, float)
    for mi, mid in enumerate(mids):
        for si, (c, a) in enumerate(strata):
            if gt[si] <= 0:
                continue
            res = weighted_ap(packs[mid], w, area=a, panel=[c])
            if res['evaluable']:
                ap[mi, si] = res['ap']
    return mids, strata, ap, gt


def evaluate_theory_bounds(
    case_name,
    source_packs,
    eval_packs,
    source_feat,
    eval_feat,
    panel,
    model_specs,
    method_weights,
    method_proxies,
    target_ap,
):
    """Check observed identities; target information is never used for fitting."""
    mids = [m['id'] for m in model_specs if m['id'] in source_packs and m['id'] in eval_packs and m['id'] in target_ap]
    if len(mids) < 2:
        return [], []
    src_sub = {m: source_packs[m] for m in mids}
    ev_sub = {m: eval_packs[m] for m in mids}
    s_mids, strata, ap_s, gt_s = _stratum_matrix(src_sub, panel)
    _, _, ap_t, gt_t = _stratum_matrix(ev_sub, panel)
    idx_map = {m: i for i, m in enumerate(s_mids)}
    order = [idx_map[m] for m in mids]
    ap_s = ap_s[order]
    ap_t = ap_t[order]

    shared = (gt_s > 0) & (gt_t > 0) & np.isfinite(ap_s).all(axis=0) & np.isfinite(ap_t).all(axis=0)
    if not shared.any():
        return [], []
    ap_s_sh = ap_s[:, shared]
    ap_t_sh = ap_t[:, shared]
    q_stratum = gt_t[shared] / gt_t[shared].sum()

    # Per-model oscillation osc(f_m) and conditional shift Delta_cond_m
    osc_f = np.ptp(ap_s_sh, axis=1)
    cond_shift_m = (ap_s_sh - ap_t_sh) @ q_stratum

    # Pairwise differential oscillation osc(d_ab) and differential conditional shift |delta_cond_ab|
    a_idx, b_idx = np.array(list(combinations(range(len(mids)), 2))).T
    diff_stratum = ap_s_sh[a_idx] - ap_s_sh[b_idx]
    osc_d = np.ptp(diff_stratum, axis=1)
    delta_cond_ab = np.abs(cond_shift_m[a_idx] - cond_shift_m[b_idx])
    mean_osc_f = float(osc_f.mean())
    mean_osc_d = float(osc_d.mean())
    mean_abs_cond_m = float(np.abs(cond_shift_m).mean())
    mean_abs_delta_cond = float(delta_cond_ab.mean())

    # Retrospective target-dependent checks, never deployable risk guarantees.
    t_vec=np.array([float(target_ap[m]) for m in mids]);best_i=int(np.argmax(t_vec));best_t=float(t_vec[best_i])
    top2_margin=float(np.sort(t_vec)[-1]-np.sort(t_vec)[-2])
    n_src=len(source_feat['ids']);B_stratum=np.zeros((n_src,int(shared.sum())))
    for col,si in enumerate(np.flatnonzero(shared)):
        c,a=strata[int(si)];B_stratum[:,col]=source_packs[mids[0]][f'{a}__c{c}_gt']
    rows=[];diagnostics=[]
    for method,w in method_weights.items():
        if method not in method_proxies:continue
        v_vec=np.array([method_proxies[method].get(m,np.nan) for m in mids],float)
        if not np.isfinite(v_vec).all():continue
        w=np.asarray(w,float);mass=w@B_stratum
        if mass.sum()<=0:continue
        p_stratum=mass/mass.sum();delta=p_stratum-q_stratum
        comp=ap_s_sh@delta;cond=cond_shift_m
        # Remainder includes ranking aggregation, within-stratum reweighting and
        # unsupported mass. Observing it verifies an identity, not a risk bound.
        auxiliary_source=ap_s_sh@p_stratum;auxiliary_target=ap_t_sh@q_stratum
        remainder=(v_vec-auxiliary_source)-(t_vec-auxiliary_target)
        err=v_vec-t_vec;pair_error=err[a_idx]-err[b_idx]
        comp_pair=comp[a_idx]-comp[b_idx];cond_pair=cond[a_idx]-cond[b_idx]
        rem_pair=remainder[a_idx]-remainder[b_idx]
        distance=float(.5*np.abs(delta).sum())
        score_tv=float(np.mean(osc_f*distance));gap_tv=float(np.mean(osc_d*distance))
        score_total=score_tv+float(np.abs(cond).mean())+float(np.abs(remainder).mean())
        gap_total=gap_tv+float(np.abs(cond_pair).mean())+float(np.abs(rem_pair).mean())
        ess=group_ess(w,source_feat['groups']);gess=max(ess['group_ESS'],1e-9)
        heuristic_scale=float(mean_osc_d*np.sqrt(int(shared.sum())/(2*gess)))
        ratio=gap_tv/max(float(np.abs(cond_pair).mean())+heuristic_scale,1e-9)
        emp_gap=float(np.abs(pair_error).mean());emp_score=float(np.abs(err).mean())
        winner=int(np.argmax(v_vec));regret=max(0.,best_t-float(t_vec[winner]));error_range=float(np.ptp(err))
        row={'case':case_name,'method':method,'n_models':len(mids),'n_shared_strata':int(shared.sum()),
             'scope':'retrospective_observed_remainder_identity_not_predictive_bound',
             'target_information_required':True,'deployment_routing_allowed':False,
             'TV_Eval_stratum':distance,'group_ESS':ess['group_ESS'],'group_ESS_ratio':ess['group_ESS_ratio'],
             'empirical_Score':emp_score,'empirical_Gap':emp_gap,'empirical_Regret':regret,
             'Score_composition_TV_auxiliary_bound':score_tv,'Gap_composition_TV_auxiliary_bound':gap_tv,
             'Score_signed_composition_absolute_mean':float(np.abs(comp).mean()),
             'Gap_signed_composition_absolute_mean':float(np.abs(comp_pair).mean()),
             'Score_observed_remainder_absolute_mean':float(np.abs(remainder).mean()),
             'Gap_observed_remainder_absolute_mean':float(np.abs(rem_pair).mean()),
             'Score_observed_triangle_envelope':score_total,'Gap_observed_triangle_envelope':gap_total,
             'Gap_envelope_tightness':emp_gap/gap_total if gap_total>1e-12 else None,
             'Score_identity_max_error':float(np.max(np.abs(err-comp-cond-remainder))),
             'Gap_identity_max_error':float(np.max(np.abs(pair_error-comp_pair-cond_pair-rem_pair))),
             'ErrorRange_upper_bound':error_range,'TargetTop2Margin':top2_margin,
             'selection_algebra_bound_holds':bool(regret<=error_range+1e-8),
             'correct_selection_sufficient_condition':bool(error_range<top2_margin),
             'mean_osc_f':mean_osc_f,'mean_osc_d_pairwise':mean_osc_d,
             'heuristic_ESS_scale':heuristic_scale,'heuristic_ratio':ratio,
             'heuristic_scale_is_confidence_bound':False,'phase_transition_claimed':False}
        rows.append(row);diagnostics.append({k:row[k] for k in ['case','method','empirical_Gap','Gap_observed_triangle_envelope',
              'Gap_envelope_tightness','heuristic_ratio','heuristic_ESS_scale','scope','deployment_routing_allowed']})
    return rows,diagnostics
