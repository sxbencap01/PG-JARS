"""Exact-denominator convex matching: L2, KL/Entropy Balancing, and Hybrid Metadata+Feature QP."""
from __future__ import annotations
import cvxpy as cp
import numpy as np
from scipy.sparse import csr_matrix
from .metrics import group_ess
from .weights import image_bounds, project_box_sum

MARGINALS=('image_N','GT_N','GT_S','GT_class')

def distribution(block,weights):
    mass=np.asarray(weights)@block;total=mass.sum()
    return mass/total if total>0 else np.full(block.shape[1],np.nan)

def tv(block,weights,q):
    p=distribution(block,weights);return float(np.abs(p-q).sum()/2) if np.isfinite(p).all() and np.isfinite(q).all() else np.nan

def reference(features,weights=None):
    w=np.ones(len(features['ids'])) if weights is None else np.asarray(weights,float)
    return {k:distribution(b,w) for k,b in features['blocks'].items()}

def constraints_for(w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon=None):
    n=len(features['ids']);blocks=features['blocks'];g=np.asarray(features['gt'],float)
    groups,inv=np.unique(features['groups'],return_inverse=True)
    G=csr_matrix((np.ones(n),(inv,np.arange(n))),shape=(len(groups),n))
    lo,hi=image_bounds(features,regime)
    rho_unw=group_ess(np.ones(n),features['groups'])['group_ESS_ratio']
    rho=min(float(regime['ess_ratio_min']),0.85*rho_unw) if rho_unw>0 else float(regime['ess_ratio_min'])
    conditions=[cp.sum(w)==n,w>=lo,w<=hi,cp.norm(G@w,2)<=n/np.sqrt(rho*len(groups))]
    cap=regime.get('max_group_share',regime.get('max_group_weight_share',1.))
    if cap is not None and cap<1:conditions.append(G@w<=cap*n)
    gmult=regime.get('max_group_weight_multiplier')
    if gmult is not None and float(gmult)>0:
        gsizes=np.asarray(G.sum(axis=1)).reshape(-1)
        conditions.append(G@w<=float(gmult)*gsizes)
    if cal_gt_mean<=0 or not np.isfinite(cal_gt_mean):raise ValueError('Calibration has no eligible GT mass')
    band=regime['gt_mean_relative_band'];zband=regime['zero_share_absolute_band']
    conditions += [g@w>=n*cal_gt_mean*(1-band),g@w<=n*cal_gt_mean*(1+band),
                   (g==0).astype(float)@w>=n*max(0.,cal_zero_share-zband),
                   (g==0).astype(float)@w<=n*min(1.,cal_zero_share+zband)]
    eps={k:float(v) for k,v in regime['marginal_tv'].items()}
    if joint_epsilon is not None:eps['GT_joint']=joint_epsilon
    for key,e in eps.items():
        B=blocks[key];den=B.sum(1)
        if not np.isfinite(q[key]).all():raise ValueError(f'Undefined calibration distribution: {key}')
        A=B-den[:,None]*q[key][None,:]
        conditions += [cp.norm1(A.T@w)<=2*e*(den@w),den@w>=1e-8]
    return conditions

def diagnose(w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon=None):
    w=np.asarray(w,float);n=len(w);g=features['gt'];lo,hi=image_bounds(features,regime);ess=group_ess(w,features['groups'])
    tvs={k:tv(b,w,q[k]) for k,b in features['blocks'].items()}
    mean=float(w@g/n);zero=float(w@(g==0)/n)
    rho_unw=group_ess(np.ones(n),features['groups'])['group_ESS_ratio']
    rho_eff=min(float(regime['ess_ratio_min']),0.85*rho_unw) if rho_unw>0 else float(regime['ess_ratio_min'])
    violation=[abs(w.sum()/n-1),max(0.,float(np.max(lo-w))),max(0.,float(np.max(w-hi))),max(0.,rho_eff-ess['group_ESS_ratio'])]
    violation += [max(0.,abs(mean/cal_gt_mean-1)-regime['gt_mean_relative_band']) if cal_gt_mean>0 else float('inf'),max(0.,abs(zero-cal_zero_share)-regime['zero_share_absolute_band'])]
    violation += [max(0.,tvs[k]-v) for k,v in regime['marginal_tv'].items()]
    if joint_epsilon is not None:violation.append(max(0.,tvs['GT_joint']-joint_epsilon))
    cap=regime.get('max_group_share',regime.get('max_group_weight_share',1.))
    violation.append(max(0.,ess['max_group_share']-(1. if cap is None else cap)))
    gmult=regime.get('max_group_weight_multiplier')
    if gmult is not None and float(gmult)>0:
        _,inv=np.unique(features['groups'],return_inverse=True)
        gsizes=np.bincount(inv).astype(float)
        gmass=np.bincount(inv,weights=w)
        violation.append(max(0.,float(np.max(gmass/np.maximum(gsizes,1.)-float(gmult)))))
    return {**ess,'tvs':tvs,'GT_per_image':mean,'zero_GT_share':zero,'max_normalized_violation':float(max(violation)),
            'clip_boundary_fraction':float(((abs(w-lo)<1e-5)|(abs(w-hi)<1e-5)).mean())}

def _finalize_solution(problem,w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon,tolerance,solver):
    result={'solver':solver,'solver_status':str(problem.status),'objective':problem.value,'iterations':problem.solver_stats.num_iters,
            'solve_time_seconds':problem.solver_stats.solve_time,'requested_tolerance':tolerance,'optimality_gap':'not_exposed_by_public_CVXPY_stats',
            'optimal':False,'weights':None}
    if problem.status in {cp.INFEASIBLE,cp.INFEASIBLE_INACCURATE}:
        result['status']='solver_reported_infeasible' if problem.status==cp.INFEASIBLE else 'infeasibility_unresolved'
        return result
    if w.value is None:result['status']='solver_unresolved';return result
    weights=np.asarray(w.value).reshape(-1)
    original=weights.copy()
    lo,hi=image_bounds(features,regime)
    if np.any(weights<lo) or np.any(weights>hi) or abs(weights.sum()-len(weights))>1e-10:
        weights=project_box_sum(weights,(lo,hi))
    result['numerical_repair_max_abs']=float(np.max(abs(weights-original)))
    diag=diagnose(weights,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon)
    result['diagnostics']=diag
    if diag['max_normalized_violation']>max(1e-6,100*tolerance):result['status']='postcheck_failed';return result
    result.update(status='feasible_verified',weights=weights,optimal=problem.status==cp.OPTIMAL)
    return result

def compiled_joint_problem(features,q,regime,mean,zero):
    n=len(features['ids']);w=cp.Variable(n);eps=cp.Parameter(nonneg=True,value=1.)
    p=cp.Problem(cp.Minimize(cp.sum_squares(w-1)/(2*n)),constraints_for(w,features,q,regime,mean,zero,eps))
    return p,w,eps

_compiled_joint_problem=compiled_joint_problem

def solve(features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon=None,*,tolerance=1e-8,solver='CLARABEL',_program=None):
    if _program is None:
        n=len(features['ids']);w=cp.Variable(n)
        problem=cp.Problem(cp.Minimize(cp.sum_squares(w-1)/(2*n)),constraints_for(w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon))
    else:
        problem,w,eps=_program;eps.value=1. if joint_epsilon is None else float(joint_epsilon)
    opts={'max_iter':300,'tol_gap_abs':tolerance,'tol_gap_rel':tolerance,'tol_feas':tolerance} if solver=='CLARABEL' else {'eps':tolerance,'max_iters':50000}
    try:problem.solve(solver=solver,**opts)
    except cp.error.SolverError as exc:return {'status':'solver_unresolved','weights':None,'optimal':False,'message':str(exc),'solver':solver}
    return _finalize_solution(problem,w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon,tolerance,solver)

def solve_with_fallback(features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon=None,*,_program=None):
    s=solve(features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon,_program=_program)
    if s['status'] not in {'feasible_verified','solver_reported_infeasible'}:
        s=solve(features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon,tolerance=1e-9,solver='SCS',_program=_program)
    return s

def solve_entropy(features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon=None,*,tolerance=1e-7):
    """Exact KL / Entropy Balancing (min sum w_i log w_i / n) under identical exact-denominator constraints."""
    n=len(features['ids']);w=cp.Variable(n,nonneg=True)
    # -entr(w) = w*log(w), convex on w >= 0 with 0*log(0)=0
    problem=cp.Problem(cp.Minimize(cp.sum(-cp.entr(w))/n),constraints_for(w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon))
    for solver,opts in [('CLARABEL',{'max_iter':300,'tol_gap_abs':tolerance,'tol_gap_rel':tolerance,'tol_feas':tolerance}),
                        ('SCS',{'eps':tolerance,'max_iters':50000})]:
        try:problem.solve(solver=solver,**opts)
        except cp.error.SolverError:continue
        res=_finalize_solution(problem,w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon,tolerance,solver)
        if res['status'] in {'feasible_verified','solver_reported_infeasible'}:
            return res
    return {'status':'solver_unresolved','weights':None,'optimal':False,'solver':'CLARABEL/SCS'}

def solve_hybrid_meta_feat(features,q,regime,cal_gt_mean,cal_zero_share,Xs,Xc,joint_epsilon=None,*,gamma=5.0,tolerance=1e-7):
    """Joint Metadata + Visual Feature Mean Matching QP (matches visual embeddings subject to metadata TV/ESS)."""
    n=len(features['ids']);w=cp.Variable(n)
    Xs=np.asarray(Xs,float);Xc=np.asarray(Xc,float)
    # Compress visual space via truncated SVD (<=32 dims) to keep QP compact & well-conditioned
    mean_c=Xc.mean(axis=0)
    if Xs.shape[1]>32:
        Xc_centered=Xs-Xs.mean(axis=0,keepdims=True)
        _,_,vt=np.linalg.svd(Xc_centered,full_matrices=False)
        basis=vt[:32].T
        Zs=Xs@basis;zc=mean_c@basis
    else:
        Zs=Xs;zc=mean_c
    obj=cp.sum_squares(w-1)/(2*n)+float(gamma)*cp.sum_squares((Zs.T@w)/n-zc)
    problem=cp.Problem(cp.Minimize(obj),constraints_for(w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon))
    for solver,opts in [('CLARABEL',{'max_iter':300,'tol_gap_abs':tolerance,'tol_gap_rel':tolerance,'tol_feas':tolerance}),
                        ('SCS',{'eps':tolerance,'max_iters':50000})]:
        try:problem.solve(solver=solver,**opts)
        except cp.error.SolverError:continue
        res=_finalize_solution(problem,w,features,q,regime,cal_gt_mean,cal_zero_share,joint_epsilon,tolerance,solver)
        if res['status'] in {'feasible_verified','solver_reported_infeasible'}:
            return res
    return {'status':'solver_unresolved','weights':None,'optimal':False,'solver':'CLARABEL/SCS'}

def capacity(features,q,regime,mean,zero,*,steps=14,width=.001):
    program=compiled_joint_problem(features,q,regime,mean,zero)
    m=solve_with_fallback(features,q,regime,mean,zero,_program=program)
    if m['weights'] is None:return {'status':'common_constraints_not_achieved','M':m,'grid':{},'history':[]}
    d=tv(features['blocks']['GT_joint'],m['weights'],q['GT_joint']);lower=0.;upper=d;history=[];unresolved=False
    for _ in range(steps):
        if upper-lower<=width:break
        eps=(lower+upper)/2
        s=solve_with_fallback(features,q,regime,mean,zero,eps,_program=program)
        history.append({'epsilon':eps,'status':s['status'],'solver':s['solver'],'lower_before':lower,'upper_before':upper})
        if s['weights'] is not None:upper=min(upper,tv(features['blocks']['GT_joint'],s['weights'],q['GT_joint']))
        elif s['status']=='solver_reported_infeasible':lower=eps
        else:unresolved=True;break
    endpoint=min(d,upper+2e-4)
    return {'status':'capacity_search_unresolved' if unresolved else 'numerical_bracket', 'M':m,'lower':lower,'upper':upper,
            'low_dynamic_range':d-endpoint<.01,'history':history,'grid':{str(lam):(1-lam)*d+lam*endpoint for lam in [0.,.25,.5,.75,1.]}}

def solve_high_ess_floor_j(features,q,regime,mean,zero,m_weights,*,steps=10,width=.002):
    m_ess=group_ess(m_weights,features['groups'])['group_ESS_ratio']
    matched_floor=max(float(regime['ess_ratio_min']),min(0.98*float(m_ess),0.999))
    matched_regime={**regime,'ess_ratio_min':matched_floor}
    cap=capacity(features,q,matched_regime,mean,zero,steps=steps,width=width)
    if not cap['grid']:
        return {'status':'high_ESS_floor_infeasible','weights':None,'optimal':False,'matched_ess_floor':matched_floor,'M_realized_ess_ratio':m_ess}
    j=solve_with_fallback(features,q,matched_regime,mean,zero,cap['grid']['1.0'])
    j['matched_ess_floor']=matched_floor;j['M_realized_ess_ratio']=m_ess;j['capacity_status']=cap['status']
    return j
