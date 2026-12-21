"""Declared weighting & modern baselines: IW, IPF, Entropy Balancing, OT-Sinkhorn, Hybrid, KMM, DC-IW, PPI/OptVar."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from .optimization import (
    distribution, reference, capacity, solve_with_fallback,
    solve_high_ess_floor_j, solve_entropy, solve_hybrid_meta_feat, MARGINALS
)
from .metrics import select_policy, weighted_ap
from .statistics import group_multiplicities
from .io import identity
from .weights import box_normalize, image_bounds, project_box_sum


def _project_box_sum(v,lo,hi,target_sum):
    return project_box_sum(v,(lo,hi),target_sum)


def zero_gt_only_weights(features,zero_share,clip):
    """Ablation baseline: match only the zero-GT background image share; keep positive-GT images uniform."""
    z=np.asarray(features['gt'])==0;n=len(z)
    if zero_share is None or not z.any() or z.all():
        return np.ones(n)
    lo,hi=(np.broadcast_to(np.asarray(x,float),(n,)) for x in clip)
    out=np.empty(n)
    out[z]=_project_box_sum(np.ones(int(z.sum())),lo[z],hi[z],n*float(zero_share))
    out[~z]=_project_box_sum(np.ones(int((~z).sum())),lo[~z],hi[~z],n*(1.0-float(zero_share)))
    return out


def importance_weights(features,q,joint,clip,zero_share=None):
    blocks=['GT_joint'] if joint else list(MARGINALS)
    raw=np.ones(len(features['ids']))
    for key in blocks:
        B=features['blocks'][key];p=distribution(B,np.ones(len(B)))
        if float(q[key][p<=0].sum())>1e-10:
            raise ValueError('unsupported_target_mass:'+key)
        ratios=np.divide(q[key],p,out=np.zeros_like(p),where=p>0)
        den=B.sum(1)
        adjustment=np.divide(B@ratios,den,out=np.ones(len(B)),where=den>0)
        raw*=np.maximum(adjustment,0.)**(1./len(blocks))
    if zero_share is None:
        return box_normalize(raw,clip)
    z=np.asarray(features['gt'])==0;n=len(z)
    lo,hi=(np.broadcast_to(np.asarray(x,float),(n,)) for x in clip)
    out=np.empty(n)
    for mask,target in [(z,n*zero_share),(~z,n*(1.-zero_share))]:
        out[mask]=box_normalize(raw[mask],(lo[mask],hi[mask]),target_sum=target)
    return out


def ipf_marginal_weights(features,q,clip,zero_share=None,*,max_iter=40,tol=1e-5):
    """Iterative Proportional Fitting (raking) over declared marginals + box bounds."""
    n=len(features['ids'])
    for key in MARGINALS:
        p0=distribution(features['blocks'][key],np.ones(n))
        if float(q[key][p0<=0].sum())>1e-10:
            raise ValueError('unsupported_target_mass:'+key)
    w=np.ones(n,float)
    z=np.asarray(features['gt'])==0
    lo,hi=(np.broadcast_to(np.asarray(x,float),(n,)) for x in clip)
    for _ in range(max_iter):
        prev=w.copy()
        for key in MARGINALS:
            B=features['blocks'][key];p=distribution(B,w)
            ratios=np.divide(q[key],p,out=np.ones_like(p),where=p>1e-12)
            den=B.sum(1)
            adj=np.divide(B@ratios,den,out=np.ones(n),where=den>0)
            w=w*np.clip(adj,1e-4,1e4)
        if zero_share is not None:
            for mask,target in [(z,n*zero_share),(~z,n*(1.-zero_share))]:
                if mask.any():
                    w[mask]=box_normalize(np.maximum(w[mask],0.),(lo[mask],hi[mask]),target_sum=target)
        else:
            w=box_normalize(np.maximum(w,0.),clip)
        if float(np.max(np.abs(w-prev)))<=tol:
            break
    return w


def sinkhorn_ot_weights(source,cal,clip,*,eps=0.1,tau=1.0,max_iter=120,tol=1e-6):
    """Semi-relaxed entropic Optimal Transport weights in visual embedding space.

    Fixes target marginal to uniform over Cal and adapts source marginal w = n * P 1
    under KL relaxation tau, then applies declared box normalization.
    """
    X=np.asarray(source,float);Y=np.asarray(cal,float);n=len(X);m=len(Y)
    # Cosine cost in [0, 2] for L2-normalized embeddings
    Xn=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    Yn=Y/np.maximum(np.linalg.norm(Y,axis=1,keepdims=True),1e-12)
    C=np.clip(1.0-Xn@Yn.T,0.0,2.0)
    K=np.exp(-C/max(float(eps),1e-4))
    K=np.maximum(K,1e-300)
    a=np.full(n,1.0/n);b=np.full(m,1.0/m)
    u=np.ones(n);v=np.ones(m)
    power=float(tau)/(float(tau)+float(eps))
    for _ in range(max_iter):
        u_prev=u
        Kv=np.maximum(K@v,1e-300)
        u=(a/Kv)**power
        Ktu=np.maximum(K.T@u,1e-300)
        v=b/Ktu
        if float(np.max(np.abs(u-u_prev)))<=tol:
            break
    raw=n*(u*(K@v))
    if not np.isfinite(raw).all() or raw.sum()<=0:
        return None,'ot_sinkhorn_nonfinite'
    try:
        return box_normalize(np.maximum(raw,0.),clip),'feasible_verified_semi_relaxed_sinkhorn_ot'
    except ValueError:
        return None,'ot_sinkhorn_support_failure'


def domain_classifier_weights(source,cal,clip,seed,source_groups=None,cal_groups=None):
    """Out-of-fold source odds with class-prior correction; no Eval features."""
    source=np.asarray(source,float);cal=np.asarray(cal,float)
    X=np.vstack([source,cal]);y=np.r_[np.zeros(len(source),int),np.ones(len(cal),int)];prob=np.zeros(len(source))
    sg=np.arange(len(source)) if source_groups is None else source_groups;cg=np.arange(len(cal)) if cal_groups is None else cal_groups
    groups=np.array(['S:'+str(g) for g in sg]+['C:'+str(g) for g in cg])
    cv=StratifiedGroupKFold(2,shuffle=True,random_state=int(seed))
    for train,test in cv.split(X,y,groups):
        if len(np.unique(y[train]))<2:raise ValueError('Insufficient domain groups for classifier cross-fitting')
        clf=LogisticRegression(C=1.,max_iter=1000,random_state=int(seed));clf.fit(X[train],y[train]);use=test[test<len(source)]
        prob[use]=clf.predict_proba(X[use])[:,1]
    prob=np.clip(prob,1e-6,1-1e-6)
    return box_normalize(prob/(1-prob)*len(source)/len(cal),clip)


def kmm_weights(source,cal,clip,seed=17,nystrom_rank=256,max_iter=400,tol=1e-7):
    """Scalable RBF KMM via FISTA on exact capped-simplex projection."""
    X=np.asarray(source,float);Y=np.asarray(cal,float);n=len(X)
    from .weights import bounds_arrays
    lo,hi=bounds_arrays(clip,(n,),float(n))
    rng=np.random.default_rng(int(seed)+404)
    sx=X[rng.choice(n,size=min(500,n),replace=False)]
    sy=Y[rng.choice(len(Y),size=min(500,len(Y)),replace=False)]
    subset=np.vstack([sx,sy])
    distances=cdist(subset,subset,'sqeuclidean');positive=distances[distances>0]
    bandwidth=float(np.median(positive)) if len(positive) else 1.0
    inv_2bw=1.0/(2.0*max(bandwidth,1e-12))
    kappa=np.zeros(n,dtype=np.float64)
    for start in range(0,n,512):
        end=min(n,start+512)
        kappa[start:end]=n*np.exp(-cdist(X[start:end],Y,'sqeuclidean')*inv_2bw).mean(axis=1)
    if n<=1200:
        K=np.exp(-cdist(X,X,'sqeuclidean')*inv_2bw)
        K=(K+K.T)*0.5+1e-6*np.eye(n)
        v=np.ones(n)/np.sqrt(n)
        for _ in range(25):
            Kv=K@v;nv=float(np.linalg.norm(Kv))
            if nv<=1e-15:break
            v=Kv/nv
        L=max(float(v@(K@v))*1.05,1e-6)
        matvec=lambda w:K@w
        solver_tag='exact_fista_pgd'
    else:
        r=min(int(nystrom_rank),n)
        landmarks=X[rng.choice(n,size=r,replace=False)]
        C=np.exp(-cdist(X,landmarks,'sqeuclidean')*inv_2bw)
        W=np.exp(-cdist(landmarks,landmarks,'sqeuclidean')*inv_2bw)
        W=(W+W.T)*0.5
        eigvals,eigvecs=np.linalg.eigh(W)
        keep=eigvals>max(1e-10,float(eigvals.max())*1e-8)
        Z=C@(eigvecs[:,keep]*(1.0/np.sqrt(eigvals[keep]))[None,:])
        reg=1e-6
        v=np.ones(n)/np.sqrt(n)
        for _ in range(25):
            Kv=Z@(Z.T@v)+reg*v;nv=float(np.linalg.norm(Kv))
            if nv<=1e-15:break
            v=Kv/nv
        L=max(float(v@(Z@(Z.T@v)+reg*v))*1.05,1e-6)
        matvec=lambda w:Z@(Z.T@w)+reg*w
        solver_tag=f'nystrom{r}_fista_pgd'
    w=project_box_sum(np.ones(n),(lo,hi));y_vec=w.copy();t=1.0;step=1.0/L
    converged=False
    for _ in range(max_iter):
        grad=matvec(y_vec)-kappa
        w_next=_project_box_sum(y_vec-step*grad,lo,hi,float(n))
        diff=float(np.max(np.abs(w_next-w)))
        t_next=0.5*(1.0+np.sqrt(1.0+4.0*t*t))
        if np.dot(y_vec-w_next,w_next-w)>0:
            y_vec=w_next.copy();t=1.0
        else:
            y_vec=w_next+((t-1.0)/t_next)*(w_next-w);t=t_next
        w=w_next
        if diff<=tol:
            converged=True;break
    if not np.isfinite(w).all() or abs(w.sum()/n-1)>1e-6 or (w<lo-1e-6).any() or (w>hi+1e-6).any():
        return None,'postcheck_failed'
    return w,f'feasible_verified_{solver_tag}' if converged else f'feasible_maxiter_{solver_tag}'


def cal_residual_shrinkage(cal_packs,direct_scores,proxy_j_scores,cal_indices,cal_groups,panel,seed,*,
                           draws=128,minimum_groups=20,minimum_valid_draws=20,common_shift_shrinkage=True,max_shrinkage=0.75,
                           sample_weights=None,area='all'):
    """Empirical Cal-only shrinkage, not a PPI estimator or a JS dominance theorem.

    Complete shared bootstrap rows preserve across-model covariance. A small
    cluster count or missing class support triggers a recorded baseline fallback.
    """
    mids=sorted(direct_scores);fallback=dict(proxy_j_scores)
    def unavailable(reason,**extra):
        return dict(fallback),dict(fallback),{'status':reason,'correction_evaluable':False,
            'deployed_policy':'Controlled_J','fallback':'Controlled_J','minimum_groups':minimum_groups,
            'PPI_validity_or_JS_optimality_claimed':False,**extra}
    groups=np.asarray(cal_groups,str);idx=np.asarray(cal_indices,int)
    ng=len(np.unique(groups))
    if ng<minimum_groups:return unavailable('too_few_cal_groups',n_groups=ng)
    if not mids or not all(np.isfinite(direct_scores[m]) and np.isfinite(proxy_j_scores.get(m,np.nan)) for m in mids):
        return unavailable('nonfinite_fixed_panel_AP',n_groups=ng)
    n_pool=len(cal_packs[mids[0]]['image_ids'])
    if len(idx)!=len(groups):raise ValueError('Cal indices and groups are not aligned')
    sw=np.ones(len(idx),float) if sample_weights is None else np.asarray(sample_weights,float)
    if len(sw)!=len(idx):raise ValueError('Cal sample_weights and indices are not aligned')
    valid=[]
    for mult in group_multiplicities(groups,draws,int(seed)+913):
        w=np.zeros(n_pool,float);np.add.at(w,idx,mult*sw)
        values=[weighted_ap(cal_packs[m],w,area,panel)['ap'] for m in mids]
        if np.isfinite(values).all():valid.append(values)
    if len(valid)<minimum_valid_draws:
        return unavailable('insufficient_jointly_evaluable_bootstrap_draws',n_groups=ng,valid_draws=len(valid))
    boot=np.asarray(valid);cov=np.atleast_2d(np.cov(boot,rowvar=False,ddof=1))
    variances=np.maximum(np.diag(cov),0.);direct=np.array([direct_scores[m] for m in mids]);proxy=np.array([proxy_j_scores[m] for m in mids])
    residual=direct-proxy
    # A conservative empirical blend. The squared discrepancy is not an unbiased
    # estimate of squared proxy bias; no variance-optimality claim is made.
    alpha=np.divide(variances,variances+residual**2,out=np.ones_like(variances),where=variances+residual**2>1e-12)
    blended=alpha*proxy+(1-alpha)*direct
    common=float(residual.mean());centered=residual-common
    ones=np.ones(len(mids))/len(mids);common_variance=max(float(ones@cov@ones),0.)
    common_factor=common**2/(common**2+common_variance) if common**2+common_variance>1e-12 else 0.
    if not common_shift_shrinkage:common_factor=1.
    projection=np.eye(len(mids))-np.ones((len(mids),len(mids)))/len(mids)
    contrast_noise=max(float(np.trace(projection@cov@projection)),0.)
    contrast_energy=float(centered@centered)
    contrast_factor=min(float(max_shrinkage),max(0.,1.-contrast_noise/max(contrast_energy,1e-12)))
    corrected=proxy+common_factor*common+contrast_factor*centered
    clipped=int(np.count_nonzero((corrected<0)|(corrected>100)))
    corrected=np.clip(corrected,0.,100.)
    return dict(zip(mids,map(float,blended))),dict(zip(mids,map(float,corrected))),{
        'status':'ok','correction_evaluable':True,'n_groups':ng,'valid_draws':len(valid),'requested_draws':draws,
        'common_cal_delta':common,'common_shrinkage_factor':common_factor,'contrast_shrinkage_factor':contrast_factor,
        'mean_blend_alpha':float(alpha.mean()),'mean_cal_boot_var':float(variances.mean()),
        'common_variance':common_variance,'across_model_covariance':cov.tolist(),'fallback':'none',
        'AP_projection_interval':[0.,100.],'projected_model_count':clipped,
        'proxy_fit_uncertainty_in_covariance':False,'PPI_validity_or_JS_optimality_claimed':False}


def cal_debiased_ppi_and_optvar(*args,**kwargs):
    """Compatibility entry point; results are empirical shrinkage, not PPI/optimal."""
    return cal_residual_shrinkage(*args,**kwargs)


def cal_residual_shrinkage_adaptive(cal_packs,direct_scores,proxy_j_scores,cal_indices,cal_groups,panel,seed,*,
                                    draws=128,minimum_groups=20,minimum_valid_draws=20,common_shift_shrinkage=True,
                                    c0=25.0,max_ceiling=1.0,sample_weights=None,area='all'):
    """Budget-adaptive residual shrinkage with exact theoretical ceiling gamma_max(G) = G / (G + c0) = 1 - c0/(c0 + G).

    Default max_ceiling=1.0 ensures exact alignment with Theorem 2 (gamma_max(G) -> 1 as G -> inf without any artificial
    sub-1 hard cap), while damping finite-sample variance at small G (e.g. c0=25 gives 0.719 at G=64, 0.837 at G=128,
    0.911 at G=256, 0.953 at G=512).
    """
    ng=len(np.unique(np.asarray(cal_groups,str)))
    gamma_max=min(float(max_ceiling),max(0.0,float(ng)/(float(c0)+max(ng,1))))
    blended,corrected,diag=cal_residual_shrinkage(
        cal_packs,direct_scores,proxy_j_scores,cal_indices,cal_groups,panel,seed,
        draws=draws,minimum_groups=minimum_groups,minimum_valid_draws=minimum_valid_draws,
        common_shift_shrinkage=common_shift_shrinkage,max_shrinkage=gamma_max,sample_weights=sample_weights,area=area)
    diag['adaptive_shrinkage']=True
    diag['adaptive_c0']=float(c0)
    diag['adaptive_max_ceiling']=float(max_ceiling)
    diag['adaptive_gamma_max']=float(gamma_max)
    return blended,corrected,diag


def cal_residual_shrinkage_joint_boot(source_feat,cal_feat,source_packs,cal_packs,direct_scores,proxy_j_scores,
                                      cal_indices,cal_groups,regime,panel,seed,*,draws=24,minimum_groups=20,
                                      minimum_valid_draws=10,max_shrinkage=0.75):
    """Joint group-bootstrap ablation that propagates source-weight refitting uncertainty into residual covariance."""
    from .features import take as feat_take
    mids=sorted(direct_scores);fallback=dict(proxy_j_scores)
    groups=np.asarray(cal_groups,str);idx=np.asarray(cal_indices,int)
    ng=len(np.unique(groups))
    if ng<minimum_groups or not mids or not all(np.isfinite(direct_scores[m]) and np.isfinite(proxy_j_scores.get(m,np.nan)) for m in mids):
        return dict(fallback),{'status':'too_few_cal_groups_or_nonfinite','correction_evaluable':False,
            'proxy_fit_uncertainty_in_covariance':True,'n_groups':ng}
    n_pool=len(cal_packs[mids[0]]['image_ids'])
    mults=group_multiplicities(groups,int(draws),int(seed)+9091)
    res_boot=[]
    for b in range(int(draws)):
        mult=mults[b]
        wcal=np.zeros(n_pool,float);np.add.at(wcal,idx,mult)
        d_b={m:weighted_ap(cal_packs[m],wcal,panel=panel)['ap'] for m in mids}
        if not all(np.isfinite(list(d_b.values()))):continue
        # Resample Cal indices with multiplicity and refit Controlled_J source weights
        rep_ix=np.repeat(idx,mult.astype(int))
        if len(rep_ix)<4:continue
        sub_c=feat_take(cal_feat,rep_ix)
        c_b,_,_=fit_candidates(source_feat,sub_c,regime,seed=int(seed)+b+1,include_extended=False)
        wj_b=c_b['Controlled_J']['weights']
        p_b={m:weighted_ap(source_packs[m],wj_b,panel=panel)['ap'] for m in mids}
        if all(np.isfinite(list(p_b.values()))):
            res_boot.append([d_b[m]-p_b[m] for m in mids])
    if len(res_boot)<minimum_valid_draws:
        return dict(fallback),{'status':'insufficient_joint_boot_draws','correction_evaluable':False,
            'proxy_fit_uncertainty_in_covariance':True,'valid_draws':len(res_boot)}
    boot=np.asarray(res_boot);cov=np.atleast_2d(np.cov(boot,rowvar=False,ddof=1))
    direct=np.array([direct_scores[m] for m in mids]);proxy=np.array([proxy_j_scores[m] for m in mids])
    residual=direct-proxy;common=float(residual.mean());centered=residual-common
    ones=np.ones(len(mids))/len(mids);common_var=max(float(ones@cov@ones),0.)
    common_factor=common**2/(common**2+common_var) if common**2+common_var>1e-12 else 0.
    proj=np.eye(len(mids))-np.ones((len(mids),len(mids)))/len(mids)
    contrast_noise=max(float(np.trace(proj@cov@proj)),0.)
    contrast_energy=float(centered@centered)
    contrast_factor=min(float(max_shrinkage),max(0.,1.-contrast_noise/max(contrast_energy,1e-12)))
    corrected=np.clip(proxy+common_factor*common+contrast_factor*centered,0.,100.)
    return dict(zip(mids,map(float,corrected))),{'status':'ok','correction_evaluable':True,'n_groups':ng,
        'valid_draws':len(res_boot),'requested_draws':draws,'common_shrinkage_factor':common_factor,
        'contrast_shrinkage_factor':contrast_factor,'proxy_fit_uncertainty_in_covariance':True}


def feature_candidates(source,cal,regime,source_embeddings,cal_embeddings,seed,*,cap=None,q=None):
    """Visual feature weighting baselines + Hybrid Metadata+Feature QP."""
    bounds=image_bounds(source,regime);unw=np.ones(len(source['ids']));candidates={}
    try:
        dcw=domain_classifier_weights(source_embeddings,cal_embeddings,bounds,seed,source['groups'],cal['groups'])
        candidates['DC_IW']={'weights':dcw,'status':'group_crossfit_domain_classifier','fallback':'none'}
    except ValueError as exc:
        candidates['DC_IW']={'weights':unw,'status':'insufficient_domain_groups','fallback':'Unweighted','message':str(exc)}
    wk,status=kmm_weights(source_embeddings,cal_embeddings,bounds,seed=seed)
    candidates['KMM']={'weights':unw if wk is None else wk,'status':status,'fallback':'Unweighted' if wk is None else 'none'}
    wot,ot_status=sinkhorn_ot_weights(source_embeddings,cal_embeddings,bounds)
    candidates['OT_Sinkhorn']={'weights':unw if wot is None else wot,'status':ot_status,'fallback':'Unweighted' if wot is None else 'none'}
    mean=float(np.mean(cal['gt']));zero=float(np.mean(cal['gt']==0))
    if mean>0 and cap is not None and cap.get('grid') and q is not None:
        hyb=solve_hybrid_meta_feat(source,q,regime,mean,zero,source_embeddings,cal_embeddings,cap['grid']['1.0'])
        wh=hyb['weights']
        candidates['Hybrid_MetaFeat_J']={'weights':unw if wh is None else wh,'status':hyb['status'],
            'fallback':'Controlled_J' if wh is None else 'none','solver':hyb}
    else:
        candidates['Hybrid_MetaFeat_J']={'weights':unw,'status':'common_constraints_not_achieved','fallback':'Unweighted'}
    return candidates


def fit_candidates(source,cal,regime,*,source_embeddings=None,cal_embeddings=None,seed=17,include_ess_ablation=False,include_extended=True):
    q=reference(cal);mean=float(np.mean(cal['gt']));zero=float(np.mean(cal['gt']==0));n=len(source['ids']);unw=np.ones(n)
    if mean<=0:
        names=['Unweighted','MarginalIW','JointIW','Controlled_M','Controlled_J']
        if include_extended:names+=['ZeroGT_Only','IPF_Marginal','Entropy_M','Entropy_J']
        if include_ess_ablation:names.append('Controlled_J_high_ESS_floor')
        c={k:{'weights':unw,'status':'cal_no_eligible_GT','fallback':'Unweighted'} for k in names}
        c['Unweighted']={'weights':unw,'status':'unweighted','fallback':'none'}
        if source_embeddings is not None:
            c.update({k:{'weights':unw,'status':'cal_no_eligible_GT','fallback':'Unweighted'} for k in ['DC_IW','KMM','OT_Sinkhorn','Hybrid_MetaFeat_J']})
        for name,entry in c.items():
            entry['fit_succeeded']=entry['fallback']=='none'
            entry['deployed_policy']=name if entry['fit_succeeded'] else entry['fallback']
            entry['fitted_weights_available']=entry['fit_succeeded']
            entry['fitted_weight_sha']=identity(entry['weights']) if entry['fit_succeeded'] else None
        return c,{'status':'cal_no_eligible_GT','M':{'weights':None},'grid':{},'low_dynamic_range':True},q
    candidates={'Unweighted':{'weights':unw,'status':'unweighted','fallback':'none'}}
    bounds=image_bounds(source,regime)
    for name,joint in [('MarginalIW',False),('JointIW',True)]:
        try:
            w=importance_weights(source,q,joint,bounds,zero_share=zero)
            candidates[name]={'weights':w,'status':'heuristic_IW_background_mass_matched','fallback':'none'}
        except ValueError as exc:
            candidates[name]={'weights':unw,'status':'IW_support_or_mass_failure','fallback':'Unweighted','message':str(exc)}
    cap=capacity(source,q,regime,mean,zero);m=cap['M'];wm=m['weights']
    candidates['Controlled_M']={'weights':unw if wm is None else wm,'status':m['status'],'fallback':'Unweighted' if wm is None else 'none','solver':m}
    if cap['grid']:
        j=solve_with_fallback(source,q,regime,mean,zero,cap['grid']['1.0']);wj=j['weights']
        candidates['Controlled_J']={'weights':candidates['Controlled_M']['weights'] if wj is None else wj,'status':j['status'],'fallback':'Controlled_M' if wj is None else 'none','solver':j}
    else:candidates['Controlled_J']={'weights':unw,'status':'common_constraints_not_achieved','fallback':'Unweighted'}
    if include_extended:
        try:
            wz=zero_gt_only_weights(source,zero,bounds)
            candidates['ZeroGT_Only']={'weights':wz,'status':'zero_gt_share_only_ablation','fallback':'none'}
        except ValueError as exc:
            candidates['ZeroGT_Only']={'weights':unw,'status':'zero_gt_share_infeasible','fallback':'Unweighted','message':str(exc)}
        try:
            wipf=ipf_marginal_weights(source,q,bounds,zero_share=zero)
            candidates['IPF_Marginal']={'weights':wipf,'status':'ipf_raking_converged','fallback':'none'}
        except ValueError as exc:
            candidates['IPF_Marginal']={'weights':unw,'status':'IPF_support_or_mass_failure','fallback':'Unweighted','message':str(exc)}
        em=solve_entropy(source,q,regime,mean,zero) if wm is not None else {'status':'common_constraints_not_achieved','weights':None,'optimal':False}
        wem=em['weights']
        candidates['Entropy_M']={'weights':unw if wem is None else wem,'status':em['status'],'fallback':'Unweighted' if wem is None else 'none','solver':em}
        if cap['grid'] and wem is not None:
            ej=solve_entropy(source,q,regime,mean,zero,cap['grid']['1.0']);wej=ej['weights']
            candidates['Entropy_J']={'weights':candidates['Entropy_M']['weights'] if wej is None else wej,'status':ej['status'],'fallback':'Entropy_M' if wej is None else 'none','solver':ej}
        else:
            candidates['Entropy_J']={'weights':unw,'status':'common_constraints_not_achieved','fallback':'Unweighted'}
    if include_ess_ablation:
        if wm is not None:
            je=solve_high_ess_floor_j(source,q,regime,mean,zero,wm)
            wje=je['weights']
            candidates['Controlled_J_high_ESS_floor']={'weights':candidates['Controlled_M']['weights'] if wje is None else wje,
                'status':je['status'],'fallback':'Controlled_M' if wje is None else 'none','solver':je}
        else:
            candidates['Controlled_J_high_ESS_floor']={'weights':unw,'status':'common_constraints_not_achieved','fallback':'Unweighted'}
    if source_embeddings is not None:
        fc=feature_candidates(source,cal,regime,source_embeddings,cal_embeddings,seed,cap=cap,q=q)
        if fc['Hybrid_MetaFeat_J']['fallback']=='Controlled_J':
            fc['Hybrid_MetaFeat_J']['weights']=candidates['Controlled_J']['weights']
        candidates.update(fc)
    for name,entry in candidates.items():
        entry['fit_succeeded']=entry['fallback']=='none'
        entry['deployed_policy']=name if entry['fallback']=='none' else entry['fallback']
        entry['fitted_weight_sha']=identity(entry['weights']) if entry['fit_succeeded'] else None
        entry['fitted_weights_available']=entry['fit_succeeded']
    return candidates,cap,q


def distances(candidates,source,q,kind):
    from .optimization import tv
    blocks=['GT_joint'] if kind=='joint' else list(MARGINALS)+['GT_joint']
    return {name:float(np.mean([tv(source['blocks'][key],row['weights'],q[key]) for key in blocks])) for name,row in candidates.items()}


def group_cv_choices(source,cal,regime,tie_order,*,seed=17,source_embeddings=None,cal_embeddings=None,fit_fn=None,fold_indices=None):
    """Same fit_candidates for half and full fits; supports caching and extended feature pool."""
    from .features import take
    groups=np.unique(cal['groups']);order=np.random.default_rng(seed).permutation(groups)
    has_feat=source_embeddings is not None and cal_embeddings is not None
    pools={'joint':list(tie_order),'balanced':list(tie_order)}
    if has_feat:pools['joint_feature_pool']=list(tie_order)+['DC_IW','KMM','OT_Sinkhorn','Hybrid_MetaFeat_J']
    if len(order)<4:return {kind:('Unweighted',{'status':'too_few_cal_groups'}) for kind in pools}
    halves=[np.asarray(ix,int) for ix in fold_indices] if fold_indices is not None else [np.flatnonzero(np.isin(cal['groups'],g)) for g in np.array_split(order,2)]
    if len(halves)!=2 or any(len(ix)==0 for ix in halves) or sorted(np.concatenate(halves).tolist())!=list(range(len(cal['ids']))):raise ValueError('Invalid frozen CV partition')
    if set(cal['groups'][halves[0]])&set(cal['groups'][halves[1]]):raise ValueError('CV groups overlap')
    checked={kind:{k:[] for k in cand_list} for kind,cand_list in pools.items()}
    for fold_idx,(fit_ix,check_ix) in enumerate([halves,halves[::-1]]):
        sub_cal=take(cal,fit_ix)
        sub_Xc=cal_embeddings[fit_ix] if has_feat else None
        if fit_fn is not None:
            fitted,_,_=fit_fn(source,sub_cal,regime,seed+fold_idx,source_embeddings if has_feat else None,sub_Xc)
        else:
            fitted,_,_=fit_candidates(source,sub_cal,regime,source_embeddings=source_embeddings if has_feat else None,cal_embeddings=sub_Xc,seed=seed+fold_idx)
        ref_check=reference(take(cal,check_ix))
        for kind,cand_list in pools.items():
            dist_kind='balanced' if kind=='balanced' else 'joint'
            pool_dict={k:fitted[k] for k in cand_list if k in fitted}
            d=distances(pool_dict,source,ref_check,dist_kind)
            for k in cand_list:checked[kind][k].append(d.get(k,np.nan))
    result={}
    for kind,values in checked.items():
        means={k:float(np.mean(v)) for k,v in values.items()};selected,audit=select_policy(means,pools[kind])
        result[kind]=(selected,{**audit,'fold1_images':len(halves[0]),'fold2_images':len(halves[1]),'fit_definition':'fit_candidates_identical_to_full','distances':means})
    return result


def group_cv_select(source,cal,regime,tie_order,kind,*,seed=17):
    return group_cv_choices(source,cal,regime,tie_order,seed=seed)[kind]


def pre_eval_composition_alignment_gate(
    *,
    source_small_count,
    source_large_count,
    cal_small_count,
    cal_large_count,
    j_feasible,
    cal_scores_obs,
    proxy_j_scores_obs,
    proxy_unw_scores_obs,
    flip_threshold=2.0,
    residual_ratio_threshold=0.70,
    eps=1e-4,
):
    """Deployable pre-eval routing gate using strictly Source + Cal quantities (zero Eval access).

    Decides whether Stage-1 joint composition matching (Controlled_J) should anchor Stage-2 residual
    shrinkage, or whether the protocol should safely route to the unweighted anchor (Unweighted).

    Rule 1 (Composition-Shift Trigger, Source + Cal GT counts only):
      Requires Stage-1 Controlled_J feasibility and Source-to-Cal large-vs-small odds flip
      R_flip = (p_cal_large / max(p_cal_small, eps)) / (p_src_large / max(p_src_small, eps)) >= flip_threshold.

    Rule 2 (Cal-Side Conditional-Invariance Alignment Check, Source proxy vs. Cal AP on observed panel):
      Requires centered between-model contrast residual energy on Cal to drop meaningfully under
      Controlled_J relative to Unweighted:
      rho_cal = ||P(AP_cal - AP_J)||_2^2 / ||P(AP_cal - AP_Unw)||_2^2 <= residual_ratio_threshold.
      When conditional invariance P(AP | N, S) breaks under severe appearance shift (e.g., from-scratch
      detectors on ExDark), Rule 2 catches the mismatch and routes safely to Unweighted.
    """
    src_tot = max(int(source_small_count) + int(source_large_count), 1)
    cal_tot = max(int(cal_small_count) + int(cal_large_count), 1)
    src_sm = float(source_small_count) / src_tot
    src_lg = float(source_large_count) / src_tot
    cal_sm = float(cal_small_count) / cal_tot
    cal_lg = float(cal_large_count) / cal_tot
    odds_src = src_lg / max(src_sm, float(eps))
    odds_cal = cal_lg / max(cal_sm, float(eps))
    flip_ratio = float(odds_cal / max(odds_src, float(eps)))
    rule1_pass = bool(j_feasible) and (flip_ratio >= float(flip_threshold))

    rho_cal = float('nan')
    e_j = float('nan')
    e_unw = float('nan')
    rule2_evaluable = False
    rule2_pass = False

    if cal_scores_obs is not None and proxy_j_scores_obs is not None and proxy_unw_scores_obs is not None:
        mids = sorted(set(cal_scores_obs) & set(proxy_j_scores_obs) & set(proxy_unw_scores_obs))
        if len(mids) >= 2:
            dc = np.array([cal_scores_obs[m] for m in mids], float)
            pj = np.array([proxy_j_scores_obs[m] for m in mids], float)
            pu = np.array([proxy_unw_scores_obs[m] for m in mids], float)
            if np.isfinite(dc).all() and np.isfinite(pj).all() and np.isfinite(pu).all():
                dj = (dc - pj) - float(np.mean(dc - pj))
                du = (dc - pu) - float(np.mean(dc - pu))
                e_j = float(dj @ dj)
                e_unw = float(du @ du)
                if e_unw > 1e-12:
                    rho_cal = float(e_j / e_unw)
                    rule2_evaluable = True
                    rule2_pass = bool(rho_cal <= float(residual_ratio_threshold))

    if not j_feasible:
        reason = 'stage1_infeasible_fallback'
        use_j = False
    elif not rule1_pass:
        reason = 'below_scale_flip_threshold'
        use_j = False
    elif not rule2_evaluable:
        # When Cal draw has zero evaluable classes, route safely to Unweighted rather than guessing.
        reason = 'cal_alignment_unevaluable'
        use_j = False
    elif not rule2_pass:
        reason = 'cal_alignment_rejected'
        use_j = False
    else:
        reason = 'gate_pass_use_J'
        use_j = True

    diag = {
        'uses_eval_labels': False,
        'j_feasible': bool(j_feasible),
        'flip_ratio_cal': flip_ratio,
        'flip_threshold': float(flip_threshold),
        'rule1_pass': bool(rule1_pass),
        'rho_cal': rho_cal,
        'e_j_cal': e_j,
        'e_unw_cal': e_unw,
        'residual_ratio_threshold': float(residual_ratio_threshold),
        'rule2_evaluable': bool(rule2_evaluable),
        'rule2_pass': bool(rule2_pass),
        'use_j': bool(use_j),
        'selected_anchor': 'Controlled_J' if use_j else 'Unweighted',
        'reason': reason,
    }
    return use_j, diag
