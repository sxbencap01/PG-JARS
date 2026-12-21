"""Paired uncertainty with explicit estimands and no tail-proportion p-values."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math
import numpy as np
from scipy.stats import t as student_t, wilcoxon
from .io import cache_write, checked_cache, sha, identity
from .metrics import weighted_ap

def group_multiplicities(groups,draws,seed):
    unique,inv=np.unique(np.asarray(groups,str),return_inverse=True);rng=np.random.default_rng(seed)
    if not len(unique) or draws<1:raise ValueError('Bootstrap requires nonempty groups and positive draws')
    counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=draws)
    return counts[:,inv].astype(np.float64)

_WORKER_PACKS=None
def _init_target_worker(paths,area,panel):
    global _WORKER_PACKS
    _WORKER_PACKS={}
    for mid,p in paths.items():
        with np.load(p,allow_pickle=False) as z:
            keys=['image_ids','category_ids']+[f'{area}__c{c}_{field}' for c in panel for field in ['gt','image','tp','fp']]
            _WORKER_PACKS[mid]={k:z[k] for k in keys}

def _target_chunk(args):
    start,mult,area,panel=args
    return start,{mid:np.array([weighted_ap(pack,w,area,panel)['ap'] for w in mult]) for mid,pack in _WORKER_PACKS.items()}

def target_bootstrap(run,case,pack_paths,groups,panel,draws,seed,workers=1,area='all'):
    key={'kind':'shared_target_cluster_AP','packs':{k:sha(v) for k,v in pack_paths.items()},'groups':identity(list(map(str,groups))),
         'panel':panel,'draws':draws,'seed':seed,'area':area,'code_sha':sha(Path(__file__))}
    dest=run/'cache/statistics'/case/(area+'.npz');old=checked_cache(dest,key)
    if old is not None:return {k[3:]:v for k,v in old.items() if k.startswith('AP_')}
    mult=group_multiplicities(groups,draws,seed);out={mid:np.full(draws,np.nan) for mid in pack_paths}
    jobs=[(start,mult[start:start+16],area,panel) for start in range(0,draws,16)]
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers,initializer=_init_target_worker,initargs=({k:str(v) for k,v in pack_paths.items()},area,panel)) as pool:
            for start,chunk in pool.map(_target_chunk,jobs):
                for mid,v in chunk.items():out[mid][start:start+len(v)]=v
    else:
        _init_target_worker(pack_paths,area,panel)
        for job in jobs:
            start,chunk=_target_chunk(job)
            for mid,v in chunk.items():out[mid][start:start+len(v)]=v
    cache_write(dest,key,{'AP_'+k:v for k,v in out.items()});return out

def task_bootstrap(proxy,target_bs,tasks):
    """Target optimum is reselected for every draw; proxy identity stays fitted."""
    from itertools import combinations
    score=[];gap=[];regret=[];mis=[]
    for task in tasks:
        ids=task['candidates'];v=np.array([proxy.get(k,np.nan) for k in ids]);T=np.vstack([target_bs[k] for k in ids])
        if not np.isfinite(v).all():return {k:np.full(T.shape[1],np.nan) for k in ['Score','Gap','Regret','MisSelectionRate']}
        a,b=np.array(list(combinations(range(len(ids)),2))).T
        score.append(np.mean(np.abs(v[:,None]-T),axis=0))
        gap.append(np.mean(np.abs((v[a]-v[b])[:,None]-(T[a]-T[b])),axis=0))
        regret.append(np.max(T,axis=0)-T[int(np.argmax(v))]);mis.append((regret[-1]>.1).astype(float))
    return {'Score':np.mean(score,axis=0),'Gap':np.mean(gap,axis=0),'Regret':np.mean(regret,axis=0),'MisSelectionRate':np.mean(mis,axis=0)}

def hoeffding_mean_interval(samples,bound_width,alpha=.05):
    """Finite-Eval bounded Cal-design mean; not a target-population interval.

Requires independent random Cal-design draws with the same fixed algorithm.
Gap is in [0,200], Regret in [0,100]; paired differences double these widths.
"""
    x=np.asarray(samples,float)
    if not len(x) or not np.isfinite(x).all():return {'lower':np.nan,'upper':np.nan,'p_two_sided_bound':np.nan}
    mean=float(x.mean());radius=bound_width*math.sqrt(math.log(2/alpha)/(2*len(x)))
    p=min(1.,2*math.exp(-2*len(x)*(mean/bound_width)**2))
    return {'lower':mean-radius,'upper':mean+radius,'p_two_sided_bound':p}

def empirical_bernstein_interval(samples,bound_width,alpha=.05):
    """Maurer & Pontil (2009) variance-adaptive bounded finite-sample interval.

Strictly distribution-free for i.i.d. bounded paired differences in an interval
of width bound_width; adapts to observed Cal-design variance V_n.
"""
    x=np.asarray(samples,float);n=len(x)
    if n<2 or not np.isfinite(x).all():return {'lower':np.nan,'upper':np.nan,'p_two_sided_bound':np.nan,'sample_sd':np.nan}
    mean=float(x.mean());var=float(np.var(x,ddof=1));log_term=math.log(4./alpha)
    radius=math.sqrt(2.*var*log_term/n)+7.*bound_width*log_term/(3.*(n-1))
    # Exact inversion of sqrt(2*var*L/n) + (7*R/(3*(n-1)))*L = |mean| for L = ln(4/p)
    a=7.*bound_width/(3.*(n-1));b=math.sqrt(2.*var/n);c=abs(mean)
    if c<=0.:p=1.
    else:
        u=(-b+math.sqrt(b*b+4.*a*c))/(2.*a)
        L=u*u
        p=min(1.,4.*math.exp(-L))
    return {'lower':mean-radius,'upper':mean+radius,'p_two_sided_bound':p,'sample_sd':math.sqrt(var)}

def paired_t_interval(samples,alpha=.05):
    """Studentized paired t-interval across i.i.d. Cal-design draws (fixed Eval)."""
    x=np.asarray(samples,float);n=len(x)
    if n<2 or not np.isfinite(x).all():return {'lower':np.nan,'upper':np.nan,'p_two_sided':np.nan,'t_stat':np.nan}
    mean=float(x.mean());sd=float(np.std(x,ddof=1))
    if sd<=1e-15:
        return {'lower':np.nan,'upper':np.nan,'p_two_sided':1. if abs(mean)<=1e-15 else np.nan,
                't_stat':np.nan,'status':'degenerate_sample_normal_approximation_unavailable'}
    se=sd/math.sqrt(n);crit=float(student_t.ppf(1.-alpha/2.,df=n-1));tstat=mean/se
    p=float(2.*student_t.sf(abs(tstat),df=n-1))
    return {'lower':mean-crit*se,'upper':mean+crit*se,'p_two_sided':p,'t_stat':float(tstat)}

def sign_flip_permutation_p(samples,seed=17,max_draws=10000):
    """Paired sign-flip randomization test for zero mean under symmetry."""
    x=np.asarray(samples,float);n=len(x)
    if n<1 or not np.isfinite(x).all():return np.nan
    obs=abs(float(x.mean()))
    if obs<=1e-15:return 1.
    if n<=14:
        # Exact enumeration over all 2^n sign assignments
        bits=((np.arange(1<<n)[:,None]>>np.arange(n))&1)*2-1
        means=np.abs((bits@x)/n)
        return float(np.mean(means>=obs-1e-15))
    rng=np.random.default_rng(seed)
    signs=rng.choice(np.array([-1.,1.]),size=(max_draws,n))
    means=np.abs((signs@x)/n)
    return float((1+np.sum(means>=obs-1e-15))/(max_draws+1))

def _signed_rank_critical_k(n,alpha=.05):
    """Exact lower-tail critical index k (1-based) for Wilcoxon signed-rank sum W+."""
    if n<=60:
        max_sum=n*(n+1)//2
        dp=np.zeros(max_sum+1,dtype=np.float64);dp[0]=1.
        for r in range(1,n+1):
            dp[r:]+=dp[:-r]
        cdf=np.cumsum(dp)/dp.sum()
        # Largest index t with P(W+ <= t) <= alpha/2
        eligible=np.flatnonzero(cdf<=alpha/2.+1e-12)
        return int(eligible[-1]+1) if len(eligible) else 0
    mu=n*(n+1)/4.;sigma=math.sqrt(n*(n+1)*(2*n+1)/24.)
    from scipy.stats import norm
    return max(0,int(math.floor(mu-norm.ppf(1.-alpha/2.)*sigma)))

def wilcoxon_hodges_lehmann(samples,alpha=.05):
    """Nonparametric Wilcoxon signed-rank test and exact Hodges-Lehmann CI."""
    x=np.asarray(samples,float);n=len(x)
    if n<2 or not np.isfinite(x).all():return {'pseudomedian':np.nan,'lower':np.nan,'upper':np.nan,'p_two_sided':np.nan}
    # Walsh averages (x_i + x_j)/2 for all i <= j
    iu=np.triu_indices(n)
    walsh=np.sort(0.5*(x[iu[0]]+x[iu[1]]))
    hl=float(np.median(walsh))
    k=_signed_rank_critical_k(n,alpha)
    ties_or_zeros=bool(np.any(np.abs(x)<=1e-15) or len(np.unique(np.abs(x)))<n)
    status='exact_continuous_symmetric_location'
    if k<=0 or 2*k>len(walsh) or ties_or_zeros:
        lo,hi=np.nan,np.nan
        status='insufficient_n_for_finite_95CI' if k<=0 else 'ties_or_zeros_exact_CI_unavailable'
    else:lo,hi=float(walsh[k-1]),float(walsh[-k])
    nz=x[np.abs(x)>1e-15]
    if not len(nz):p=1.
    else:
        try:p=float(wilcoxon(nz,zero_method='wilcox',alternative='two-sided').pvalue)
        except ValueError:p=1.
    return {'pseudomedian':hl,'lower':lo,'upper':hi,'p_two_sided':p,'CI_status':status,
            'estimand':'symmetric_location_pseudomedian_not_unrestricted_mean',
            'p_method':'scipy_auto; ties_and_zeros_not_claimed_exact'}

def paired_summary(point_a,point_b,boot_a,boot_b,metric,seed,minimum_evaluable=.95,compute_sign_flip=True):
    a=np.asarray(point_a,float);b=np.asarray(point_b,float);A=np.asarray(boot_a,float);B=np.asarray(boot_b,float)
    if a.shape!=b.shape or A.shape!=B.shape or A.shape[0]!=len(a):raise ValueError('Paired design alignment mismatch')
    if not np.isfinite(a-b).all():return {'evaluable':False,'reason':'missing_Cal_design_utility'}
    diff=a-b;delta=A-B;valid=np.isfinite(delta).all(axis=0);rate=float(valid.mean());conditional=np.mean(delta[:,valid],axis=0)
    rng=np.random.default_rng(seed);cal_index=rng.integers(0,len(a),size=(len(a),int(valid.sum())))
    selected=delta[:,valid]
    twolevel=selected[cal_index,np.arange(selected.shape[1])[None,:]].mean(axis=0)
    onecal=selected[rng.integers(0,len(a),size=selected.shape[1]),np.arange(selected.shape[1])]
    width=2. if metric=='MisSelectionRate' else 400. if metric=='Gap' else 200.
    bounds=hoeffding_mean_interval(diff,width)
    eb=empirical_bernstein_interval(diff,width)
    pt=paired_t_interval(diff)
    whl=wilcoxon_hodges_lehmann(diff)
    sfp=sign_flip_permutation_p(diff,seed=seed+31) if compute_sign_flip else np.nan
    def interval(v):return np.quantile(v,[.025,.975]).tolist() if len(v) and rate>=minimum_evaluable else [np.nan,np.nan]
    return {'evaluable':rate>=minimum_evaluable,'point_difference':float(np.mean(diff)),'valid_target_draw_fraction':rate,
            'fixed_Cal_mean_target_boot_CI':interval(conditional),'Cal_design_mean_joint_boot_CI':interval(twolevel),
            'single_Cal_deployment_range':interval(onecal),
            'finite_Eval_Hoeffding':bounds,
            'finite_Eval_EmpiricalBernstein':eb,
            'finite_Eval_paired_t':pt,
            'finite_Eval_Wilcoxon_HL':whl,
            'finite_Eval_sign_flip_p':sfp,
            'bootstrap_inference_status':'empirical_interval_calibration_required; conditional_on_evaluable_target_draws',
            'bounded_inference_scope':'independent_Cal_design_mean_with_fixed_Source_CalPool_and_finite_Eval',
            'n_Cal_designs':len(a),'n_target_draws':A.shape[1],
            'paired_t_assumptions':'normal_differences_or_adequate_approximation; coverage_requires_calibration',
            'Wilcoxon_scope':'symmetric_location_not_unrestricted_mean','sign_flip_scope':'symmetric_differences_not_implied_by_random_Cal'}

def holm(values):
    p=np.asarray(values,float)
    if not np.isfinite(p).all():return np.full(len(p),np.nan)
    order=np.argsort(p,kind='stable');adjusted=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));out=np.empty(len(p));out[order]=adjusted;return out


def endpoint_observability(a, b):
    """Describe zero signal without substituting a different significance test."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape or not a.size or not np.isfinite(a-b).all():
        return {'status':'not_evaluable','signal_observed':False}
    d=a-b
    return {'status':'no_observed_contrast' if np.ptp(d)<=1e-15 and abs(d.mean())<=1e-15 else
                    'constant_nonzero_contrast_inference_unavailable' if np.ptp(d)<=1e-15 else 'variable_contrast',
            'signal_observed':bool(np.any(np.abs(d)>1e-15)), 'n_designs':len(a),
            'mean_difference':float(d.mean()),'sd_difference':float(d.std(ddof=1)) if len(d)>1 else None}


def paired_binary_test(a,b):
    """Exact McNemar test for independent paired Cal-design binary outcomes."""
    from scipy.stats import binomtest
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all():
        return {'status':'not_binary','p_two_sided':np.nan}
    worse=int(np.sum((a==1)&(b==0)));better=int(np.sum((a==0)&(b==1)))
    return {'status':'ok','worse_discordant_pairs':worse,'better_discordant_pairs':better,
            'p_two_sided':float(binomtest(worse,worse+better,.5).pvalue) if worse+better else 1.}


def summarize_calibration_verification(calibration_csv,*,procedure='Gap_paired_t_finite',nominal_coverage=.95,tolerance=.03,signed_off_by=None,protocol_sha=None,primary_test='paired_t'):
    """Build an auditable calibration verification artifact bound to protocol, test and simulation CSV."""
    import csv
    from pathlib import Path
    from .io import sha
    path=Path(calibration_csv)
    if not path.is_file():
        return {'status':'missing_calibration_csv','verified':False,'signed_off_by':signed_off_by,'procedure':procedure,
                'primary_test':primary_test,'protocol_sha':protocol_sha}
    with path.open(encoding='utf-8-sig') as stream:
        rows=[r for r in csv.DictReader(stream) if r.get('procedure')==procedure]
    if not rows:
        return {'status':'procedure_not_found','verified':False,'signed_off_by':signed_off_by,'procedure':procedure,
                'primary_test':primary_test,'protocol_sha':protocol_sha,
                'source_csv':path.name,'source_csv_sha256':sha(path)}
    coverages=[float(r['coverage']) for r in rows if r.get('coverage') not in {None,''} and np.isfinite(float(r['coverage']))]
    min_cov=min(coverages) if coverages else np.nan
    all_ok=bool(len(coverages)==len(rows) and np.isfinite(min_cov) and min_cov>=nominal_coverage-tolerance)
    signed=bool(signed_off_by and str(signed_off_by).strip())
    return {'status':'verified' if (all_ok and signed) else 'awaiting_signoff' if all_ok else 'coverage_below_tolerance',
            'verified':bool(all_ok and signed),'all_rows_within_tolerance':all_ok,
            'signed_off_by':str(signed_off_by).strip() if signed else None,
            'procedure':procedure,'primary_test':primary_test,'protocol_sha':protocol_sha,
            'n_rows':len(rows),'min_coverage':float(min_cov) if np.isfinite(min_cov) else None,
            'nominal_coverage':float(nominal_coverage),'tolerance':float(tolerance),
            'minimum_required_coverage':float(nominal_coverage-tolerance),
            'source_csv':path.name,'source_csv_sha256':sha(path)}


def primary_decision(rows, statistics, confirmation_status='unverified', calibration_verification=None, *, expected_protocol_sha=None, calibration_csv_path=None):
    """Frozen family, test and practical margin; never select a test by its p-value."""
    from pathlib import Path
    from .io import sha
    endpoints=statistics.get('primary_endpoints',['Gap'])
    test=statistics.get('primary_test','paired_t')
    prefix={'paired_t':'finite_Eval_paired_t','empirical_bernstein':'finite_Eval_EmpiricalBernstein',
            'hoeffding':'finite_Eval_Hoeffding'}[test]
    suffix='_p_two_sided' if test=='paired_t' else '_p_two_sided_bound'
    selected=[r for r in rows if r['metric'] in endpoints]
    if len(selected)!=len(endpoints) or {r['metric'] for r in selected}!=set(endpoints):
        return {'decision':'incomplete_primary_family','scientific_success':False},[]
    adjusted=holm([r.get(prefix+suffix,np.nan) for r in selected]);family=[]
    for row,p in zip(selected,adjusted):
        margin=float(statistics.get('minimum_practical_improvement_AP',{}).get(row['metric'],0.))
        upper=row.get(prefix+'_upper',np.nan)
        family.append({**row,'primary_test':test,'Holm_primary_p':float(p),
                       'minimum_practical_improvement_AP':margin,
                       'statistical_improvement':bool(np.isfinite(p) and p<=statistics.get('alpha',.05) and row['point_difference']<0),
                       'practical_improvement_supported':bool(np.isfinite(upper) and upper < -margin),
                       'sensitivity_tests_not_alternative_discoveries':True})
    improved=all(r['statistical_improvement'] for r in family)
    practical=all(r['practical_improvement_supported'] for r in family)
    # A new version is not evidence of an untouched, independent target.
    confirmed=confirmation_status=='independent_confirmation_verified'
    artifact_ok=False
    artifact_mismatch_reasons=[]
    if isinstance(calibration_verification,dict):
        base_ok=bool(calibration_verification.get('verified') is True and calibration_verification.get('all_rows_within_tolerance',True) is True and bool(calibration_verification.get('signed_off_by')))
        if not base_ok:artifact_mismatch_reasons.append('unverified_or_unsigned')
        expected_proc=f"{endpoints[0]}_{test}_finite" if len(endpoints)==1 else None
        if calibration_verification.get('primary_test') not in {None,test}:
            artifact_mismatch_reasons.append('primary_test_mismatch')
        if expected_proc and calibration_verification.get('procedure') not in {None,expected_proc}:
            artifact_mismatch_reasons.append('procedure_mismatch')
        if expected_protocol_sha is not None and calibration_verification.get('protocol_sha')!=expected_protocol_sha:
            artifact_mismatch_reasons.append('protocol_sha_mismatch')
        if calibration_csv_path is not None:
            cpath=Path(calibration_csv_path)
            if not cpath.is_file() or calibration_verification.get('source_csv_sha256')!=sha(cpath):
                artifact_mismatch_reasons.append('calibration_csv_sha_mismatch')
        artifact_ok=base_ok and not artifact_mismatch_reasons
    config_ok=bool(statistics.get('approximate_inference_calibration_verified',False))
    calibrated=test!='paired_t' or not statistics.get('calibration_required_for_approximate_inference',True) or config_ok or artifact_ok
    cal_source='not_required' if (test!='paired_t' or not statistics.get('calibration_required_for_approximate_inference',True)) else ('artifact' if artifact_ok else 'config' if config_ok else 'unverified')
    result={'decision':'improvement_supported_under_test_assumptions' if improved and practical else 'improvement_not_established',
            'primary_test':test,'primary_endpoints':endpoints,'statistical_improvement':improved,
            'practical_improvement_supported':practical,'scientific_success':improved and practical and confirmed and calibrated,
            'confirmation_status':confirmation_status,'independent_confirmation_verified':confirmed,
            'test_calibration_verified':calibrated,'calibration_verification_source':cal_source,
            'calibration_artifact_mismatch_reasons':artifact_mismatch_reasons,
            'scope':'fixed_finite_Eval_random_Cal_design_mean','Regret_secondary_not_a_joint_success_requirement':True,
            'approximate_test_coverage_requires_calibration':test=='paired_t'}
    return result,family
