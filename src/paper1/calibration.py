"""Known-truth clustered AP/selection simulation, including realistic finite-Source reweighting.

Includes three explicit simulation regimes:
  1. separated: analytic score-separated sanity control + exact binomial Cal expectation.
  2. overlap: TP~Uniform(0.4,1), FP~Uniform(0,0.6) overlapping scores + exact binomial Cal expectation.
  3. finite_source_reweight: realistic end-to-end pipeline simulation with finite Source (n=240),
     2-class multi-class AP, finite-Cal importance-reweighting with box clipping + fallback when
     a rare stratum is absent, and distance-based proxy selection against known population truth.
This diagnoses inference procedures, including Hoeffding, Empirical Bernstein, paired-t,
Wilcoxon/Hodges-Lehmann, conditional target bootstrap, and joint Cal+target bootstrap.
"""
import numpy as np
from scipy.stats import binom,binomtest
from .io import write_csv,write_json,read
from .metrics import bank_utility
from .statistics import task_bootstrap,paired_summary
from .strategies import box_normalize

def ap_from_rate(rate):
    r=np.asarray(rate,float)
    return np.where(r>0,np.minimum(101,np.floor(np.minimum(r,1)*100+1e-9)+1)/101*100,0.)

def population_ap(rate,score_mode):
    if score_mode=='separated':return ap_from_rate(rate)
    if score_mode not in {'overlap','finite_source_reweight'}:raise ValueError('Unknown simulation score law')
    p=np.asarray(rate,float);result=np.zeros_like(p)
    for i,value in enumerate(p.ravel()):
        if value<=0:continue
        recall=np.linspace(0,1,101);valid=recall<=value
        threshold=1-.6*recall[valid]/value
        fp=np.clip((.6-threshold)/.6,0,1)
        precision=np.divide(recall[valid],recall[valid]+fp,out=np.ones(valid.sum()),where=recall[valid]+fp>0)
        result.ravel()[i]=precision.sum()/101*100
    return result

def clustered_overlap_ap(tp_mass,gt_mass,tp_scores,fp_scores,multiplicity):
    """Vectorised COCO-101 precision envelope for grouped TP/FP with arbitrary weights."""
    G=len(gt_mass);W=np.asarray(multiplicity,float);score=np.r_[tp_scores,fp_scores];order=np.argsort(-score,kind='stable')
    image=np.r_[np.arange(G),np.arange(G)][order]
    TP=np.r_[tp_mass,np.zeros(G)][order,None]*W[:,image].T
    FP=np.r_[np.zeros(G),gt_mass][order,None]*W[:,image].T
    TP=np.cumsum(TP,axis=0);FP=np.cumsum(FP,axis=0);denom=(W@gt_mass)[None,:]
    recall=np.divide(TP,denom,out=np.zeros_like(TP),where=denom>0)
    precision=TP/np.maximum(TP+FP,np.finfo(float).eps);precision=np.maximum.accumulate(precision[::-1],axis=0)[::-1]
    result=np.zeros(W.shape[0])
    for b in range(W.shape[0]):
        if denom[0,b]<=0:result[b]=np.nan;continue
        ix=np.searchsorted(recall[:,b],np.linspace(0,1,101),side='left');good=ix<len(order);result[b]=precision[ix[good],b].sum()/101*100
    return result

def _utility(proxy,target):
    p=np.asarray(proxy,float);t=np.asarray(target,float)
    pairs=np.array([(0,1),(0,2),(1,2)])
    gap=float(np.abs((p[pairs[:,0]]-p[pairs[:,1]])-(t[pairs[:,0]]-t[pairs[:,1]])).mean())
    return np.array([gap,max(0.,float(t.max()-t[np.argmax(p)]))])

def exact_design_truth(proxies,target,B,target_mix):
    grid=np.linspace(0,1,len(proxies));counts=np.arange(B+1);selected=np.argmin(np.abs(grid[:,None]-counts[None,:]/B),axis=0)
    probabilities=binom.pmf(counts,B,target_mix);baseline=_utility(proxies[1],target)
    return np.sum(np.array([_utility(proxies[i],target)-baseline for i in selected])*probabilities[:,None],axis=0)

def formal_pipeline_weights(src_stratum,q_hat,budget,regime):
    """Use the production fitter on a declared two-scale synthetic metadata law.

    This includes its capacity constraints and fallback, but not image inference
    or every real conditional AP law. Source and Cal each have two classes and
    four GT/image; scale is the only varying composition block.
    """
    from .strategies import fit_candidates
    def feature(stratum):
        stratum=np.asarray(stratum,int);n=len(stratum);one=np.ones((n,1));S=np.eye(2)[stratum]*4
        return {'mode':'NS_only','ids':np.arange(n),'groups':np.array([str(i) for i in range(n)]),
                'gt':np.full(n,4.),'blocks':{'image_N':one,'GT_N':one*4,'GT_S':S,
                'GT_class':np.full((n,2),2.),'GT_joint':S}}
    k=int(round(float(q_hat)*budget));cal=np.r_[np.zeros(budget-k,int),np.ones(k,int)]
    candidates,_,_=fit_candidates(feature(src_stratum),feature(cal),regime)
    return candidates['Controlled_J']['weights'],candidates['Controlled_J']['fallback']


def _reweight_source_proxy(src_hit,src_size,src_tp_sc,src_fp_sc,src_stratum,q_hat,clip=(0.2,5.0),formal_regime=None,budget=64):
    """Finite-Source clipped importance reweighting for 2-class simulated bank."""
    n_src=len(src_stratum)
    p_src=np.array([np.mean(src_stratum==0),np.mean(src_stratum==1)],float)
    q_vec=np.array([1.-q_hat,q_hat],float)
    if formal_regime is not None:
        w,_=formal_pipeline_weights(src_stratum,q_hat,budget,formal_regime)
    elif p_src.min()<=0 or not np.isfinite(q_vec).all():
        w=np.ones(n_src)
    else:
        raw=np.where(src_stratum==0,q_vec[0]/p_src[0],q_vec[1]/p_src[1])
        w=box_normalize(raw,clip)
    # 2 classes averaged per model
    ap=np.zeros(3)
    for m in range(3):
        c0=clustered_overlap_ap(src_hit[0,m],src_size[0],src_tp_sc[0,m],src_fp_sc[0,m],w[None,:])[0]
        c1=clustered_overlap_ap(src_hit[1,m],src_size[1],src_tp_sc[1,m],src_fp_sc[1,m],w[None,:])[0]
        ap[m]=0.5*(c0+c1) if np.isfinite(c0) and np.isfinite(c1) else np.nan
    return ap

def _finite_source_design_truth_cached(proxy_by_k,unw_proxy,target,B,target_mix):
    """Exact binomial expectation over Cal counts k=0..B using precomputed proxy_by_k."""
    base=_utility(unw_proxy,target)
    probs=binom.pmf(np.arange(B+1),B,target_mix)
    acc=np.zeros(2)
    for k in range(B+1):
        if probs[k]<1e-12:continue
        acc+=probs[k]*(_utility(proxy_by_k[k],target)-base)
    return acc

def run_calibration(run,config,pilot=False):
    cfg=config['calibration'];outer=cfg['pilot_outer'] if pilot else cfg['outer'];draws=cfg['pilot_bootstrap'] if pilot else cfg['bootstrap']
    rng=np.random.default_rng(config['seed']+999);records=[]
    # Fixed proxy bank obtained from known two-stratum response functions.
    grid=np.linspace(0,1,5);qualities=np.array([[.82,.49],[.64,.71],[.43,.86]])
    # Second class with inverted architecture sensitivity for finite_source_reweight
    qualities_c2=np.array([[.76,.55],[.68,.66],[.48,.81]])
    tasks=[{'id':'simulation_bank','candidates':['m0','m1','m2']}]
    def as_dict(v):return {f'm{i}':float(x) for i,x in enumerate(v)}
    groups=list(cfg['groups'])
    if cfg.get('include_actual_external_group_count',True):
        for ext_case in ['coco_exdark','coco_voc2007','coco_bdd']:
            external=run/'datasets'/ext_case/'Eval.json.gz'
            if external.exists():
                actual=len({im['group_id'] for im in read(external)['images']})
                if actual not in groups and actual<=10000:
                    groups.append(actual)
    procs=['joint','conditional','bounded_finite','emp_bernstein_finite','paired_t_finite','wilcoxon_hl_finite']
    for G in groups:
        for target_mix in cfg['target_mixes']:
            for imbalanced in [False,True]:
                for score_mode in cfg.get('score_modes',['separated','overlap','finite_source_reweight']):
                    is_fsr=score_mode in {'finite_source_reweight','pipeline_metadata_reweight'}
                    formal_regime=config['regimes'][config['primary_regime']] if score_mode=='pipeline_metadata_reweight' else None
                    if not is_fsr:
                        proxies=np.array([population_ap(qualities[:,0]*(1-q)+qualities[:,1]*q,score_mode) for q in grid])
                        true_ap=population_ap(qualities[:,0]*(1-target_mix)+qualities[:,1]*target_mix,score_mode)
                        truth=exact_design_truth(proxies,true_ap,cfg['budget'],target_mix)
                    else:
                        # Fixed finite Source pool (n=180, source_mix=0.25) reweighted across Cal draws
                        n_src=180
                        src_stratum=(rng.random(n_src)<0.25).astype(int)
                        src_size=np.vstack([np.full(n_src,2),np.full(n_src,2)])
                        src_hit=np.zeros((2,3,n_src));src_tp_sc=rng.uniform(.4,1.,(2,3,n_src));src_fp_sc=rng.uniform(0,.6,(2,3,n_src))
                        for ci,Q in enumerate([qualities,qualities_c2]):
                            p_s=Q[:,src_stratum];src_hit[ci]=(rng.random((3,n_src))<p_s)*src_size[ci][None,:]
                        true_ap=0.5*(population_ap(qualities[:,0]*(1-target_mix)+qualities[:,1]*target_mix,'overlap')+
                                     population_ap(qualities_c2[:,0]*(1-target_mix)+qualities_c2[:,1]*target_mix,'overlap'))
                        # Baseline is genuinely unweighted, independently of the fitted policy.
                        unw_proxy=_reweight_source_proxy(src_hit,src_size,src_tp_sc,src_fp_sc,src_stratum,float(np.mean(src_stratum==1)))
                        # Cache proxy AP across all possible Cal counts k=0..B for this Source
                        proxy_by_k={}
                        for k in range(cfg['budget']+1):
                            ap_k=_reweight_source_proxy(src_hit,src_size,src_tp_sc,src_fp_sc,src_stratum,k/cfg['budget'],formal_regime=formal_regime,budget=cfg['budget'])
                            proxy_by_k[k]=ap_k if np.isfinite(ap_k).all() else unw_proxy
                        truth=_finite_source_design_truth_cached(proxy_by_k,unw_proxy,true_ap,cfg['budget'],target_mix)
                    coverage={f'{m}_{p}':[] for m in ['Gap','Regret'] for p in procs}
                    widths={k:[] for k in coverage};diagnostics={k:[] for k in coverage};margin=float(cfg.get('equivalence_margin_AP',.10))
                    def record_interval(key,lo,hi,truth_value,estimate):
                        valid=bool(np.isfinite([lo,hi,truth_value,estimate]).all())
                        coverage[key].append(valid and lo<=truth_value<=hi);widths[key].append(hi-lo if valid else np.nan)
                        diagnostics[key].append({'valid':valid,'null':abs(truth_value)<=1e-10,'reject_zero':valid and (lo>0 or hi<0),
                            'equivalent':valid and lo>-margin and hi<margin,'outside_equivalence':abs(truth_value)>=margin,
                            'truth':truth_value,'error':estimate-truth_value,'degenerate':valid and hi-lo<=1e-12})
                    for repetition in range(outer):
                        size=np.where(np.arange(G)%3==0,5,1) if imbalanced else np.full(G,2)
                        stratum=(rng.random(G)<target_mix).astype(int)
                        mult=rng.multinomial(G,np.full(G,1/G),size=draws)
                        if not is_fsr:
                            u=rng.random((3,G));p=qualities[:,stratum];hit=(u<p)*size[None,:];total=size.sum()
                            estimated=ap_from_rate(hit.sum(1)/total)
                            Tbs=ap_from_rate((hit@mult.T)/(mult@size)[None,:])
                            if score_mode=='overlap':
                                tp_scores=rng.uniform(.4,1,(3,G));fp_scores=rng.uniform(0,.6,(3,G))
                                estimated=np.array([clustered_overlap_ap(hit[m],size,tp_scores[m],fp_scores[m],np.ones((1,G)))[0] for m in range(3)])
                                Tbs=np.vstack([clustered_overlap_ap(hit[m],size,tp_scores[m],fp_scores[m],mult) for m in range(3)])
                        else:
                            # 2-class overlapping clustered target Eval
                            est_c=[];tbs_c=[]
                            for Q in [qualities,qualities_c2]:
                                hit=(rng.random((3,G))<Q[:,stratum])*size[None,:]
                                tp_scores=rng.uniform(.4,1,(3,G));fp_scores=rng.uniform(0,.6,(3,G))
                                est_c.append(np.array([clustered_overlap_ap(hit[m],size,tp_scores[m],fp_scores[m],np.ones((1,G)))[0] for m in range(3)]))
                                tbs_c.append(np.vstack([clustered_overlap_ap(hit[m],size,tp_scores[m],fp_scores[m],mult) for m in range(3)]))
                            estimated=0.5*(est_c[0]+est_c[1]);Tbs=0.5*(tbs_c[0]+tbs_c[1])
                        target_bs={f'm{i}':Tbs[i] for i in range(3)}
                        counts=rng.binomial(cfg['budget'],target_mix,size=cfg['Cal_designs'])
                        pa=[];pb=[];ba={m:[] for m in ['Gap','Regret']};bb={m:[] for m in ['Gap','Regret']}
                        if not is_fsr:
                            chosen=np.argmin(abs(grid[:,None]-counts[None,:]/cfg['budget']),axis=0)
                            for j in chosen:
                                a=as_dict(proxies[j]);b=as_dict(proxies[1]);ua,_=bank_utility(a,as_dict(estimated),tasks);ub,_=bank_utility(b,as_dict(estimated),tasks)
                                pa.append(ua);pb.append(ub);ab=task_bootstrap(a,target_bs,tasks);bb0=task_bootstrap(b,target_bs,tasks)
                                for metric in ba:ba[metric].append(ab[metric]);bb[metric].append(bb0[metric])
                            finite_truth=exact_design_truth(proxies,estimated,cfg['budget'],target_mix)
                        else:
                            b=as_dict(unw_proxy);ub,_=bank_utility(b,as_dict(estimated),tasks);bb0=task_bootstrap(b,target_bs,tasks)
                            for k in counts:
                                a=as_dict(proxy_by_k[int(k)]);ua,_=bank_utility(a,as_dict(estimated),tasks);ab=task_bootstrap(a,target_bs,tasks)
                                pa.append(ua);pb.append(ub)
                                for metric in ba:ba[metric].append(ab[metric]);bb[metric].append(bb0[metric])
                            finite_truth=_finite_source_design_truth_cached(proxy_by_k,unw_proxy,estimated,cfg['budget'],target_mix)
                        for mi,metric in enumerate(['Gap','Regret']):
                            result=paired_summary([x[metric] for x in pa],[x[metric] for x in pb],ba[metric],bb[metric],metric,int(rng.integers(0,2**31)),compute_sign_flip=False)
                            for suffix,key in [('joint','Cal_design_mean_joint_boot_CI'),('conditional','fixed_Cal_mean_target_boot_CI')]:
                                lo,hi=result[key];record_interval(metric+'_'+suffix,lo,hi,truth[mi],result['point_difference'])
                            for suffix,key in [('bounded_finite','finite_Eval_Hoeffding'),('emp_bernstein_finite','finite_Eval_EmpiricalBernstein'),
                                               ('paired_t_finite','finite_Eval_paired_t'),('wilcoxon_hl_finite','finite_Eval_Wilcoxon_HL')]:
                                bound=result[key];record_interval(metric+'_'+suffix,bound['lower'],bound['upper'],finite_truth[mi],result['point_difference'])
                    for k,v in coverage.items():
                        rate=float(np.mean(v));mcse=float(np.sqrt(rate*(1-rate)/outer))
                        ci=binomtest(sum(v),outer).proportion_ci(confidence_level=.95,method='exact')
                        d=diagnostics[k];null=[r for r in d if r['null']];alternative=[r for r in d if not r['null']];outside=[r for r in d if r['outside_equivalence']]
                        def average(rows,column):return float(np.mean([r[column] for r in rows])) if rows else np.nan
                        records.append({'simulation_only':True,'G':G,'target_mix':target_mix,'score_regime':score_mode,'cluster_sizes':'imbalanced' if imbalanced else 'balanced','procedure':k,
                                        'outer_repetitions':outer,'bootstrap_draws':draws,'coverage':rate,'noncoverage_rate':1-rate,'coverage_MC_SE':mcse,
                                        'coverage_binomial_95_lo':ci.low,'coverage_binomial_95_hi':ci.high,
                                        'mean_interval_width':float(np.mean(widths[k])),'unevaluable_endpoint_count':sum(not r['valid'] for r in d),
                                        'true_point_null_rejection_rate':1-rate,'true_point_null_note':'complement of coverage, not an additional independent experiment',
                                        'zero_effect_null_repetitions':len(null),'zero_effect_type_I_error':average(null,'reject_zero'),
                                        'nonzero_effect_repetitions':len(alternative),'zero_effect_test_power':average(alternative,'reject_zero'),
                                        'equivalence_margin_AP':margin,'equivalence_declaration_rate':average(d,'equivalent'),
                                        'outside_equivalence_repetitions':len(outside),'false_equivalence_rate_when_outside':average(outside,'equivalent'),
                                        'degenerate_interval_rate':average(d,'degenerate'),'mean_estimation_error':average(d,'error'),
                                        'mean_truth_contrast':average(d,'truth'),
                                        'truth':'analytic_population_COCO101_AP_and_exact_binomial_Cal_expectation' if not k.endswith('finite') else 'exact_Cal_expectation_conditional_on_finite_Eval',
                                        'general_coverage_claim':False})
                    print(f'CALIBRATION {score_mode} G={G} mix={target_mix} imbalance={imbalanced}: {outer} repetitions',flush=True)
    name='CALIBRATION_PILOT' if pilot else 'CALIBRATION_FULL'
    csv_path=run/'tables/statistics'/(name+'.csv')
    write_csv(csv_path,records)
    write_json(run/'tables/statistics'/(name+'_SCOPE.json'),{'is_simulation':True,'known_truth':True,'bootstrap_p_value_used':False,
        'score_modes':cfg.get('score_modes',['separated','overlap','finite_source_reweight']),
        'procedures_audited':procs,
        'does_not_validate':'all real-world AP score processes, every optimisation algorithm, or physical independence of collected groups',
        'nominal_coverage':.95,'empirical_coverage_reported_without_automatic_upgrade':True})
    from .statistics import summarize_calibration_verification
    draft=summarize_calibration_verification(csv_path,signed_off_by=None)
    write_json(run/'tables/statistics'/(name+'_VERIFICATION_DRAFT.json'),{**draft,
        'instructions':'Inspect empirical coverage across modes; copy to CALIBRATION_VERIFICATION.json with signed_off_by to verify without editing frozen protocol.json'})
