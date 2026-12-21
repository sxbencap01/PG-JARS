"""Fit and seal proxy policies using Source/Cal only; no Eval pack is read."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from .io import read,write_json,identity,sha,cache_write,checked_cache,code_manifest
from .features import build,take
from .optimization import reference,solve
from .strategies import distances,group_cv_choices,cal_debiased_ppi_and_optvar
from .metrics import select_policy
from .artifacts import load_pack,_fit_cached,_fit_intermediate_doses_cached,_without_weights,_point
from .designs import case_names,load_designs,design_id
from .permissions import verify_bank
from .preflight import verify_preflight

PRIMARY=['Unweighted','MarginalIW','JointIW','Controlled_M','Controlled_J']


def fit_one_design(run,config,name,source,cal,record,packs,Xs,Xc,regime_name,source_score):
    B=record['budget'];rep=record['rep'];seed=record['seed'];selected=np.asarray(record['indices'],int)
    regime=config['regimes'][regime_name];panel=config['cases'][name]['panel']
    f={'Source':source};calsha=record['cal_sha'];tag=f'{name}/{design_id(record)}/{regime_name}'
    use_ess_ablation=bool(config.get('ess_ablation',True));selectors=defaultdict(list);selectorrows=[]
    wcal=np.bincount(selected,minlength=len(packs['Cal'][next(iter(packs['Cal']))]['image_ids'])).astype(float)
    do_ess=use_ess_ablation and B==config['primary_budget'] and record['sampling']=='image'
    do_ext=bool(config.get('extended_modern_baselines',True))
    c,cap,q=_fit_cached(run,tag,f['Source'],cal,regime,seed,Xs,Xc[selected] if Xc is not None else None,include_ess_ablation=do_ess,include_extended=do_ext)
    proxy={};unw_scores=source_score(c['Unweighted']['weights'])
    for key,entry in c.items():
        ap=source_score(entry['weights'])
        entry['score_evaluable']=bool(np.isfinite(list(ap.values())).all())
        if not entry['score_evaluable']:
            entry['scoring_status']='missing_fixed_panel_AP_fallback'
            entry['fallback']='Unweighted';entry['deployed_policy']='Unweighted'
            entry['weights']=c['Unweighted']['weights']
            ap=unw_scores
        proxy[key]=ap
    direct=_point(packs['Cal'],wcal,panel);direct_ok=all(np.isfinite(list(direct.values())))
    proxy['DirectCal']=direct if direct_ok else proxy['Unweighted']
    alpha=float(config.get('cal_source_blend_alpha',0.5))
    proxy['CalSourceBlend']={mid:alpha*proxy['Controlled_M'][mid]+(1-alpha)*direct[mid] for mid in direct} if direct_ok else proxy['Controlled_M']
    ppi_diag={'status':'skipped_direct_unevaluable','correction_evaluable':False,'fallback':'Controlled_J'}
    ppi_unw_diag={'status':'skipped_direct_unevaluable','correction_evaluable':False,'fallback':'Unweighted'}
    ppi_m_diag={'status':'skipped_direct_unevaluable','correction_evaluable':False,'fallback':'Controlled_M'}
    cal_corr_kw={k:v for k,v in config.get('cal_correction',{}).items() if k in {'draws','minimum_groups','minimum_valid_draws','common_shift_shrinkage','max_shrinkage'}}
    if direct_ok and do_ext:
        optvar,ppi,ppi_diag=cal_debiased_ppi_and_optvar(packs['Cal'],direct,proxy['Controlled_J'],selected,cal['groups'],panel,seed,**cal_corr_kw)
        proxy['CalVarianceBlend']=optvar
        proxy['CalResidualShrinkage']=ppi
        # Attribution controls: apply identical residual shrinkage to Unweighted and Controlled_M starting points
        _,ppi_unw,ppi_unw_diag=cal_debiased_ppi_and_optvar(packs['Cal'],direct,proxy['Unweighted'],selected,cal['groups'],panel,seed,**cal_corr_kw)
        _,ppi_m,ppi_m_diag=cal_debiased_ppi_and_optvar(packs['Cal'],direct,proxy['Controlled_M'],selected,cal['groups'],panel,seed,**cal_corr_kw)
        if not ppi_unw_diag.get('correction_evaluable',False):ppi_unw_diag['fallback']='Unweighted';ppi_unw_diag['deployed_policy']='Unweighted'
        if not ppi_m_diag.get('correction_evaluable',False):ppi_m_diag['fallback']='Controlled_M';ppi_m_diag['deployed_policy']='Controlled_M'
        proxy['CalResShr_Unw']=ppi_unw
        proxy['CalResShr_M']=ppi_m
    elif do_ext:
        proxy['CalVarianceBlend']=proxy['Controlled_J']
        proxy['CalResidualShrinkage']=proxy['Controlled_J']
        proxy['CalResShr_Unw']=proxy['Unweighted']
        proxy['CalResShr_M']=proxy['Controlled_M']
    ppi_diag['by_starting_point']={'Controlled_J':{k:v for k,v in ppi_diag.items() if k!='by_starting_point'},
                                   'Controlled_M':ppi_m_diag,'Unweighted':ppi_unw_diag}
    wm=c['Controlled_M']['weights'];proxy.update({'Dose_0.00':proxy['Controlled_M'],'Dose_1.00':proxy['Controlled_J']})
    if B==config['primary_budget'] and record['sampling']=='image':
        mid_doses=_fit_intermediate_doses_cached(run,f['Source'],cal,q,regime,cap,wm)
        for dk,dv in mid_doses.items():
            ap=source_score(dv['weights']);dv['score_evaluable']=bool(np.isfinite(list(ap.values())).all())
            if not dv['score_evaluable']:
                dv['scoring_status']='missing_fixed_panel_AP_fallback';dv['fallback']='Unweighted';dv['weights']=c['Unweighted']['weights'];ap=unw_scores
            c[dk]=dv;proxy[dk]=ap
    primary={k:c[k] for k in PRIMARY}
    chosen_identities={}
    cv=None
    if B==config['primary_budget'] and config['group_cal_cv'] and record['sampling']=='image':
        cv_fit=lambda src,sub_c,reg,sd,xs,xc:_fit_cached(run,tag+'/cv',src,sub_c,reg,sd,xs,xc,include_ess_ablation=False)
        cv=group_cv_choices(f['Source'],cal,regime,config['tie_order'],seed=seed,
                            source_embeddings=Xs if config['feature_baselines'] else None,
                            cal_embeddings=Xc[selected] if (config['feature_baselines'] and Xc is not None) else None,
                            fit_fn=cv_fit,fold_indices=record['cv_fold_indices'])
        # Gap-oriented leave-group-out intensity selector over {Unweighted, Controlled_M, Controlled_J}
        from .features import take as feat_take
        gap_cands=['Unweighted','Controlled_M','Controlled_J']
        gap_cv_status='too_few_cal_groups_fallback_M'
        valid_k={}
        if len(np.unique(cal['groups']))>=20 and record.get('cv_fold_indices'):
            fold_errs={k:[] for k in gap_cands}
            mids_all=sorted(proxy['Unweighted'])
            n_cal_pool=len(packs['Cal'][mids_all[0]]['image_ids'])
            for fi,tr_local in enumerate(record['cv_fold_indices']):
                tr_local=np.asarray(tr_local,int)
                mask_tr=np.zeros(len(selected),bool);mask_tr[tr_local]=True
                va_global=selected[~mask_tr]
                if len(va_global)<4:continue
                w_va=np.zeros(n_cal_pool,float);w_va[va_global]=1.0
                va_direct=_point(packs['Cal'],w_va,panel)
                if not all(np.isfinite(list(va_direct.values()))):continue
                sub_tr=feat_take(cal,tr_local)
                c_tr,_,_=cv_fit(f['Source'],sub_tr,regime,seed+fi,None,None)
                for k in gap_cands:
                    p_tr=source_score(c_tr[k]['weights'])
                    if not all(np.isfinite(list(p_tr.values()))):continue
                    diffs=[abs((p_tr[m1]-p_tr[m2])-(va_direct[m1]-va_direct[m2])) for i1,m1 in enumerate(mids_all) for m2 in mids_all[i1+1:]]
                    if diffs:fold_errs[k].append(float(np.mean(diffs)))
            valid_k={k:float(np.mean(v)) for k,v in fold_errs.items() if v}
            if valid_k:
                chosen_gap=min(valid_k,key=lambda k:(valid_k[k],gap_cands.index(k)))
                gap_cv_status='ok'
            else:
                chosen_gap='Controlled_M';gap_cv_status='no_evaluable_val_folds_fallback_M'
        else:
            chosen_gap='Controlled_M'
        proxy['pi_gap_CalCV']=proxy[chosen_gap];selectors['pi_gap_CalCV'].append(chosen_gap)
        chosen_identities['pi_gap_CalCV']=chosen_gap
        for method in gap_cands:
            selectorrows.append({'case':name,'budget':B,'regime':regime_name,'rep':rep,'cal_sha':calsha,'selector':'pi_gap_CalCV',
                'candidate_pool':'gap_intensity_3','candidate':method,'selection_status':gap_cv_status,
                'selection_evaluable':gap_cv_status=='ok','distance':valid_k.get(method,np.nan),
                'selected':chosen_gap,'weight_sha':identity(c[method]['weights']),'fallback':c[method]['fallback']})
    for kind in ['joint','balanced']:
        dist=distances(primary,f['Source'],q,kind);chosen,audit=select_policy(dist,config['tie_order'])
        sel='pi_'+('joint' if kind=='joint' else 'bal');proxy[sel]=proxy[chosen];selectors[sel].append(chosen)
        chosen_identities[sel]=chosen
        for method in PRIMARY:selectorrows.append({'case':name,'budget':B,'regime':regime_name,'rep':rep,'cal_sha':calsha,'selector':sel,'candidate_pool':'primary_5','candidate':method,
            'distance':dist[method],'selected':chosen,'distance_range':audit['range'],'tie_count':audit['tie_count'],'weight_sha':identity(c[method]['weights']),'fallback':c[method]['fallback']})
        rev,rev_audit=select_policy(dist,list(reversed(config['tie_order'])));proxy[sel+'_reverseTie']=proxy[rev]
        selectors[sel+'_reverseTie'].append(rev);chosen_identities[sel+'_reverseTie']=rev
        if cv is not None:
            chosen_cv,cv_audit=cv[kind]
            proxy[sel+'_CalCV']=proxy[chosen_cv];selectors[sel+'_CalCV'].append(chosen_cv)
            chosen_identities[sel+'_CalCV']=chosen_cv
            cv_dists=cv_audit.get('distances',{})
            for method in PRIMARY:selectorrows.append({'case':name,'budget':B,'regime':regime_name,'rep':rep,'cal_sha':calsha,'selector':sel+'_CalCV','candidate_pool':'primary_5','candidate':method,
                'selection_status':cv_audit.get('status','ok'),'selection_evaluable':cv_audit.get('status','ok')=='ok',
                'distance':cv_dists.get(method,np.nan),'selected':chosen_cv,'distance_range':cv_audit.get('range',np.nan),'tie_count':cv_audit.get('tie_count',0),'weight_sha':identity(c[method]['weights']),'fallback':c[method]['fallback']})
            write_json(run/'diagnostics'/tag/(sel+'_CV.json'),cv_audit)
    if config['feature_baselines']:
        fpool=PRIMARY+[m for m in ['DC_IW','KMM','OT_Sinkhorn','Hybrid_MetaFeat_J'] if m in c]
        dist=distances({k:c[k] for k in fpool},f['Source'],q,'joint')
        chosen,faudit=select_policy(dist,config['tie_order']+[m for m in ['DC_IW','KMM','OT_Sinkhorn','Hybrid_MetaFeat_J'] if m in c]);proxy['pi_joint_feature_pool']=proxy[chosen]
        selectors['pi_joint_feature_pool'].append(chosen);chosen_identities['pi_joint_feature_pool']=chosen
        for method in fpool:selectorrows.append({'case':name,'budget':B,'regime':regime_name,'rep':rep,'cal_sha':calsha,'selector':'pi_joint_feature_pool','candidate_pool':'feature_extended','candidate':method,
            'distance':dist[method],'selected':chosen,'distance_range':faudit['range'],'tie_count':faudit['tie_count'],'weight_sha':identity(c[method]['weights']),'fallback':c[method]['fallback']})
        if cv is not None and 'joint_feature_pool' in cv:
            chosen_fcv,fcv_audit=cv['joint_feature_pool']
            proxy['pi_joint_feature_pool_CalCV']=proxy[chosen_fcv];selectors['pi_joint_feature_pool_CalCV'].append(chosen_fcv)
            chosen_identities['pi_joint_feature_pool_CalCV']=chosen_fcv
            write_json(run/'diagnostics'/tag/'pi_joint_feature_pool_CV.json',fcv_audit)
    numerical=[]
    if record['sampling']=='image' and B==config['primary_budget'] and rep<config['numerical_check_reps'] and cap['grid']:
        for lam in [0.,1.]:
            eps=None if lam==0 else cap['grid']['1.0']
            comparisons=[('tight_CLARABEL','CLARABEL',1e-10)]
            if rep<config.get('independent_solver_check_reps',3):comparisons.append(('independent_SCS','SCS',1e-7))
            for label,solver,tol in comparisons:
                result=solve(source,q,regime,float(cal['gt'].mean()),float((cal['gt']==0).mean()),eps,tolerance=tol,solver=solver)
                row={'case':name,'regime':regime_name,'rep':rep,'lambda':lam,'solver_comparison':label,'status':result['status']}
                if result['weights'] is not None:
                    ap=source_score(result['weights']);original=proxy[f'Dose_{lam:.2f}']
                    row.update(proxy_AP=ap,max_AP_difference=max(abs(ap[m]-original[m]) for m in ap),
                               max_normalized_violation=result['diagnostics']['max_normalized_violation'])
                numerical.append(row)
    payload={'design':record,'regime':regime_name,'cal_sha':calsha,'proxy_scores':proxy,
             'candidates':_without_weights(c),'capacity':cap,'chosen_identities':chosen_identities,
             'selector_rows':selectorrows,'numerical_checks':numerical,'direct_evaluable':direct_ok,
             'cal_correction_diagnostics':ppi_diag,'Eval_accessed':False,'bank_sha':read(run/'BANK_LOCK.json')['bank_sha']}
    if config.get('detector_evaluation_baselines',{}).get('enabled',False):
        from .detector_baselines import frozen_scores
        payload['detector_baseline_scores'],payload['detector_baseline_ledger']=frozen_scores(
            run,name,config['models'][config['cases'][name]['bank']],packs['Source'],source['groups'],panel,record,
            options=config['detector_evaluation_baselines'])
    return payload,{k:entry['weights'] for k,entry in c.items()}


def _case_inputs(run,config,name):
    index=read(run/'cache/PACK_INDEX.json')[name]
    # Deliberately enumerated roles: index may contain Eval from a prior resume,
    # but fitting never opens its metadata or predictions.
    return {'detector_diagnostics':{str(p.relative_to(run)):sha(p) for p in sorted((run/'cache/detector_diagnostics'/name).rglob('*')) if p.is_file()},
            'metadata':{r:identity(read(run/'datasets'/name/(r+'.json.gz'))) for r in ['Source','Cal']},
            'packs':{r:{m:sha(run/p) for m,p in index[r].items()} for r in ['Source','Cal']},
            'tasks_sha':sha(run/'tasks'/name/'TASKS.json'),
            'design_sha':sha(run/'designs'/name/'CAL_DESIGNS.json'),
            'embeddings':{r:sha(run/'embeddings'/name/(r+'.npz')) for r in ['Source','Cal']} if config['feature_baselines'] else {}}


def fit_all_cases(run,config):
    run=Path(run);verify_bank(run,config);verify_preflight(run,config)
    from .inference_phases import verify_tasks
    verify_tasks(run,config)
    seal_path=run/'proxies/FROZEN_PROXIES.json'
    if seal_path.exists():
        verify_frozen_proxies(run,config);return
    outputs=[];inputs={};index=read(run/'cache/PACK_INDEX.json')
    for name in case_names(run,config):
        inputs[name]=_case_inputs(run,config,name);panel=config['cases'][name]['panel']
        data={r:read(run/'datasets'/name/(r+'.json.gz')) for r in ['Source','Cal']}
        f={r:build(ds,config['feature_schema'],panel,config['feature_mode']) for r,ds in data.items()}
        packs={r:{m:load_pack(run/p,areas='all',panel=panel) for m,p in index[name][r].items()} for r in ['Source','Cal']}
        for role in packs:
            if any(not np.array_equal(p['image_ids'],f[role]['ids']) for p in packs[role].values()):raise RuntimeError('Proxy pack/feature order changed')
        Xs=Xc=None
        if config['feature_baselines']:
            Xs=load_pack(run/'embeddings'/name/'Source.npz',require_meta=True)['features']
            Xc=load_pack(run/'embeddings'/name/'Cal.npz',require_meta=True)['features']
        scores={}
        def source_score(w):
            key=identity(w)
            if key not in scores:scores[key]=_point(packs['Source'],w,panel)
            return scores[key]
        for record in load_designs(run,name)['records']:
            cal=take(f['Cal'],record['indices'])
            for rn in config['regimes']:
                if record['sampling']=='group' and rn!=config['primary_regime']:continue
                payload,arrays=fit_one_design(run,config,name,f['Source'],cal,record,packs,Xs,Xc,rn,source_score)
                folder=run/'proxies'/name/design_id(record)/rn
                cache_write(folder/'weights.npz',{'schema':'frozen_proxy_weights_v1','case_inputs':inputs[name],
                            'design':record,'regime':config['regimes'][rn],'bank_sha':payload['bank_sha']},arrays)
                write_json(folder/'proxy.json',payload)
                outputs.extend([folder/'weights.npz',folder/'weights.meta.json',folder/'proxy.json'])
                print(f'FREEZE PROXY {name} {design_id(record)} {rn}',flush=True)
    write_json(seal_path,{'schema':'frozen_proxies_v1','inputs':inputs,'configuration_sha':identity(config),
               'implementation':code_manifest(),'bank_sha':read(run/'BANK_LOCK.json')['bank_sha'],
               'output_sha256':{str(p.relative_to(run)).replace('\\','/'):sha(p) for p in outputs},
               'Eval_accessed':False,'training_enabled':False})


def verify_frozen_proxies(run,config):
    run=Path(run);verify_bank(run,config);seal=read(run/'proxies/FROZEN_PROXIES.json')
    if seal['configuration_sha']!=identity(config) or seal['implementation']!=code_manifest():
        raise RuntimeError('Frozen proxy configuration/code changed')
    if seal['bank_sha']!=read(run/'BANK_LOCK.json')['bank_sha']:raise RuntimeError('Frozen bank changed')
    for name,expected in seal['inputs'].items():
        if _case_inputs(run,config,name)!=expected:raise RuntimeError('Proxy Source/Cal inputs changed')
    for path,digest in seal['output_sha256'].items():
        if not (run/path).exists() or sha(run/path)!=digest:raise RuntimeError('Frozen proxy artifact changed: '+path)
    return seal


def load_frozen_design(run,name,regime,record):
    folder=Path(run)/'proxies'/name/design_id(record)/regime
    payload=read(folder/'proxy.json');meta=read(folder/'weights.meta.json')
    arrays=checked_cache(folder/'weights.npz',meta['identity'])
    c={k:{**entry,'weights':arrays[k]} for k,entry in payload['candidates'].items()}
    proxies={k:{m:float(v) if v is not None else np.nan for m,v in ap.items()} for k,ap in payload['proxy_scores'].items()}
    return payload,c,proxies
