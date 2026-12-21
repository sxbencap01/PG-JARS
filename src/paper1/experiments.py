"""One implementation for weighting, dose paths, policy selection, decomposition and inference."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
from .io import read, write_json, write_csv, identity, sha
from . import features
from .metrics import bank_utility, proxy_losses, group_ess, conditional_support
from .optimization import reference, tv, diagnose
from .statistics import target_bootstrap, task_bootstrap, paired_summary, holm, primary_decision, endpoint_observability, paired_binary_test
from .decomposition import stratum_score_diagnostics, STRATUM_AREAS
from .theory import evaluate_theory_bounds
from .artifacts import load_pack, _point
from .inference_phases import infer_cases, matching_cache
from .fitting import load_frozen_design, verify_frozen_proxies
from .designs import get_design

PRIMARY=['Unweighted','MarginalIW','JointIW','Controlled_M','Controlled_J']

def cases(run):return [p.name for p in sorted((run/'datasets').iterdir()) if p.name!='historical']

def _interval_columns(result):
    out={k:v for k,v in result.items() if not isinstance(v,(dict,list))}
    for name in ['fixed_Cal_mean_target_boot_CI','Cal_design_mean_joint_boot_CI','single_Cal_deployment_range']:
        values=result.get(name,[np.nan,np.nan]);out[name+'_lo'],out[name+'_hi']=values
    for prefix in ['finite_Eval_Hoeffding','finite_Eval_EmpiricalBernstein','finite_Eval_paired_t','finite_Eval_Wilcoxon_HL']:
        out.update({prefix+'_'+k:v for k,v in result.get(prefix,{}).items()})
    return out

def _partial_spearman(x,y,z):
    """Rank-partial Spearman correlation between x and y controlling for z."""
    from scipy.stats import rankdata
    if len(x)<4 or np.ptp(x)<=1e-12 or np.ptp(y)<=1e-12:return np.nan
    rx=rankdata(x);ry=rankdata(y);rz=rankdata(z)
    if np.ptp(rz)<=1e-12:return float(np.corrcoef(rx,ry)[0,1])
    rxy=float(np.corrcoef(rx,ry)[0,1]);rxz=float(np.corrcoef(rx,rz)[0,1]);ryz=float(np.corrcoef(ry,rz)[0,1])
    denom=np.sqrt(max(0.,(1.-rxz*rxz)*(1.-ryz*ryz)))
    return float((rxy-rxz*ryz)/denom) if denom>1e-12 else np.nan

def paths_root(config):
    return config['paths']['dataset_root']


def run_case(run,config,name):
    verify_frozen_proxies(run,config)
    case=config['cases'][name];panel=case['panel'];specs=config['models'][case['bank']];index=read(run/'cache/PACK_INDEX.json')[name]
    data={r:read(run/'datasets'/name/(r+'.json.gz')) for r in ['Source','Cal','Eval']}
    f={r:features.build(ds,config['feature_schema'],panel,mode=config['feature_mode']) for r,ds in data.items()}
    packs={'Eval':{m:load_pack(run/p,areas='all',panel=panel) for m,p in index['Eval'].items()}}
    for role in packs:
        if any(not np.array_equal(p['image_ids'],f[role]['ids']) for p in packs[role].values()):raise RuntimeError('Feature/evaluator image order mismatch')
    tasks_all=read(run/'tasks'/name/'TASKS.json')['tasks'];bank_task=[{'id':'Bank_All','type':'complete_bank','candidates':list(index['Source'])}]
    tasks=bank_task if config.get('primary_task_scope')=='complete_bank' else tasks_all
    target=_point(packs['Eval'],np.ones(len(f['Eval']['ids'])),panel)
    first_record=get_design(run,name,min(b for b in config['budgets'] if b<=len(f['Cal']['ids'])),0)
    _,_,first_proxies=load_frozen_design(run,name,next(iter(config['regimes'])),first_record)
    original=first_proxies['Unweighted']
    tvalues=np.asarray(list(target.values()),float);svalues=np.asarray(list(original.values()),float)
    margin=float(config.get('statistics',{}).get('practical_regret_margin_AP',.1))
    write_csv(run/'tables'/name/'BANK_REPRESENTATIVENESS.csv',[{'case':name,'bank':case['bank'],
        'configurations':len(specs),'architectures':len({m['architecture'] for m in specs}),
        'unique_weights':len({m['weights_sha256'] for m in specs}),
        'Source_AP_range':float(np.ptp(svalues)),'Target_AP_range':float(np.ptp(tvalues)),
        'Target_top2_margin':float(np.sort(tvalues)[-1]-np.sort(tvalues)[-2]),
        'Target_near_optimal_count':int(np.sum(tvalues>=np.max(tvalues)-margin)),
        'scope':'retrospective_bank_diagnostic_not_used_to_reselect_bank_or_tasks',
        'training_rebuild_decision':'requires_training_provenance_and_independent_development; no_training_executed'}])
    target_bs=target_bootstrap(run,name,{m:run/p for m,p in index['Eval'].items()},f['Eval']['groups'],panel,config['bootstrap_draws'],config['seed']+101,config['workers'])
    cal_n=len(f['Cal']['ids']);R=config['external_design_replicates'] if name in {'coco_bdd','coco_exdark','coco_voc2007'} else config['design_replicates']
    rows=[];taskrows=[];dose=[];selectorrows=[];concentrations=[];paired=[];lossrows=[];budgets=[];numerical=[];per_model=[];weightrows=[]
    eval_q=reference(f['Eval']);detector_rows=[];detector_ledger=[];detector_paired=[]
    use_ess_ablation=bool(config.get('ess_ablation',True))
    attr_rows=[];attr_balancer=None;attr_cal_images=None;attr_cfg=config.get('innovations',{})
    if attr_cfg.get('enabled',True) and attr_cfg.get('uavdt_attributes',True) and 'uavdt' in name:
        from .innovations import load_uavdt_attributes,attribute_category,AttributeBalancer
        try:
            # In aerial_uavdt, Source comes from VisDrone (which has no UAVDT M_attr); evaluate UAVDT
            # sequence-attribute coverage of each Cal design against the full UAVDT Cal pool instead.
            _cal_ds=read(run/'datasets'/name/'Cal.json.gz')
            _cal_map={int(im['id']):im for im in _cal_ds['images']}
            _cids=[int(x) for x in f['Cal']['ids']]
            if all(i in _cal_map for i in _cids):
                attr_balancer=AttributeBalancer([_cal_map[i] for i in _cids],attribute_category(load_uavdt_attributes(Path(paths_root(config)))))
                attr_cal_images=_cal_map
        except FileNotFoundError:
            attr_balancer=None
    directcal_rows=[];cost_ledger=[];primary_c=None;primary_cal=None;primary_cap=None
    for B in config['budgets']:
        if B>cal_n:
            budgets.append({'case':name,'budget':B,'status':'budget_exceeds_CalPool','pool_images':cal_n});continue
        for regime_name,regime in config['regimes'].items():
            points=defaultdict(lambda:defaultdict(list));boots=defaultdict(lambda:defaultdict(list));modelpoints=defaultdict(list)
            det_points=defaultdict(lambda:defaultdict(list));det_boots=defaultdict(lambda:defaultdict(list))
            direct_flags=[];cal_gt_counts=[]
            selectors=defaultdict(list);candidate_point=[];candidate_boot=[];feat_candidate_point=[];feat_candidate_boot=[]
            for rep in range(R):
                record=get_design(run,name,B,rep)
                selected=np.asarray(record['indices'],int);seed=record['seed']
                cal=features.take(f['Cal'],selected);calsha=record['cal_sha']
                frozen,c,proxy=load_frozen_design(run,name,regime_name,record)
                if B==config['primary_budget'] and regime_name==config['primary_regime'] and rep==0:
                    primary_c=c;primary_cal=cal;primary_cap=frozen['capacity']
                direct_flags.append(bool(frozen['direct_evaluable']))
                cal_gt_counts.append(int(np.sum(cal['gt'])))
                if attr_balancer is not None and B==config['primary_budget']:
                    attr_rows.extend({'case':name,'budget':B,'regime':regime_name,'rep':rep,'comparison':'Cal_design_vs_full_Cal_pool',**r}
                                     for r in attr_balancer.rows(None,[attr_cal_images[int(i)] for i in f['Cal']['ids'][selected]]))
                cap=frozen['capacity'];q=reference(cal);direct_ok=frozen['direct_evaluable']
                chosen_identities=frozen['chosen_identities']
                if config.get('detector_evaluation_baselines',{}).get('enabled',False):
                    from .detector_baselines import SUPPORTED
                    supported=[s['id'] for s in specs if s['architecture'] in SUPPORTED]
                    if len(supported)>=2:
                        common_task=[{'id':'Predeclared_Torchvision_Bank','type':'baseline_capability_subset','candidates':supported}]
                        baselines={k:{m:float(v) if v is not None else np.nan for m,v in values.items()}
                                   for k,values in frozen.get('detector_baseline_scores',{}).items()}
                        for method,values in {**proxy,**baselines}.items():
                            score,_=bank_utility(values,target,common_task)
                            bs_det=task_bootstrap(values,target_bs,common_task)
                            for metric in ['Score','Gap','Regret','MisSelectionRate']:
                                det_points[method][metric].append(score[metric])
                                det_boots[method][metric].append(bs_det[metric])
                            detector_rows.append({'case':name,'budget':B,'regime':regime_name,'rep':rep,'method':method,
                                'candidate_scope':'predeclared_supported_Torchvision_subset','n_candidates':len(supported),
                                'protocol_port_not_upstream_exact_reproduction':method in baselines,**score})
                    detector_ledger.extend({'case':name,'budget':B,'regime':regime_name,'rep':rep,**x} for x in frozen.get('detector_baseline_ledger',[]))
                for sel,chosen in chosen_identities.items():selectors[sel].append(chosen)
                selectorrows.extend(frozen['selector_rows'])
                for method,entry in c.items():
                    w=entry['weights'];weightrows.append({'case':name,'budget':B,'regime':regime_name,'rep':rep,'cal_sha':calsha,'method':method,
                        'weight_sha':identity(w),'fit_status':entry['status'],'fallback':entry['fallback'],**group_ess(w,f['Source']['groups']),**conditional_support(f['Source'],w,cal),
                        'TV_Cal_joint':tv(f['Source']['blocks']['GT_joint'],w,q['GT_joint']),'TV_Eval_joint':tv(f['Source']['blocks']['GT_joint'],w,eval_q['GT_joint']),
                        'TV_Cal_class_scale':tv(f['Source']['blocks']['diagnostic_GT_class_scale'],w,q['diagnostic_GT_class_scale']),
                        'TV_Eval_class_scale':tv(f['Source']['blocks']['diagnostic_GT_class_scale'],w,eval_q['diagnostic_GT_class_scale']),
                        'TV_Eval_raw_resolution':tv(f['Source']['blocks']['diagnostic_GT_native_resolution'],w,eval_q['diagnostic_GT_native_resolution']),
                        'weighted_GT_denominator':float(w@f['Source']['gt']),'weighted_image_denominator':float(w.sum()),
                        'Cal_GT_per_image':float(cal['gt'].mean()),'Cal_zero_GT_share':float((cal['gt']==0).mean()),
                        'fit_succeeded':entry.get('fit_succeeded',entry['status']=='feasible_verified'),'proxy_score_evaluable':entry.get('score_evaluable',True),'deployed_policy':method if entry['fallback']=='none' else entry['fallback'],
                        'fitted_weight_sha':entry.get('fitted_weight_sha'),'zero_weight_fraction':float((w==0).mean()),
                        'near_zero_weight_fraction':float((w<1e-8).mean()),
                        'positive_GT_near_zero_images':int(((w<1e-8)&(f['Source']['gt']>0)).sum()),
                        'background_weight_share':float(w@(f['Source']['gt']==0)/w.sum()),
                        'solver_optimal_numeric':entry.get('solver',{}).get('optimal'),
                        'solver_objective':entry.get('solver',{}).get('objective'),
                        'solver_max_normalized_violation':entry.get('solver',{}).get('diagnostics',{}).get('max_normalized_violation'),
                        'GT_mass_group_ESS':group_ess(w*f['Source']['gt'],f['Source']['groups'])['group_ESS'],
                        'target_label_access_in_fit':method not in {'Unweighted','DC_IW','KMM'},'Cal_label_eligibility_gate':method in {'DC_IW','KMM'},'frozen_target_features_in_fit':method in {'DC_IW','KMM'}})
                util={};boot={}
                for method,ap in proxy.items():
                    s,_=bank_utility(ap,target,tasks);_,t=bank_utility(ap,target,tasks_all)
                    bank,_=bank_utility(ap,target,bank_task);bs=task_bootstrap(ap,target_bs,tasks)
                    util[method]=s;boot[method]=bs;modelpoints[method].append(ap)
                    per_model.extend({'case':name,'budget':B,'regime':regime_name,'rep':rep,'method':method,'model':mid,'proxy_AP':v,'target_AP':target[mid]} for mid,v in ap.items())
                    for metric in ['Score','Gap','Regret','MisSelectionRate']:points[method][metric].append(s[metric]);boots[method][metric].append(bs[metric])
                    selected_policy=chosen_identities.get(method,method);selected_entry=c.get(selected_policy,{})
                    if method in {'CalVarianceBlend','CalResidualShrinkage','CalResShr_M','CalResShr_Unw'}:
                        correction=frozen.get('cal_correction_diagnostics',{})
                        sp_key={'CalResShr_M':'Controlled_M','CalResShr_Unw':'Unweighted'}.get(method,'Controlled_J')
                        sp_diag=correction.get('by_starting_point',{}).get(sp_key,correction)
                        selected_entry={'fit_succeeded':sp_diag.get('correction_evaluable',False),'status':sp_diag.get('status','unavailable'),
                                        'fallback':sp_diag.get('fallback',sp_key),'scoring_status':sp_diag.get('status','unavailable')}
                    correction_fallback=selected_entry.get('fallback') if method in {'CalVarianceBlend','CalResidualShrinkage'} else None
                    rows.append({'case':name,'budget':B,'actual_unique_labels':B,'regime':regime_name,'rep':rep,'cal_sha':calsha,'method':method,'selected_policy':selected_policy,
                                 **s,'Bank_Gap':bank['Gap'],'Bank_Regret':bank['Regret'],
                                 'fit_succeeded':selected_entry.get('fit_succeeded'),
                                 'scoring_status':selected_entry.get('scoring_status','evaluable'),
                                 'DirectCal_originally_evaluable':direct_ok if method=='DirectCal' else None,
                                 'rep_DirectCal_evaluable':direct_ok,
                                 'fit_status':selected_entry.get('status','selector_or_direct'),
                                 'fallback':selected_entry.get('fallback','Unweighted' if method=='DirectCal' and not direct_ok else c['Controlled_M']['fallback'] if method=='CalSourceBlend' and not direct_ok and c['Controlled_M']['fallback']!='none' else 'Controlled_M' if method=='CalSourceBlend' and not direct_ok else 'none')})
                    taskrows.extend({'case':name,'budget':B,'regime':regime_name,'rep':rep,'method':method,**x} for x in t)
                candidate_point.append({k:util[k] for k in PRIMARY});candidate_boot.append({k:boot[k] for k in PRIMARY})
                if config['feature_baselines']:
                    fpool=PRIMARY+[m for m in ['DC_IW','KMM','OT_Sinkhorn','Hybrid_MetaFeat_J'] if m in util]
                    feat_candidate_point.append({k:util[k] for k in fpool});feat_candidate_boot.append({k:boot[k] for k in fpool})
                for sel,choices in selectors.items():
                    chosen=choices[-1]
                    is_feat='feature_pool' in sel
                    pool_dict=feat_candidate_point[-1] if is_feat else candidate_point[-1]
                    l=proxy_losses(pool_dict,chosen)
                    lossrows.append({'case':name,'budget':B,'regime':regime_name,'rep':rep,'selector':sel,'candidate_pool':'feature_extended' if is_feat else 'primary_5',**l})
                if B==config['primary_budget']:
                    for lam in [0.,.25,.5,.75,1.]:
                        method=f'Dose_{lam:.2f}';entry=c['Controlled_M' if lam==0 else 'Controlled_J' if lam==1 else method];w=entry['weights']
                        diag=diagnose(w,f['Source'],q,regime,float(cal['gt'].mean()),float((cal['gt']==0).mean()),cap['grid'].get(str(lam)) if cap['grid'] else None)
                        achieved=entry['status']=='feasible_verified' and entry['fallback']=='none' and bool(cap['grid'])
                        dose.append({'case':name,'regime':regime_name,'rep':rep,'lambda':lam,'cal_sha':calsha,'capacity_status':cap['status'],
                          'achieved':achieved,'low_dynamic_range':cap.get('low_dynamic_range',True),'weight_sha':identity(w),'fit_status':entry['status'],
                          'fallback':entry['fallback'],'TV_Cal':tv(f['Source']['blocks']['GT_joint'],w,q['GT_joint']),
                          'TV_Eval':tv(f['Source']['blocks']['GT_joint'],w,eval_q['GT_joint']),
                          **{k:v for k,v in diag.items() if k!='tvs'},'Score':util[method]['Score'],'Gap':util[method]['Gap'],'Regret':util[method]['Regret'],'MisSelectionRate':util[method]['MisSelectionRate']})
                    for check in frozen['numerical_checks']:
                        row={k:v for k,v in check.items() if k!='proxy_AP'}
                        if 'proxy_AP' in check:
                            ap={m:float(v) if v is not None else np.nan for m,v in check['proxy_AP'].items()}
                            u,_=bank_utility(ap,target,tasks)
                            row['Gap_difference']=u['Gap']-util[f"Dose_{check['lambda']:.2f}"]['Gap']
                        numerical.append(row)
                print(f'EVALUATE {name} B={B} {regime_name} {rep+1}/{R}',flush=True)
            contrasts=[('MarginalIW','Unweighted'),('JointIW','MarginalIW'),('ZeroGT_Only','Unweighted'),('Controlled_M','Unweighted'),('Controlled_M','ZeroGT_Only'),('Controlled_J','Controlled_M'),('Controlled_J','ZeroGT_Only'),('Controlled_M','DirectCal'),('Controlled_J','DirectCal'),('CalSourceBlend','Controlled_M'),('CalSourceBlend','DirectCal'),
                       ('IPF_Marginal','MarginalIW'),('Entropy_M','Controlled_M'),('Entropy_J','Controlled_J'),('Entropy_J','Entropy_M'),
                       ('CalVarianceBlend','Controlled_J'),('CalVarianceBlend','DirectCal'),('CalResidualShrinkage','Controlled_J'),('CalResidualShrinkage','DirectCal'),
                       ('CalResidualShrinkage','CalResShr_M'),('CalResidualShrinkage','CalResShr_Unw'),('CalResShr_M','CalResShr_Unw'),
                       ('CalResShr_M','DirectCal'),('CalResShr_Unw','DirectCal'),
                       ('pi_joint','Controlled_M'),('pi_bal','Controlled_M'),('pi_bal','pi_joint'),('Dose_1.00','Dose_0.00'),
                       ('pi_joint_reverseTie','pi_joint'),('pi_bal_reverseTie','pi_bal')]
            if B==config['primary_budget'] and use_ess_ablation:
                contrasts += [('Controlled_J_high_ESS_floor','Controlled_M'),('Controlled_J','Controlled_J_high_ESS_floor')]
            if B==config['primary_budget'] and config['group_cal_cv']:
                contrasts += [('pi_joint_CalCV','pi_joint'),('pi_bal_CalCV','pi_bal'),('pi_joint_CalCV','Controlled_M'),
                              ('pi_gap_CalCV','Controlled_J'),('pi_gap_CalCV','Controlled_M'),('pi_gap_CalCV','Unweighted'),('pi_gap_CalCV','DirectCal')]
            if config['feature_baselines']:
                contrasts += [('DC_IW','Controlled_M'),('KMM','Controlled_M'),('OT_Sinkhorn','Controlled_M'),('Hybrid_MetaFeat_J','Controlled_J'),('Hybrid_MetaFeat_J','Controlled_M'),('pi_joint_feature_pool','pi_joint')]
                if B==config['primary_budget'] and config['group_cal_cv']:
                    contrasts += [('pi_joint_feature_pool_CalCV','pi_joint_feature_pool')]
            frozen_contrast=tuple(config.get('primary_comparison',['pi_joint','Controlled_M']))
            if frozen_contrast not in contrasts:contrasts.append(frozen_contrast)
            primary_family=[]
            for a,b in contrasts:
                if a not in points or b not in points:continue
                for metric in ['Score','Gap','Regret','MisSelectionRate']:
                    result=paired_summary(points[a][metric],points[b][metric],boots[a][metric],boots[b][metric],metric,config['seed']+701)
                    result.update({'contrast_'+k:v for k,v in endpoint_observability(points[a][metric],points[b][metric]).items()})
                    if metric=='MisSelectionRate':result['secondary_McNemar_exact_p']=paired_binary_test(points[a][metric],points[b][metric])['p_two_sided']
                    row={'case':name,'budget':B,'regime':regime_name,'contrast':a+' - '+b,'metric':metric,**_interval_columns(result)};paired.append(row)
                    if name==config.get('primary_case','coco_bdd') and B==config['primary_budget'] and regime_name==config['primary_regime'] and (a,b)==frozen_contrast and metric in config.get('statistics',{}).get('primary_endpoints',['Gap','Regret']):primary_family.append(row)
            if primary_family:
                cal_ver_path=run/'tables/statistics/CALIBRATION_VERIFICATION.json'
                cal_ver=read(cal_ver_path) if cal_ver_path.exists() else None
                proto_path=run/'protocol.json'
                proto_sha=read(proto_path).get('contract_sha') if proto_path.exists() else None
                cal_csv_path=run/'tables/statistics/CALIBRATION_FULL.csv'
                decision,family=primary_decision(primary_family,config.get('statistics',{}),
                    config.get('protocol_access',{}).get('confirmation_status','unverified'),
                    calibration_verification=cal_ver,
                    expected_protocol_sha=proto_sha,
                    calibration_csv_path=cal_csv_path if cal_csv_path.exists() else None)
                write_csv(run/'tables'/name/'PRIMARY_FAMILY.csv',family)
                write_json(run/'tables'/name/'PRIMARY_DECISION.json',decision)
            # DirectCal availability & common-evaluable-subset paired comparison
            eval_ix=[i for i,ok in enumerate(direct_flags) if ok]
            n_ok=len(eval_ix);rate_ok=float(n_ok/len(direct_flags)) if direct_flags else 0.0
            for a in ['Controlled_J','Controlled_M','CalSourceBlend']:
                if a not in points or 'DirectCal' not in points:continue
                for metric in ['Score','Gap','Regret','MisSelectionRate']:
                    full_res=paired_summary(points[a][metric],points['DirectCal'][metric],boots[a][metric],boots['DirectCal'][metric],metric,config['seed']+731)
                    if n_ok>=2:
                        sub_res=paired_summary([points[a][metric][i] for i in eval_ix],[points['DirectCal'][metric][i] for i in eval_ix],
                                               [boots[a][metric][i] for i in eval_ix],[boots['DirectCal'][metric][i] for i in eval_ix],metric,config['seed']+733)
                        sub_diff=sub_res['point_difference'];sub_p=sub_res.get('finite_Eval_paired_t_p_two_sided',np.nan)
                    else:
                        sub_diff=np.nan;sub_p=np.nan
                    directcal_rows.append({'case':name,'budget':B,'regime':regime_name,'contrast':f'{a} - DirectCal','metric':metric,
                        'n_designs_total':len(direct_flags),'DirectCal_raw_evaluable_count':n_ok,'DirectCal_raw_evaluable_rate':rate_ok,
                        'full_with_fallback_diff':full_res['point_difference'],'full_with_fallback_p':full_res.get('finite_Eval_paired_t_p_two_sided',np.nan),
                        'common_evaluable_subset_diff':sub_diff,'common_evaluable_subset_p':sub_p,
                        'common_subset_n':n_ok})
            mean_gt=float(np.mean(cal_gt_counts)) if cal_gt_counts else 0.0
            n_tv=sum(1 for s in specs if s['architecture'] in {'FasterRCNN','FCOS','RetinaNet'})
            for mfamily,needs_gt,extra_fwd,scope_arch in [
                ('CompositionMatching(Controlled_J/M)',True,0.0,f'all_bank_models({len(specs)})'),
                ('DirectCal',True,1.0,f'all_bank_models({len(specs)})'),
                ('PCR(protocol_port)',False,1.0,f'torchvision_only({n_tv}/{len(specs)})'),
                ('BoS(protocol_port)',False,2.0,f'torchvision_only({n_tv}/{len(specs)})')]:
                cost_ledger.append({'case':name,'budget':B,'regime':regime_name,'method_family':mfamily,
                    'target_images_used':B,'requires_target_GT_boxes':needs_gt,'mean_target_GT_boxes_labeled':mean_gt if needs_gt else 0.0,
                    'extra_target_forward_passes_per_model':extra_fwd,'supported_model_scope':scope_arch})
            if det_points:
                det_contrasts=[('Controlled_J','PCR'),('Controlled_J','BoS'),('Controlled_M','PCR'),('Controlled_M','BoS'),
                               ('PCR','BoS'),('Controlled_J','Controlled_M')]
                for metric in ['Score','Gap','Regret','MisSelectionRate']:
                    family_rows=[]
                    for a,b in det_contrasts:
                        if a not in det_points or b not in det_points:continue
                        res=paired_summary(det_points[a][metric],det_points[b][metric],det_boots[a][metric],det_boots[b][metric],metric,config['seed']+851)
                        res.update({'contrast_'+k:v for k,v in endpoint_observability(det_points[a][metric],det_points[b][metric]).items()})
                        if metric=='MisSelectionRate':res['secondary_McNemar_exact_p']=paired_binary_test(det_points[a][metric],det_points[b][metric])['p_two_sided']
                        family_rows.append({'case':name,'budget':B,'regime':regime_name,'candidate_scope':'predeclared_supported_Torchvision_subset',
                            'contrast':a+' - '+b,'metric':metric,'family_role':'secondary_detector_baseline_contrast',**_interval_columns(res)})
                    if family_rows:
                        raw_p=[r.get('finite_Eval_paired_t_p_two_sided',np.nan) for r in family_rows]
                        finite_ix=[i for i,v in enumerate(raw_p) if np.isfinite(v)]
                        adj=holm([raw_p[i] for i in finite_ix]) if finite_ix else []
                        adj_map=dict(zip(finite_ix,adj))
                        for i,r in enumerate(family_rows):
                            r['Holm_detector_baseline_p']=float(adj_map[i]) if i in adj_map else np.nan
                        detector_paired.extend(family_rows)
            for selector,choices in selectors.items():
                is_feat='feature_pool' in selector
                cp_list=feat_candidate_point if is_feat else candidate_point
                cb_list=feat_candidate_boot if is_feat else candidate_boot
                pool_label='feature_pool' if is_feat else 'primary_pool'
                for metric in ['Score','Gap','Regret','MisSelectionRate']:
                    p=[];bs=[]
                    for rep,chosen in enumerate(choices):
                        p.append(cp_list[rep][chosen][metric]-min(x[metric] for x in cp_list[rep].values()))
                        bs.append(cb_list[rep][chosen][metric]-np.min(np.vstack([x[metric] for x in cb_list[rep].values()]),axis=0))
                    result=paired_summary(p,np.zeros(R),bs,np.zeros_like(bs),metric,config['seed']+799)
                    paired.append({'case':name,'budget':B,'regime':regime_name,'contrast':f'{selector} excess_vs_{pool_label}','metric':metric,**_interval_columns(result)})
        budgets.append({'case':name,'budget':B,'status':'computed','pool_images':cal_n})

    out=run/'tables'/name
    write_csv(out/'DETECTOR_EVALUATION_BASELINES.csv',detector_rows)
    write_csv(out/'DETECTOR_BASELINE_CAPABILITY_LEDGER.csv',detector_ledger)
    write_csv(out/'DETECTOR_BASELINE_PAIRED_INFERENCE.csv',detector_paired)
    if detector_rows:
        import pandas as _pd
        det_frame=_pd.DataFrame(detector_rows);det_summary=[]
        for (budget,reg,method),dd in det_frame.groupby(['budget','regime','method']):
            drow={'case':name,'budget':int(budget),'regime':reg,'method':method,
                  'candidate_scope':'predeclared_supported_Torchvision_subset',
                  'n_candidates':int(dd['n_candidates'].iloc[0]),'n_Cal_designs':len(dd),
                  'evaluable_fraction':float(dd['evaluable'].mean()),
                  'protocol_port_not_upstream_exact_reproduction':bool(dd['protocol_port_not_upstream_exact_reproduction'].iloc[0])}
            for metric in ['Score','Gap','Regret','MisSelectionRate']:
                vals=dd[metric].to_numpy(float)
                finite_vals=vals[np.isfinite(vals)]
                drow[metric+'_mean']=float(np.mean(finite_vals)) if len(finite_vals) else np.nan
                drow[metric+'_Cal_SD']=float(np.std(finite_vals,ddof=1)) if len(finite_vals)>1 else np.nan
            det_summary.append(drow)
        write_csv(out/'DETECTOR_BASELINE_SUMMARY.csv',det_summary)
    else:
        write_csv(out/'DETECTOR_BASELINE_SUMMARY.csv',[])
    for filename,data_rows in [('UTILITY_BY_DESIGN.csv',rows),('PER_TASK.csv',taskrows),('DOSE_PATH.csv',dose),('SELECTOR_LEDGER.csv',selectorrows),
                               ('PAIRED_INFERENCE.csv',paired),('TWO_LEVEL_LOSSES.csv',lossrows),('BUDGET_STATUS.csv',budgets),('NUMERICAL_SENSITIVITY.csv',numerical),('MODEL_AP.csv',per_model),('WEIGHT_DIAGNOSTICS.csv',weightrows)]:write_csv(out/filename,data_rows)
    from .innovations import write_innovation_tables
    write_innovation_tables(out,name,per_model,rows,config)
    if attr_rows:write_csv(out/'UAVDT_ATTRIBUTE_COVERAGE.csv',attr_rows)
    write_csv(out/'DIRECTCAL_AVAILABILITY_AND_COMMON_SUBSET.csv',directcal_rows)
    write_csv(out/'METHOD_COST_LEDGER.csv',cost_ledger)
    # Dual-budget side-by-side summary (small-budget vs medium/large-budget)
    dual_budgets=set(int(b) for b in config.get('primary_budgets_display',[64,256]))
    dual_methods={'Unweighted','ZeroGT_Only','Controlled_M','Controlled_J','DirectCal','CalSourceBlend','CalResidualShrinkage','CalResShr_M','CalResShr_Unw','pi_gap_CalCV'}
    dual_rows=[]
    for b_val in sorted(dual_budgets):
        for rname in config['regimes']:
            sub_r=[x for x in rows if int(x['budget'])==b_val and x['regime']==rname]
            if not sub_r:continue
            dc_avail=float(np.mean([bool(x['rep_DirectCal_evaluable']) for x in sub_r if x['method']=='DirectCal'])) if any(x['method']=='DirectCal' for x in sub_r) else np.nan
            for mname in sorted(dual_methods):
                mr=[x for x in sub_r if x['method']==mname]
                if not mr:continue
                gvals=[float(x['Gap']) for x in mr if np.isfinite(float(x['Gap']))]
                rvals=[float(x['Regret']) for x in mr if np.isfinite(float(x['Regret']))]
                dual_rows.append({'case':name,'budget':b_val,'regime':rname,'method':mname,
                    'n_designs':len(mr),'DirectCal_avail_rate':dc_avail,
                    'Gap_mean':float(np.mean(gvals)) if gvals else np.nan,
                    'Gap_SD':float(np.std(gvals,ddof=1)) if len(gvals)>1 else 0.0,
                    'Regret_mean':float(np.mean(rvals)) if rvals else np.nan})
    write_csv(out/'DUAL_BUDGET_SUMMARY.csv',dual_rows)
    if config.get('extended_experiments',{}).get('enabled',True):
        from .extended_experiments import run_extended_experiments
        src_packs={m:load_pack(run/p) for m,p in index['Source'].items()}
        cal_packs={m:load_pack(run/p) for m,p in index['Cal'].items()}
        ev_packs={m:load_pack(run/p) for m,p in index['Eval'].items()}
        pr=config['primary_regime']
        run_extended_experiments(out,name,config,f,src_packs,cal_packs,ev_packs,specs,target,per_model,primary_c,pr,config['regimes'][pr],
                                 primary_cal=primary_cal,primary_cap=primary_cap)

    # Group-clustered Cal sampling sensitivity (addresses frame-vs-sequence deployment realism)
    gcal_rows=[];gcal_paired=[]
    unique_cal_groups=np.unique(f['Cal']['groups'])
    if config.get('group_cal_sampling_sensitivity',True) and config['primary_budget']<=cal_n and len(unique_cal_groups)<cal_n and len(unique_cal_groups)>=4:
        reg_name=config['primary_regime'];regime=config['regimes'][reg_name];B=config['primary_budget']
        g_points=defaultdict(lambda:defaultdict(list));g_boots=defaultdict(lambda:defaultdict(list))
        for rep in range(R):
            record=get_design(run,name,B,rep,'group')
            sel_ix=np.asarray(record['indices'],int);n_grps=record['sampled_groups'];calsha=record['cal_sha']
            frozen,c,proxy=load_frozen_design(run,name,reg_name,record)
            for method,ap in proxy.items():
                s,_=bank_utility(ap,target,tasks);bs=task_bootstrap(ap,target_bs,tasks)
                for metric in ['Score','Gap','Regret','MisSelectionRate']:g_points[method][metric].append(s[metric]);g_boots[method][metric].append(bs[metric])
                gcal_rows.append({'case':name,'target_budget':B,'actual_images':len(sel_ix),'sampled_groups':n_grps,'total_cal_groups':len(unique_cal_groups),
                                  'regime':reg_name,'rep':rep,'cal_sha':calsha,'method':method,**s})
        for a,b in [('Controlled_M','Unweighted'),('Controlled_J','Controlled_M'),('Controlled_M','DirectCal'),('CalSourceBlend','Controlled_M'),('CalSourceBlend','DirectCal'),('pi_joint','Controlled_M'),('pi_bal','Controlled_M')]:
            if a in g_points and b in g_points:
                for metric in ['Score','Gap','Regret','MisSelectionRate']:
                    res=paired_summary(g_points[a][metric],g_points[b][metric],g_boots[a][metric],g_boots[b][metric],metric,config['seed']+901)
                    gcal_paired.append({'case':name,'sampling_unit':'operational_group_cluster','target_budget':B,'regime':reg_name,'contrast':a+' - '+b,'metric':metric,**_interval_columns(res)})
    write_csv(out/'GROUP_CAL_SENSITIVITY.csv',gcal_rows)
    write_csv(out/'GROUP_CAL_PAIRED_INFERENCE.csv',gcal_paired)

    # Descriptive auxiliary scores and observed-remainder identities, not predictive bounds
    src_stratum_packs={m:load_pack(run/p,areas=['all',*STRATUM_AREAS],panel=panel) for m,p in index['Source'].items()}
    eval_stratum_packs={m:load_pack(run/p,areas=['all',*STRATUM_AREAS],panel=panel) for m,p in index['Eval'].items()}
    s_rows,m_rows,sum_rows=stratum_score_diagnostics(name,src_stratum_packs,eval_stratum_packs,panel,specs)
    write_csv(out/'STRATUM_SCORE_DIAGNOSTICS.csv',s_rows)
    write_csv(out/'MODEL_STRATUM_DIAGNOSTICS.csv',m_rows)
    write_csv(out/'STRATUM_DIAGNOSTIC_SUMMARY.csv',sum_rows)
    # Evaluate retrospective decomposition envelopes on primary budget/regime rep0 frozen weights (descriptive theoretical audit)
    theory_budget=config['primary_budget'] if config['primary_budget']<=cal_n else max(b for b in config['budgets'] if b<=cal_n)
    theory_rec=get_design(run,name,theory_budget,0)
    _,theory_c,theory_proxies=load_frozen_design(run,name,config['primary_regime'],theory_rec)
    theory_weights={k:entry['weights'] for k,entry in theory_c.items()}
    tb_rows,tp_rows=evaluate_theory_bounds(name,src_stratum_packs,eval_stratum_packs,f['Source'],f['Eval'],panel,specs,theory_weights,theory_proxies,target)
    write_csv(out/'THEORY_DIAGNOSTICS.csv',tb_rows)
    write_csv(out/'COMPOSITION_DIAGNOSTICS.csv',tp_rows)

    import pandas as pd
    frame=pd.DataFrame(rows);summary=[]
    for (budget,reg,method),d in frame.groupby(['budget','regime','method']):
        non_fb=d[d.fallback=='none']
        row={'case':name,'budget':int(budget),'regime':reg,'method':method,'n_Cal_designs':len(d),'evaluable_fraction':float(d.evaluable.mean()),
             'fallback_fraction':float(d.fallback.ne('none').mean()),'non_fallback_n':len(non_fb),'actual_unique_labels':int(budget)}
        for metric in ['Score','Gap','Regret','MisSelectionRate','Kendall_tau_b','NonTieFlip','NonTieSignError','ProxyTieRate','Top1','Bank_Gap','Bank_Regret','CommonBias','CenteredRMS','TargetTop2Margin','SelectedTargetAP','TargetBestAP','ErrorRange','WinnerPairGapError']:
            values=d[metric].to_numpy(float);row[metric+'_mean']=float(np.mean(values));row[metric+'_Cal_SD']=float(np.std(values,ddof=1)) if len(values)>1 else np.nan
        for metric in ['Score','Gap','Regret','MisSelectionRate']:
            nfv=non_fb[metric].to_numpy(float)
            row[metric+'_non_fallback_mean']=float(np.mean(nfv)) if len(nfv) else np.nan
        summary.append(row)
    write_csv(out/'MAIN_SUMMARY.csv',summary)
    risk=[];margin=float(config.get('statistics',{}).get('practical_regret_margin_AP',.1))
    tf=pd.DataFrame(taskrows)
    for (budget,reg,method),d in tf.groupby(['budget','regime','method']):
        good=d[d.evaluable];values=good.Regret.to_numpy(float)
        risk.append({'case':name,'budget':int(budget),'regime':reg,'method':method,'margin_AP':margin,
                     'task_design_cells':len(d),'evaluable_cells':len(good),
                     'P_Regret_exceeds_margin':float(np.mean(values>margin)) if len(values) else np.nan,
                     'P_exact_misselection':float(np.mean(values>1e-10)) if len(values) else np.nan,
                     'Regret_q95':float(np.quantile(values,.95)) if len(values) else np.nan,
                     'scope':'descriptive_shared_tasks_and_Cal_designs; cells_not_independent_domains'})
    write_csv(out/'SELECTION_RISK_SUMMARY.csv',risk)

    dose_summary=[]
    for reg in config['regimes']:
        d=[r for r in dose if r['regime']==reg];valid_reps={rep for rep in range(R) if len([x for x in d if x['rep']==rep and x['achieved']])==5}
        for scope,reps in [('complete_policy',set(range(R))),('common_all5_success',valid_reps)]:
            for lam in [0.,.25,.5,.75,1.]:
                selected=[r for r in d if r['rep'] in reps and r['lambda']==lam]
                row={'case':name,'regime':reg,'scope':scope,'lambda':lam,'n_reps':len(selected),'planned_reps':R}
                for col in ['TV_Cal','TV_Eval','group_ESS_ratio','max_group_share','Gap','Regret']:
                    row[col]=float(np.mean([x[col] for x in selected])) if selected else np.nan
                dose_summary.append(row)
    write_csv(out/'DOSE_SUMMARY.csv',dose_summary)

    from scipy.stats import spearmanr
    response=[]
    for reg in config['regimes']:
        for rep in range(R):
            z=sorted([x for x in dose if x['regime']==reg and x['rep']==rep and x['achieved']],key=lambda r:r['lambda'])
            values=np.array([x['TV_Cal'] for x in z]);ess_vals=np.array([x['group_ESS_ratio'] for x in z]);span=float(np.ptp(values)) if len(values) else 0.
            distinct=len(np.unique(np.round(values,4)));usable=len(z)>=3 and distinct>=3 and span>=.01
            row={'case':name,'regime':reg,'rep':rep,'achieved_levels':len(z),'distinct_TV_levels_rounded_1e4':distinct,'TV_span':span,'dose_correspondence_evaluable':usable}
            for metric in ['Score','Gap','Regret','MisSelectionRate']:
                v=np.array([x[metric] for x in z]);row['rho_TV_'+metric]=float(spearmanr(values,v).statistic) if usable and np.ptp(v)>1e-12 else np.nan
                row['rho_TV_'+metric+'_partial_ESS']=_partial_spearman(values,v,ess_vals) if usable else np.nan
                row['adjacent_worsening_steps_'+metric]=int((np.diff(v)>1e-8).sum()) if len(z)==5 else None
                row['endpoint_improved_'+metric]=bool(v[-1]<v[0]-1e-8) if len(z)==5 else None
            response.append(row)
    write_csv(out/'DOSE_CORRESPONDENCE.csv',response)

    numeric_screen=[]
    for reg in config['regimes']:
        errors=[abs(r['Gap_difference']) for r in numerical if r['regime']==reg and 'Gap_difference' in r]
        failed_checks=sum(1 for r in numerical if r['regime']==reg and 'Gap_difference' not in r)
        sensitivity=max(errors) if errors else np.nan
        comparison=next((r for r in paired if r['budget']==config['primary_budget'] and r['regime']==reg and r['metric']=='Gap' and r['contrast']=='Dose_1.00 - Dose_0.00'),{})
        effect=comparison.get('point_difference',np.nan)
        numeric_screen.append({'case':name,'regime':reg,'dose_endpoint_Gap_effect':effect,'max_observed_Gap_numerical_sensitivity':sensitivity,
            'failed_numerical_checks':failed_checks,
            'effect_exceeds_10x_observed_sensitivity':bool(np.isfinite(effect) and np.isfinite(sensitivity) and abs(effect)>max(1e-10,10*sensitivity)),
            'interpretation':'empirical numerical sensitivity screen, not a proven AP error bound'})
    write_csv(out/'NUMERICAL_EFFECT_SCREEN.csv',numeric_screen)

    for B in config['budgets']:
        for reg in config['regimes']:
            subset_rows=[r for r in taskrows if r['budget']==B and r['regime']==reg]
            if not subset_rows:continue
            def mean_task(task_id,method):
                values=[r['Regret'] for r in subset_rows if r['task']==task_id and r['method']==method and r['evaluable']]
                return float(np.mean(values)) if values else np.nan
            baseline={t['id']:mean_task(t['id'],'Unweighted') for t in tasks_all}
            for method in sorted({r['method'] for r in subset_rows}):
                diffs=np.array([mean_task(t['id'],method)-baseline[t['id']] for t in tasks_all])
                if not len(diffs) or not np.isfinite(diffs).all():
                    concentrations.append({'case':name,'budget':B,'regime':reg,'method':method,'n_tasks':len(tasks_all),
                        'diagnostic_evaluable':False,'reason':'missing_secondary_task_contrast','n_evaluable_tasks':int(np.isfinite(diffs).sum())})
                    continue
                gain=np.maximum(-diffs,0);largest=int(np.argmax(gain));concentrations.append({'case':name,'budget':B,'regime':reg,'method':method,'n_tasks':len(tasks_all),
                    'diagnostic_evaluable':True,'scope':'source_defined_secondary_tasks',
                    'improved_tasks':int((diffs< -1e-10).sum()),'harmed_tasks':int((diffs>1e-10).sum()),'mean_Regret_difference':float(diffs.mean()),
                    'max_gain_share':float(gain.max()/gain.sum()) if gain.sum() else 0.,'leave_max_gain_task_out':float(np.delete(diffs,largest).mean()) if len(diffs)>1 else np.nan})
    write_csv(out/'CONCENTRATION.csv',concentrations)
    write_json(out/'COMPLETE.json',{'case':name,'completed':True,'new_training':False,'target_bootstrap_calibration_claim':False,
                                  'frozen_proxy_seal_sha':sha(run/'proxies/FROZEN_PROXIES.json'),
                                  'artifact_sha256':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='COMPLETE.json'},
                                  'table_sha256':{p.name:sha(p) for p in sorted(out.glob('*.csv'))}})

def run_all_cases(run,config):
    verify_frozen_proxies(run,config)
    for name in cases(run):
        receipt=run/'tables'/name/'COMPLETE.json'
        if receipt.exists():
            previous=read(receipt)
            if previous.get('frozen_proxy_seal_sha')!=sha(run/'proxies/FROZEN_PROXIES.json'):raise RuntimeError('Case proxy seal changed')
            if all((receipt.parent/p).exists() and sha(receipt.parent/p)==h for p,h in previous.get('artifact_sha256',previous['table_sha256']).items()):
                print('VERIFIED COMPLETED CASE '+name,flush=True);continue
            raise RuntimeError('Case results changed: '+name)
        run_case(run,config,name)
