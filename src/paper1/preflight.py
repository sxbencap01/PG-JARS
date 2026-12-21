"""Metadata-only feasibility. Failed designs remain part of the full policy."""
from pathlib import Path
import numpy as np
from .io import read, write_csv, write_json, identity, sha
from .features import build, take
from .designs import case_names, load_designs, design_id
from .weights import image_bounds
from .optimization import reference, tv, diagnose
from .artifacts import _fit_cached, _fit_intermediate_doses_cached
from .strategies import distances
from .metrics import select_policy, group_ess, conditional_support


def necessary_bounds(source,cal,regime):
    g=source['gt'];n=len(g);lo,hi=image_bounds(source,regime);q=reference(cal)
    def extreme(reverse=False):
        w=lo.copy();mass=n-w.sum()
        order=np.argsort(g)[::-1] if reverse else np.argsort(g)
        for ix in order:
            add=min(mass,hi[ix]-lo[ix]);w[ix]+=add;mass-=add
            if mass<1e-10:break
        return float(w@g/n)
    z=g==0;zero_min=max(float(lo[z].sum()),float(n-hi[~z].sum()))/n
    zero_max=min(float(hi[z].sum()),float(n-lo[~z].sum()))/n
    mean=float(cal['gt'].mean());zero=float(np.mean(cal['gt']==0));mn,mx=extreme(),extreme(True)
    missing=source['blocks']['GT_joint'].sum(0)==0
    return {'Source_GT_per_image':float(g.mean()),'Cal_GT_per_image':mean,'Cal_zero_share':zero,
            'clip_min_GT_mean':mn,'clip_max_GT_mean':mx,'clip_min_zero_share':zero_min,'clip_max_zero_share':zero_max,
            'mean_band_necessary_failure':mn>mean*(1+regime['gt_mean_relative_band'])+1e-10 or mx<mean*(1-regime['gt_mean_relative_band'])-1e-10,
            'zero_band_necessary_failure':zero_min>zero+regime['zero_share_absolute_band']+1e-10 or zero_max<zero-regime['zero_share_absolute_band']-1e-10,
            'unsupported_target_joint_mass':float(q['GT_joint'][missing].sum()) if np.isfinite(q['GT_joint']).all() else None,
            'diagnostic_unsupported_raw_R_mass':float(q['diagnostic_GT_native_resolution'][source['blocks']['diagnostic_GT_native_resolution'].sum(0)==0].sum()) if 'diagnostic_GT_native_resolution' in q and np.isfinite(q['diagnostic_GT_native_resolution']).all() else None}


def fit_preflight(run,config,name,source,cal,record,regime_name,regime,scope='full'):
    c,cap,q=_fit_cached(run,'preflight',source,cal,regime,record['seed'])
    base={'case':name,'sampling':record['sampling'],'budget':record['budget'],'rep':record['rep'],
          'fold':scope,'regime':regime_name,'feature_mode':source['mode'],'cal_sha':identity(cal['ids']),
          'design_id':design_id(record),**necessary_bounds(source,cal,regime)}
    dist=distances(c,source,q,'joint');dist={k:v for k,v in dist.items() if k in set(config['tie_order'])}  # same primary pool as fitting.py; extended candidates are not selectable
    choice,audit=select_policy(dist,config['tie_order'])
    wm=c['Controlled_M']['weights'];wj=c['Controlled_J']['weights']
    span=tv(source['blocks']['GT_joint'],wm,q['GT_joint'])-tv(source['blocks']['GT_joint'],wj,q['GT_joint'])
    rows=[]
    for key in ['Controlled_M','Controlled_J']:
        entry=c[key];w=entry['weights']
        rows.append({**base,'method':key,'fit_status':entry['status'],'fit_succeeded':entry['fallback']=='none',
                     'fallback':entry['fallback'],'deployed_policy':key if entry['fallback']=='none' else entry['fallback'],
                     'capacity_status':cap['status'],'capacity_lower':cap.get('lower'),'capacity_upper':cap.get('upper'),
                     'TV_Cal':tv(source['blocks']['GT_joint'],w,q['GT_joint']),'M_to_J_span':span,
                     'low_dynamic_range':cap.get('low_dynamic_range',True),'distance_range':audit['range'],
                     'tie_count':audit['tie_count'],'selected_policy':choice,**group_ess(w,source['groups']),
                     **conditional_support(source,w,cal),
                     'zero_weight_fraction':float(np.mean(w==0)),'near_zero_weight_fraction':float(np.mean(w<1e-8)),
                     'GT_mass_group_ESS':group_ess(w*source['gt'],source['groups'])['group_ESS'],
                     'max_violation':entry.get('solver',{}).get('diagnostics',{}).get('max_normalized_violation'),
                     'Eval_used':False})
    if scope=='full' and record['sampling']=='image' and record['budget']==config['primary_budget']:
        mids=_fit_intermediate_doses_cached(run,source,cal,q,regime,cap,wm)
        for lam in [.25,.5,.75]:
            entry=mids[f'Dose_{lam:.2f}'];diag=diagnose(entry['weights'],source,q,regime,float(cal['gt'].mean()),float((cal['gt']==0).mean()),cap.get('grid',{}).get(str(lam))) if cal['gt'].mean()>0 else {}
            rows.append({**base,'method':f'Dose_{lam:.2f}','fit_status':entry['status'],
                         'fit_succeeded':entry['fallback']=='none','fallback':entry['fallback'],
                         'TV_Cal':tv(source['blocks']['GT_joint'],entry['weights'],q['GT_joint']),
                         'M_to_J_span':span,'max_violation':diag.get('max_normalized_violation'),'Eval_used':False})
    return rows


def run_preflight(run,config):
    run=Path(run);rows=[];summary=[]
    for name in case_names(run,config):
        panel=config['cases'][name]['panel']
        data={r:read(run/'datasets'/name/(r+'.json.gz')) for r in ['Source','Cal']}
        source=build(data['Source'],config['feature_schema'],panel,config['feature_mode'])
        pool=build(data['Cal'],config['feature_schema'],panel,config['feature_mode'])
        for rec in load_designs(run,name)['records']:
            cal=take(pool,rec['indices'])
            for rn,reg in config['regimes'].items():
                rows.extend(fit_preflight(run,config,name,source,cal,rec,rn,reg))
                if rec['sampling']=='image' and rec['budget']==config['primary_budget'] and config.get('group_cal_cv'):
                    for fold,ix in enumerate(rec['cv_fold_indices']):
                        sub={**rec,'seed':rec['seed']+fold}
                        rows.extend(fit_preflight(run,config,name,source,take(cal,ix),sub,rn,reg,f'CV_fit_{fold}'))
        # A declared metadata-only factor check. It does not select a mode by AP.
        for mode in config.get('preflight',{}).get('sensitivity_feature_modes',[]):
            if mode==config['feature_mode']:continue
            alt_source=build(data['Source'],config['feature_schema'],panel,mode)
            alt_pool=build(data['Cal'],config['feature_schema'],panel,mode)
            for rec in load_designs(run,name)['records']:
                if rec['sampling']!='image' or rec['budget']!=config['primary_budget'] or rec['rep'] not in config.get('preflight',{}).get('sensitivity_reps',[0]):continue
                for rn,reg in config['regimes'].items():
                    rows.extend(fit_preflight(run,config,name,alt_source,take(alt_pool,rec['indices']),rec,rn,reg,'feature_mode_sensitivity'))
        current=[r for r in rows if r['case']==name and r['fold']=='full' and r['method']=='Controlled_J']
        success=sum(r['fit_succeeded'] for r in current)
        summary.append({'case':name,'declared_role':config['cases'][name].get('study_role','development'),
                        'planned_design_regime_pairs':len(current),'J_successes':success,
                        'status':'no_successful_joint_intervention' if not success else 'mixed_feasibility' if success<len(current) else 'all_checked_J_fits_successful',
                        'all_designs_retained':True,'population_generalization_claim':False})
    write_csv(run/'tables/FEASIBILITY_PREFLIGHT.csv',rows)
    write_csv(run/'tables/FEASIBILITY_CASE_SUMMARY.csv',summary)
    primary=[r for r in rows if r['case']==config['primary_case'] and r['budget']==config['primary_budget']
             and r['regime']==config['primary_regime'] and r['sampling']=='image' and r['fold']=='full'
             and r['feature_mode']==config['feature_mode'] and r['method']=='Controlled_J']
    minimum=float(config.get('preflight',{}).get('minimum_dose_span',.01))
    gate={'checked':bool(primary),'successful_dynamic_design_fraction':float(np.mean([
        r['fit_succeeded'] and r.get('M_to_J_span',0)>=minimum and r.get('minimum_class_weighted_GT',0)>1e-8
        for r in primary])) if primary else 0.,
        'minimum_dose_span':minimum,'target_AP_used':False}
    gate['passed']=bool(primary) and gate['successful_dynamic_design_fraction']>=config.get('preflight',{}).get('minimum_primary_success_fraction',.95)
    write_json(run/'preflight/COMPLETE.json',{'configuration_sha':identity(config),'Eval_used':False,'all_designs_retained':True,
               'primary_intervention_gate':gate,
               'design_sha':{n:sha(run/'designs'/n/'CAL_DESIGNS.json') for n in case_names(run,config)},
               'report_sha':sha(run/'tables/FEASIBILITY_PREFLIGHT.csv')})


def verify_preflight(run,config):
    run=Path(run);record=read(run/'preflight/COMPLETE.json')
    if record['configuration_sha']!=identity(config):raise RuntimeError('Preflight configuration changed')
    if config.get('preflight',{}).get('require_primary_intervention',False) and not record.get('primary_intervention_gate',{}).get('passed'):
        raise RuntimeError('Primary intervention is infeasible or has insufficient distance span; inspect preflight, do not run costly inference')
    for name in case_names(run,config):load_designs(run,name)
    if record['report_sha']!=sha(run/'tables/FEASIBILITY_PREFLIGHT.csv'):
        raise RuntimeError('Preflight report changed')
    if any(record['design_sha'].get(n)!=sha(run/'designs'/n/'CAL_DESIGNS.json') for n in case_names(run,config)):
        raise RuntimeError('Preflight Cal designs changed')
