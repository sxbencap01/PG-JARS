"""Content-checked prediction packs and model-independent fit caches."""
from pathlib import Path
import numpy as np
from .io import read,write_json,identity,sha,checked_cache,cache_write
from .optimization import reference,compiled_joint_problem,solve_with_fallback,solve_high_ess_floor_j
from .strategies import fit_candidates,feature_candidates
from .metrics import weighted_ap

def load_pack(path,areas=None,panel=None,require_meta=False):
    path=Path(path);meta=path.with_suffix('.meta.json')
    if (require_meta or areas is not None) and not meta.exists():raise RuntimeError(f'Missing cache identity header: {path}')
    if meta.exists():
        record=read(meta)
        if record['payload_sha']!=sha(path) or record['identity_sha']!=identity(record['identity']):raise RuntimeError(f'Corrupt cached arrays: {path}')
    with np.load(path,allow_pickle=False) as z:
        if areas is None:return {k:z[k] for k in z.files}
        if isinstance(areas,str):areas=[areas]
        cids=z['category_ids'].tolist() if panel is None else panel
        wanted=['image_ids','category_ids']+[f'{a}__c{c}_{field}' for a in areas for c in cids for field in ['gt','image','tp','fp']]
        return {k:z[k] for k in wanted}

def _without_weights(x):
    if isinstance(x,dict):return {k:_without_weights(v) for k,v in x.items() if k!='weights'}
    if isinstance(x,list):return [_without_weights(v) for v in x]
    return x

def _fit_cached(run,tag,source,cal,regime,seed,Xs=None,Xc=None,include_ess_ablation=False,include_extended=True):
    key={'schema':'metadata_fit_v4','source':identity({'ids':source['ids'],'blocks':source['blocks'],'groups':source['groups']}),
         'cal':identity({'ids':cal['ids'],'blocks':cal['blocks'],'groups':cal['groups']}),'regime':regime,'seed':seed,
         'ess_ablation':bool(include_ess_ablation),'extended':bool(include_extended),
         'features_source':identity(Xs) if Xs is not None else None,'features_cal':identity(Xc) if Xc is not None else None,
         'code':{name:sha(Path(__file__).with_name(name+'.py')) for name in ['optimization','strategies','weights']}}
    p=run/'cache/fits'/identity(key)[:24]/'weights.npz';old=checked_cache(p,key);meta=p.with_name('fit.json')
    if old is not None:
        envelope=read(meta)
        if envelope['record_sha']!=identity(envelope['record']):raise RuntimeError('Fit metadata checksum mismatch')
        d=envelope['record']
        return {name:{**row,'weights':old[name]} for name,row in d['candidates'].items()},d['capacity'],reference(cal)
    if Xs is not None or include_ess_ablation:
        c,cap,q=_fit_cached(run,tag,source,cal,regime,seed,include_ess_ablation=False,include_extended=include_extended)
        n=len(source['ids']);mean=float(cal['gt'].mean());zero=float((cal['gt']==0).mean())
        if include_ess_ablation:
            if mean>0 and c['Controlled_M']['fallback']=='none':
                result=solve_high_ess_floor_j(source,q,regime,mean,zero,c['Controlled_M']['weights'])
                w=result['weights'];c['Controlled_J_high_ESS_floor']={'weights':w if w is not None else c['Controlled_M']['weights'],
                    'status':result['status'],'fallback':'none' if w is not None else 'Controlled_M','solver':result}
            else:c['Controlled_J_high_ESS_floor']={'weights':np.ones(n),'status':'common_constraints_not_achieved','fallback':'Unweighted'}
        if Xs is not None:
            if mean>0:
                fc=feature_candidates(source,cal,regime,Xs,Xc,seed,cap=cap,q=q)
                if fc['Hybrid_MetaFeat_J']['fallback']=='Controlled_J':
                    fc['Hybrid_MetaFeat_J']['weights']=c['Controlled_J']['weights']
                c.update(fc)
            else:
                c.update({k:{'weights':np.ones(n),'status':'cal_no_eligible_GT','fallback':'Unweighted'} for k in ['DC_IW','KMM','OT_Sinkhorn','Hybrid_MetaFeat_J']})
        for name,entry in c.items():
            entry['fit_succeeded']=entry['fallback']=='none';entry['fitted_weights_available']=entry['fit_succeeded']
            entry['deployed_policy']=name if entry['fit_succeeded'] else entry['fallback']
            entry['fitted_weight_sha']=identity(entry['weights']) if entry['fit_succeeded'] else None
    else:
        c,cap,q=fit_candidates(source,cal,regime,seed=seed,include_extended=include_extended)
    record={'candidates':_without_weights(c),'capacity':_without_weights(cap)}
    write_json(meta,{'record':record,'record_sha':identity(record)})
    cache_write(p,key,{name:row['weights'] for name,row in c.items()});return c,_without_weights(cap),q

def _fit_intermediate_doses_cached(run,source,cal,q,regime,cap,wm):
    """Cached, compiled, SCS-fallback solver for lambda in {0.25, 0.50, 0.75}."""
    if not cap.get('grid'):
        return {f'Dose_{lam:.2f}':{'weights':wm,'status':'common_constraints_not_achieved','fallback':'Controlled_M','solver':{'status':'common_constraints_not_achieved','weights':None,'optimal':False}} for lam in [.25,.5,.75]}
    key={'kind':'intermediate_doses_v3','source':identity({'ids':source['ids'],'blocks':source['blocks'],'groups':source['groups']}),
         'cal':identity({'ids':cal['ids'],'blocks':cal['blocks'],'groups':cal['groups']}),'regime':regime,'grid':cap['grid'],
         'code_sha':{n:sha(Path(__file__).with_name(n+'.py')) for n in ['optimization','weights']}}
    p=run/'cache/fits'/identity(key)[:24]/'doses.npz';old=checked_cache(p,key);meta=p.with_name('doses.json')
    if old is not None:
        envelope=read(meta)
        if envelope['record_sha']!=identity(envelope['record']):raise RuntimeError('Fit metadata checksum mismatch')
        d=envelope['record']
        return {name:{**row,'weights':old[name]} for name,row in d.items()}
    mean=float(cal['gt'].mean());zero=float((cal['gt']==0).mean())
    program=compiled_joint_problem(source,q,regime,mean,zero)
    out={}
    for lam in [.25,.5,.75]:
        sol=solve_with_fallback(source,q,regime,mean,zero,cap['grid'][str(lam)],_program=program)
        w=sol['weights'] if sol['weights'] is not None else wm
        out[f'Dose_{lam:.2f}']={'weights':w,'status':sol['status'],'fallback':'Controlled_M' if sol['weights'] is None else 'none','solver':sol}
    record=_without_weights(out)
    write_json(meta,{'record':record,'record_sha':identity(record)})
    cache_write(p,key,{k:v['weights'] for k,v in out.items()})
    return out

def _point(packs,weights,panel,area='all'):
    return {mid:weighted_ap(p,weights,area,panel)['ap'] for mid,p in packs.items()}
