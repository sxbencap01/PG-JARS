"""Fresh fixed-list replay and a separately labelled historical-table renderer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import subprocess
import sys
import numpy as np
from .io import ROOT, read, write_json, write_csv, identity, sha
from .datasets import project,image_path
from .inference import infer_raw
from .experiments import matching_cache,_point,load_pack
from .metrics import weighted_ap,bank_utility
from .features import build
from .optimization import reference,tv
from .statistics import group_multiplicities

SCOPES=['all','input_0_8','input_16_24','input_32_64']

def render_saved_evidence():
    """Rebuilds preserved E1-E8 figures, not a new experiment or new interval."""
    for name in ['main','supplement']:(ROOT/'historical/figures'/name).mkdir(parents=True,exist_ok=True)
    (ROOT/'historical/audit').mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,'-B',str(ROOT/'historical/scripts/plot_paper.py')],check=True)
    from .figure_qa import audit
    audit(ROOT/'historical/figures',source=ROOT/'historical/scripts/plot_paper.py')
    import html
    inventory=read(ROOT/'historical/audit/FIGURE_INDEX.json')
    cards=''.join('<figure><h2>'+html.escape(x['id']+' | '+x['title'])+'</h2><img style="width:100%" src="'+x['group']+'/'+x['id']+'.png"><figcaption>'+html.escape(x['caption'])+'</figcaption></figure>' for x in inventory)
    (ROOT/'historical/figures/index.html').write_text('<!doctype html><meta charset="utf-8"><title>Archived E1–E8 evidence</title><body style="font:16px Arial;max-width:1100px;margin:auto"><h1>历史 E1–E8 保存结果重绘</h1><p>下列图来自封存的历史表及历史协议，不是 V14 新实验结果。原始源文件保持不动。</p>'+cards+'</body>',encoding='utf-8')

_HIST_STATE=None
def _init_hist_worker(dev_paths,a_paths,area,panel,weights):
    global _HIST_STATE
    _HIST_STATE={'dev':{m:load_pack(p,areas=area,panel=panel) for m,p in dev_paths.items()},
                 'a':{m:load_pack(p,areas=area,panel=panel) for m,p in a_paths.items()},
                 'area':area,'panel':panel,'weights':weights}

def _hist_boot_chunk(args):
    mids,source_mult,target_mult=args
    area=_HIST_STATE['area'];panel=_HIST_STATE['panel'];weights=_HIST_STATE['weights']
    out_t={};out_e={m:{} for m in ['O','M','J','G']}
    for mid in mids:
        pa=_HIST_STATE['a'][mid];pd=_HIST_STATE['dev'][mid]
        tbs=np.array([weighted_ap(pa,w,area,panel)['ap'] for w in target_mult])
        out_t[mid]=tbs
        for method in out_e:
            wm=weights[method]
            vbs=np.array([weighted_ap(pd,w*wm,area,panel)['ap'] for w in source_mult])
            out_e[method][mid]=vbs-tbs
    return out_t,out_e

def replay(run,config):
    meta=read(run/'datasets/historical/metadata.json.gz');mapping={i:i for i in range(1,11)};panel=list(mapping)
    datasets={r:project(meta[r],mapping,panel) for r in ['Development','A']};packs={r:{} for r in datasets};pack_paths={r:{} for r in datasets}
    conf={**config['inference'],'max_det':config['historical_max_det']};specs=config['models']['visdrone32'];paths=config['paths']
    content={}
    for role,ds in datasets.items():
        content[role]=identity([{'id':im['id'],'sha':sha(image_path(paths,im))} for im in sorted(ds['images'],key=lambda x:x['id'])])
        for spec in specs:
            raw,p=infer_raw(run,ds,spec,paths,conf,content[role],'historical/'+role)
            pp,_=matching_cache(run,ds,raw,p,spec,mapping,panel,'historical/'+role,conf)
            pack_paths[role][spec['id']]=str(pp)
            packs[role][spec['id']]=load_pack(pp,areas=SCOPES,panel=panel)
    ids=np.array([im['id'] for im in sorted(datasets['Development']['images'],key=lambda x:x['id'])]);n=len(ids)
    counts={k:Counter(meta['memberships'][k]) for k in ['O','M','J','G']}
    weights={k:np.array([counts[k][int(i)] for i in ids],float) for k in counts};weights['Pool']=np.ones(n)
    point=[];taskrows=[];composition=[];responses=[];intervals=[];gap_intervals=[];selection_intervals=[];models=[s['id'] for s in specs]
    tasks=read(ROOT/'inputs/annotations/historical_tasks.json')
    fs=build(datasets['Development'],config['feature_schema'],panel,mode=config['feature_mode']);fa=build(datasets['A'],config['feature_schema'],panel,mode=config['feature_mode'])
    for refname,q in [('Pool',reference(fs)),('A_exploratory',reference(fa))]:
        for method,w in weights.items():
            if method=='Pool':continue
            composition.append({'reference':refname,'method':method,**{k:tv(B,w,q[k]) for k,B in fs['blocks'].items()}})
    draw=config['historical_bootstrap_draws'];source_mult=group_multiplicities(fs['groups'],draw,config['seed']+5);target_mult=group_multiplicities(fa['groups'],draw,config['seed']+6)
    workers=max(1,int(config.get('workers',1)))
    groups={}
    for spec in specs:
        if spec['id'].endswith('_e50'):
            cell=spec['id'].split('_s')[0]
            groups.setdefault(cell,[]).append(spec['id'])
    for area in SCOPES:
        target=_point(packs['A'],np.ones(len(fa['ids'])),panel,area)
        proxies={method:_point(packs['Development'],w,panel,area) for method,w in weights.items()}
        for method,ap in proxies.items():
            _,rows=bank_utility(ap,target,tasks)
            taskrows.extend({'scope':area,'method':method,**r} for r in rows)
            for mid,v in ap.items():point.append({'scope':area,'method':method,'model':mid,'AP_proxy':v,'AP_A':target[mid],'absolute_error':abs(v-target[mid])})
            for mid in models:
                for cid in panel:
                    vp=weighted_ap(packs['Development'][mid],weights[method],area,[cid]);tp=weighted_ap(packs['A'][mid],np.ones(len(fa['ids'])),area,[cid])
                    responses.append({'scope':area,'method':method,'model':mid,'class':cid,'AP_proxy':vp['ap'],'AP_A':tp['ap'],'evaluable':vp['evaluable'] and tp['evaluable']})
        error_bs={m:{} for m in ['O','M','J','G']};target_history={}
        chunks=[models[i:i+4] for i in range(0,len(models),4)]
        if workers>1:
            with ProcessPoolExecutor(max_workers=workers,initializer=_init_hist_worker,initargs=(pack_paths['Development'],pack_paths['A'],area,panel,{k:weights[k] for k in ['O','M','J','G']})) as pool:
                for out_t,out_e in pool.map(_hist_boot_chunk,[(c,source_mult,target_mult) for c in chunks]):
                    target_history.update(out_t)
                    for m in error_bs:error_bs[m].update(out_e[m])
        else:
            _init_hist_worker(pack_paths['Development'],pack_paths['A'],area,panel,{k:weights[k] for k in ['O','M','J','G']})
            for c in chunks:
                out_t,out_e=_hist_boot_chunk((c,source_mult,target_mult))
                target_history.update(out_t)
                for m in error_bs:error_bs[m].update(out_e[m])
        for task in tasks:
            mids=task['candidates'];pairs=np.array([(i,j) for i in range(len(mids)) for j in range(i+1,len(mids))])
            for m1,m2 in [('J','M'),('G','M'),('J','O')]:
                M=np.vstack([error_bs[m2][m] for m in mids]);J=np.vstack([error_bs[m1][m] for m in mids])
                delta=np.mean(abs(J[pairs[:,0]]-J[pairs[:,1]]),axis=0)-np.mean(abs(M[pairs[:,0]]-M[pairs[:,1]]),axis=0)
                valid=np.isfinite(delta);rate=float(valid.mean());lo,hi=np.quantile(delta[valid],[.025,.975]) if rate>=.95 else (np.nan,np.nan)
                gap_intervals.append({'task':task['id'],'scope':area,'contrast':f'{m1} - {m2} Gap','CI_lo':lo,'CI_hi':hi,'evaluable_rate':rate,'draws':draw,'sampling':'paired_Source_groups_and_independent_A_groups'})
            M=np.vstack([error_bs['M'][m] for m in mids]);J=np.vstack([error_bs['J'][m] for m in mids])
            T=np.vstack([target_history[m] for m in mids]);im=int(np.argmax([proxies['M'][m] for m in mids]));ij=int(np.argmax([proxies['J'][m] for m in mids]))
            point_valid=all(np.isfinite([proxies['M'][m],proxies['J'][m],target[m]]).all() for m in mids)
            joint_gain=T[np.argmax(J+T,axis=0),np.arange(draw)]-T[np.argmax(M+T,axis=0),np.arange(draw)]
            joint_gain[~(np.isfinite(M+T).all(axis=0)&np.isfinite(J+T).all(axis=0))]=np.nan
            for kind,gain in [('fixed_winner',T[ij]-T[im]),('joint_reselection',joint_gain)]:
                if not point_valid:gain[:]=np.nan
                valid=np.isfinite(gain);rate=float(valid.mean());lo,hi=np.quantile(gain[valid],[.025,.975]) if rate>=.95 else (np.nan,np.nan)
                selection_intervals.append({'task':task['id'],'scope':area,'definition':kind,'J_minus_M_target_AP_gain':target[mids[ij]]-target[mids[im]] if point_valid else np.nan,
                    'CI_lo':lo,'CI_hi':hi,'evaluable_rate':rate,'draws':draw,'M_selected':mids[im] if point_valid else None,'J_selected':mids[ij] if point_valid else None})
        for cell,mids in groups.items():
            for method in ['M','J','G']:
                for definition in ['mean_absolute_seed_error','absolute_seed_mean_error']:
                    a=np.vstack([error_bs[method][mid] for mid in mids]);o=np.vstack([error_bs['O'][mid] for mid in mids])
                    delta=np.abs(a).mean(0)-np.abs(o).mean(0) if definition.startswith('mean_') else np.abs(a.mean(0))-np.abs(o.mean(0))
                    good=np.isfinite(delta);rate=float(good.mean());lo,hi=np.quantile(delta[good],[.025,.975]) if rate>=.95 else (np.nan,np.nan)
                    intervals.append({'cell':cell,'scope':area,'contrast':method+' - O','definition':definition,'CI_lo':lo,'CI_hi':hi,
                                      'evaluable_rate':rate,'n_fixed_seeds':len(mids),'n_group_draws':draw,'inference_status':'conditional_group_bootstrap_empirical_interval'})
        print('HISTORICAL REPLAY '+area,flush=True)
    out=run/'tables/historical'
    for filename,rows in [('MODEL_AP.csv',point),('TASK_UTILITY.csv',taskrows),('COMPOSITION.csv',composition),('CLASS_RESPONSE.csv',responses),('SCORE_ERROR_INTERVALS.csv',intervals),('GAP_PAIRED_INTERVALS.csv',gap_intervals),('SELECTION_PAIRED_INTERVALS.csv',selection_intervals)]:write_csv(out/filename,rows)
    write_json(out/'PROTOCOL_DIFFERENCES.json',{'new_run':True,'native_crowd':'preserved','ignore_geometry':'exact_continuous_union_IoA','grouping':'conservative_filename_sequence',
        'lists_bootstrapped':['O','M','J','G'],'original_saved_results':'historical/data remains separate; exact numerical identity to earlier protocols is not assumed'})
