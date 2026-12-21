"""Frozen Cal designs shared by every policy; only Source/Cal metadata are read."""
from pathlib import Path
import numpy as np
from .io import read, write_json, identity


def case_names(run, config):
    return sorted(n for n in config['cases'] if (Path(run)/'datasets'/n).is_dir())


def replicates(config, name):
    return config['external_design_replicates'] if name in {'coco_bdd','coco_exdark','coco_voc2007'} else config['design_replicates']


def sample_group_indices(groups, budget, seed):
    groups=np.asarray(groups,str);order=np.random.default_rng(seed).permutation(np.unique(groups))
    chosen=[];n_groups=0
    for group in order:
        if len(chosen)>=budget:break
        chosen.extend(np.flatnonzero(groups==group).tolist());n_groups+=1
    return np.sort(chosen),n_groups


def design_id(record):
    return f"{record['sampling']}/B{record['budget']}/r{record['rep']:03d}"


def generate_designs(run,config):
    run=Path(run)
    for name in case_names(run,config):
        source=read(run/'datasets'/name/'Source.json.gz')
        cal=read(run/'datasets'/name/'Cal.json.gz')
        images=sorted(cal['images'],key=lambda x:x['id']);ids=np.array([x['id'] for x in images]);groups=np.array([str(x['group_id']) for x in images])
        n=len(ids);records=[];skipped=[]
        for budget in config['budgets']:
            if budget>n:
                skipped.append({'budget':budget,'status':'budget_exceeds_CalPool'});continue
            for rep in range(replicates(config,name)):
                seed=config['seed']+1009*rep
                ix=np.sort(np.random.default_rng(seed).permutation(n)[:budget])
                unique=np.unique(groups[ix]);order=np.random.default_rng(seed).permutation(unique)
                halves=[np.flatnonzero(np.isin(groups[ix],g)).tolist() for g in np.array_split(order,2)] if len(unique)>=4 else []
                records.append({'sampling':'image','budget':budget,'actual_images':len(ix),'rep':rep,'seed':seed,
                                'indices':ix.tolist(),'image_ids':ids[ix].tolist(),'cal_sha':identity(ids[ix]),
                                'cv_fold_indices':halves,'sampled_groups':len(unique)})
        B=config['primary_budget']
        if config.get('group_cal_sampling_sensitivity',True) and B<=n and 4<=len(np.unique(groups))<n:
            for rep in range(replicates(config,name)):
                seed=config['seed']+5003*rep;ix,ng=sample_group_indices(groups,B,seed)
                records.append({'sampling':'group','budget':B,'actual_images':len(ix),'rep':rep,'seed':seed,
                                'indices':ix.tolist(),'image_ids':ids[ix].tolist(),'cal_sha':identity(ids[ix]),
                                'cv_fold_indices':[],'sampled_groups':ng})
        if not records:raise ValueError('No configured Cal budget fits the pool: '+name)
        payload={'source_metadata_sha':identity(source),'CalPool_metadata_sha':identity(cal),'records':records,
                 'skipped':skipped,'Eval_accessed':False,'seed':config['seed'],'budgets':config['budgets']}
        path=run/'designs'/name/'CAL_DESIGNS.json'
        if path.exists() and read(path)!=payload:raise RuntimeError('Cal design manifest changed; use new run-id')
        write_json(path,payload)


def load_designs(run,name):
    run=Path(run);payload=read(run/'designs'/name/'CAL_DESIGNS.json')
    for role,key in [('Source','source_metadata_sha'),('Cal','CalPool_metadata_sha')]:
        if identity(read(run/'datasets'/name/(role+'.json.gz')))!=payload[key]:
            raise RuntimeError('Cal design input identity changed')
    return payload


def get_design(run,name,budget,rep,sampling='image'):
    rows=[r for r in load_designs(run,name)['records'] if r['budget']==budget and r['rep']==rep and r['sampling']==sampling]
    if len(rows)!=1:raise RuntimeError('Missing or ambiguous frozen Cal design')
    return rows[0]
