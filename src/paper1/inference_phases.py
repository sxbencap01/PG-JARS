"""Separate Source/Cal/Eval inference with a fixed bank and sealed proxies."""
from pathlib import Path
import os
import numpy as np
from .io import ROOT, read, write_json, identity, sha, checked_cache, cache_write
from .evaluation import match
from .inference import infer_raw, raw_to_predictions, frozen_embeddings
from .artifacts import load_pack
from .metrics import weighted_ap
from .tasks import build_source_only_competitive_tasks
from .designs import case_names
from .permissions import verify_bank
from .preflight import verify_preflight


def matching_cache(run,dataset,raw,raw_path,spec,mapping,panel,tag,settings):
    key={'raw_sha':sha(raw_path),'raw_relative_path':os.path.relpath(raw_path,run).replace('\\','/'),
         'label_and_order_sha':identity(dataset),'mapping':mapping,'panel':panel,'evaluation':settings,
         'input_size':spec['input_size'],'code_sha':sha(Path(__file__).with_name('evaluation.py'))}
    path=run/'cache/matched'/tag/(spec['id']+'.npz');pack=checked_cache(path,key)
    if pack is None:
        pred=raw_to_predictions(raw,mapping,panel)
        pack=match(dataset,pred,max_det=settings['max_det'],score_floor=settings['score_floor'],
                   ignore_mode=settings['ignore_mode'],input_size=spec['input_size'],architecture=spec['architecture'])
        cache_write(path,key,pack)
    return path,pack


def freeze_tasks(run,config):
    run=Path(run);verify_bank(run,config);index=read(run/'cache/PACK_INDEX.json')
    for name in case_names(run,config):
        case=config['cases'][name];specs=config['models'][case['bank']]
        paths=index[name]['Source'];scores={a:{} for a in ['all','native_small','native_large']}
        ds=read(run/'datasets'/name/'Source.json.gz')
        for mid,path in paths.items():
            pack=load_pack(run/path,areas=list(scores),panel=case['panel'])
            for area in scores:scores[area][mid]=weighted_ap(pack,np.ones(len(ds['images'])),area,case['panel'])['ap']
        tasks=build_source_only_competitive_tasks([{'id':m['id'],'arch':m['architecture'],'size':m['input_size']} for m in specs],scores['all'],scores['native_small'],scores['native_large'],
            source_near_tie_gap_AP=config.get('tasks',{}).get('source_near_tie_gap_AP',1.),
            max_near_tie_pairs=config.get('tasks',{}).get('max_near_tie_pairs',32))
        if case.get('historical_tasks'):raise ValueError('V14.1 does not import historical task selections')
        if not tasks:raise RuntimeError('No evaluable source-defined tasks: '+name)
        payload={'source_metadata_sha':identity(ds),'source_prediction_pack_shas':{m:sha(run/p) for m,p in paths.items()},
                 'tasks':tasks,'tasks_sha':identity(tasks),'target_predictions_used':False,'bank_sha':read(run/'BANK_LOCK.json')['bank_sha']}
        dest=run/'tasks'/name/'TASKS.json'
        if dest.exists() and read(dest)!=payload:raise RuntimeError('Source tasks changed')
        write_json(dest,payload)


def verify_tasks(run,config):
    run=Path(run);index=read(run/'cache/PACK_INDEX.json')
    for name in case_names(run,config):
        task=read(run/'tasks'/name/'TASKS.json')
        expected={m:sha(run/p) for m,p in index[name]['Source'].items()}
        mids={m['id'] for m in config['models'][config['cases'][name]['bank']]}
        if (task.get('tasks_sha')!=identity(task['tasks']) or task['source_prediction_pack_shas']!=expected or
            task['source_metadata_sha']!=identity(read(run/'datasets'/name/'Source.json.gz')) or
            set(expected)!=mids or task['bank_sha']!=read(run/'BANK_LOCK.json')['bank_sha']):
            raise RuntimeError('Source-only task manifest changed')
        if any(not set(t['candidates'])<=mids for t in task['tasks']):raise RuntimeError('Task contains unknown candidates')


def infer_role(run,config,role):
    if role not in {'Source','Cal','Eval'}:raise ValueError('Unknown inference role')
    run=Path(run);verify_bank(run,config);verify_preflight(run,config)
    if role=='Eval':
        from .fitting import verify_frozen_proxies
        verify_frozen_proxies(run,config)
    if role=='Cal':verify_tasks(run,config)
    content=read(run/'integrity/IMAGE_MANIFEST.json');dest=run/'cache/PACK_INDEX.json'
    records=read(dest) if dest.exists() else {}
    for name in case_names(run,config):
        case=config['cases'][name];specs=config['models'][case['bank']]
        if role!='Source' and not (run/'tasks'/name/'TASKS.json').exists():raise RuntimeError('Source tasks must be frozen first')
        from .integrity import verify_image_manifest
        verify_image_manifest(run,name,role)
        ds=read(run/'datasets'/name/(role+'.json.gz'));paths={}
        for spec in specs:
            raw,rp=infer_raw(run,ds,spec,config['paths'],config['inference'],content[name][role],name+'/'+role)
            mapping=case['source_map'] if role=='Source' else case['target_prediction_map']
            pp,_=matching_cache(run,ds,raw,rp,spec,mapping,case['panel'],name+'/'+role,config['inference'])
            paths[spec['id']]=str(pp.relative_to(run))
            if role in {'Source','Cal'} and config.get('detector_evaluation_baselines',{}).get('enabled',False):
                from .detector_baselines import collect
                options={**config['detector_evaluation_baselines'],'native_categories':sorted(map(int,mapping))}
                status=collect(run,ds,spec,config['paths'],config['inference'],content[name][role],name,role,options)
                write_json(run/'diagnostics/detector_baselines'/name/role/(spec['id']+'.json'),status)
        records.setdefault(name,{})[role]=paths
        write_json(dest,records)
        if role in {'Source','Cal'} and config['feature_baselines']:
            X=frozen_embeddings(run,ds,config['paths'],content[name][role],name+'/'+role,config['inference']['device'])
            cache_write(run/'embeddings'/name/(role+'.npz'),{'content_sha':content[name][role],
                        'weights_sha':config['paths']['feature_weights_sha256'],
                        'feature_code_sha':sha(Path(__file__).with_name('inference.py'))},{'features':X})
    write_json(run/'cache'/('PACK_'+role.upper()+'_INDEX.json'),{n:records[n][role] for n in case_names(run,config)})
    return records


def infer_cases(run,config):
    """Compatibility orchestration, preserving the freeze-before-Eval boundary."""
    infer_role(run,config,'Source');freeze_tasks(run,config);infer_role(run,config,'Cal')
    from .fitting import fit_all_cases
    fit_all_cases(run,config)
    return infer_role(run,config,'Eval')
