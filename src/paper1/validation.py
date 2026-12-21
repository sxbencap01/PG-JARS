"""Scoring microcases and real-path protocol sensitivity, never outcome tuning."""
from pathlib import Path
from copy import deepcopy
import numpy as np
from .io import read,write_csv,write_json,ROOT,sha,identity,checked_cache,cache_write
from .evaluation import match,ignored_fraction
from .metrics import weighted_ap,bank_utility
from .inference import raw_to_predictions
from .experiments import load_pack,cases

def microcases():
    def data(anns,categories=(1,)):
        return {'images':[{'id':1,'width':100,'height':100,'ignore_regions':[]}],
                'categories':[{'id':c,'name':str(c)} for c in categories],'annotations':[{'id':i+1,'image_id':1,'category_id':c,'bbox':b,'area':b[2]*b[3],'iscrowd':crowd,**extra} for i,(c,b,crowd,extra) in enumerate(anns)]}
    def det(c=1,score=.9,box=(0,0,10,10)):return {'image_id':1,'category_id':c,'bbox':list(box),'score':score}
    box=[0,0,10,10];one=data([(1,box,0,{})]);crowd=data([(1,box,1,{})]);records=[]
    tests=[('perfect',one,[det()],1,0),('empty_predictions',one,[],0,0),('duplicate',one,[det(),det(score=.8)],1,1),
           ('empty_GT',data([]),[det()],0,1),('wrong_class',data([(1,box,0,{})],(1,2)),[det(2)],0,1),
           ('crowd_multiple',crowd,[det(),det(score=.8)],0,0),('crowd_class_specific',data([(1,box,1,{})],(1,2)),[det(2)],0,1),
           ('noncrowd_ignore_single',data([(1,box,0,{'paper1_ignore':1})]),[det(),det(score=.8)],0,1),
           ('IoU_boundary',one,[det(box=(0,0,20,10))],1,0),('score_floor',one,[det(score=.0001)],0,0),
           ('stable_score_tie',one,[det(box=(50,50,10,10)),det()],1,1)]
    region=deepcopy(one);region['images'][0]['ignore_regions']=[[0,0,5,10],[0,0,5,10]]
    tests.append(('valid_GT_priority_over_region',region,[det()],1,0))
    region_unmatched=deepcopy(region);region_unmatched['annotations'][0]['bbox']=[50,50,10,10]
    tests.append(('ignore_union_half_boundary',region_unmatched,[det()],0,0))
    tests.append(('maxDet',one,[det(box=(50,50,10,10)),det(score=.8)],0,1))
    for name,ds,pred,expected_tp,expected_fp in tests:
        pack=match(ds,pred,max_det=1 if name=='maxDet' else 100)
        tp=sum(int(pack[f'all__c{c}_tp'][0].sum()) for c in pack['category_ids']);fp=sum(int(pack[f'all__c{c}_fp'][0].sum()) for c in pack['category_ids'])
        ok=tp==expected_tp and fp==expected_fp
        records.append({'case':name,'TP50':tp,'FP50':fp,'expected_TP50':expected_tp,'expected_FP50':expected_fp,'pass':ok})
        if not ok:raise AssertionError(f'Microcase {name}: {(tp,fp)} != {(expected_tp,expected_fp)}')
    if not np.isclose(ignored_fraction([0,0,10,10],[[0,0,5,10],[0,0,5,10]]),.5):raise AssertionError('Ignore union double-counts overlaps')
    return records

def audit_semantics(run,config):
    write_csv(run/'tables/validation/MICROCASES.csv',microcases())
    if not (run/'cache/PACK_INDEX.json').exists():return
    index=read(run/'cache/PACK_INDEX.json');rows=[];full_rows=[];utility_rows=[];rank_rows=[]
    for name in cases(run):
        case=config['cases'][name];ds=read(run/'datasets'/name/'Eval.json.gz');models=config['models'][case['bank']]
        # Outcome-independent random sample with the complete fixed class panel.
        # Missing sample classes remain unevaluable, never silently removed.
        rng=np.random.default_rng(config['seed']+819);ids=set(rng.choice([im['id'] for im in ds['images']],size=min(100,len(ds['images'])),replace=False).tolist())
        sample={**ds,'images':[im for im in ds['images'] if im['id'] in ids],'annotations':[a for a in ds['annotations'] if a['image_id'] in ids]}
        for spec in models:
            matched=run/index[name]['Eval'][spec['id']];meta=read(matched.with_suffix('.meta.json'));raw_path=run/meta['identity']['raw_relative_path'];raw=load_pack(raw_path,require_meta=True)
            preds=[d for d in raw_to_predictions(raw,case['target_prediction_map'],case['panel']) if d['image_id'] in ids]
            for mode in ['dataset_regions','none']:
                pack=match(sample,preds,max_det=config['inference']['max_det'],score_floor=config['inference']['score_floor'],ignore_mode=mode,input_size=spec['input_size'],architecture=spec['architecture'])
                score=weighted_ap(pack,np.ones(len(sample['images'])),panel=case['panel'])
                rows.append({'case':name,'model':spec['id'],'sample_images':len(ids),'sample_rule':'seeded_random_no_AP_screen','ignore_mode':mode,'AP':score['ap'],'evaluable':score['evaluable'],
                             'reference_accumulator_parity_max_error':max(abs(float(pack[a+'__reference_ap'])-weighted_ap(pack,np.ones(len(ids)),a,[c for c in case['panel'] if pack[f'{a}__c{c}_gt'].sum()>0])['ap']) for a in ['all','native_small','native_medium','native_large'] if np.isfinite(pack[a+'__reference_ap'])),
                             'reference_engine':'unmodified_COCOeval_when_no_extensions_else_declared_ignore_extension'})
            if name in config.get('semantics_full_cases',['coco_visdrone','coco_bdd']):
                original=load_pack(matched,require_meta=True);base=weighted_ap(original,np.ones(len(ds['images'])),panel=case['panel'])
                full_rows.append({'case':name,'model':spec['id'],'ignore_mode':'dataset_regions','images':len(ds['images']),'AP':base['ap']})
                key={'raw_sha':sha(raw_path),'dataset_sha':identity(ds),'ignore_mode':'none','evaluation':config['inference'],'input_size':spec['input_size'],'evaluator_code_sha':sha(Path(__file__).with_name('evaluation.py'))}
                dest=run/'cache/semantics'/name/(spec['id']+'.npz');alternative=checked_cache(dest,key)
                if alternative is None:
                    all_preds=raw_to_predictions(raw,case['target_prediction_map'],case['panel'])
                    alternative=match(ds,all_preds,max_det=config['inference']['max_det'],score_floor=config['inference']['score_floor'],ignore_mode='none',input_size=spec['input_size'],architecture=spec['architecture'])
                    cache_write(dest,key,alternative)
                full_rows.append({'case':name,'model':spec['id'],'ignore_mode':'none','images':len(ds['images']),'AP':weighted_ap(alternative,np.ones(len(ds['images'])),panel=case['panel'])['ap']})
        if name in config.get('semantics_full_cases',['coco_visdrone','coco_bdd']):
            import pandas as pd
            from scipy.stats import kendalltau
            target={mode:{r['model']:r['AP'] for r in full_rows if r['case']==name and r['ignore_mode']==mode} for mode in ['dataset_regions','none']}
            mids=[m['id'] for m in models];a=np.array([target['dataset_regions'][m] for m in mids]);b=np.array([target['none'][m] for m in mids])
            rank_rows.append({'case':name,'images':len(ds['images']),'Kendall_tau_between_semantics':float(kendalltau(a,b).statistic),
                'max_AP_change':float(np.max(abs(a-b))),'current_best_model':mids[int(np.argmax(a))],'alternative_best_model':mids[int(np.argmax(b))],
                'scope':'target_reference_only; existing_proxy_AP_and_weights_fixed'})
            p=run/'tables'/name/'MODEL_AP.csv'
            if p.exists():
                d=pd.read_csv(p);d=d[d.budget==config['primary_budget']];tasks=read(run/'tasks'/name/'TASKS.json')['tasks']
                for (regime,rep,method),g in d.groupby(['regime','rep','method']):
                    proxy=dict(zip(g.model,g.proxy_AP))
                    for mode,T in target.items():
                        u,_=bank_utility(proxy,T,tasks);utility_rows.append({'case':name,'regime':regime,'rep':int(rep),'method':method,'ignore_mode':mode,**u,
                                                    'scope':'fixed_proxy_target_reference_sensitivity_not_refitted_policy'})
    write_csv(run/'tables/validation/REAL_PATH_SEMANTICS.csv',rows)
    write_csv(run/'tables/validation/FULL_EVAL_SEMANTIC_AP.csv',full_rows)
    write_csv(run/'tables/validation/FULL_EVAL_RANK_SENSITIVITY.csv',rank_rows)
    write_csv(run/'tables/validation/SEMANTIC_UTILITY_SENSITIVITY.csv',utility_rows)
    write_json(run/'tables/validation/SCOPE.json',{'native_crowd_preserved':True,'custom_noncrowd_ignore':'separate_declared_flag; not promoted to crowd',
               'sensitivity_sample':100,'full_Eval_sensitivity_cases':config.get('semantics_full_cases',['coco_visdrone','coco_bdd']),
               'not_claimed':'same numerical AP for different protocols; refitting all policies under the alternative semantics; universal validity from sample-level parity'})
