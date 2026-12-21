"""Prepare evaluation roles exclusively from the native-data reconstruction."""
from collections import defaultdict
from pathlib import Path
import hashlib
from .io import ROOT,read,write_json,write_csv,identity,sha
from .datasets import subset,project,validate
from .permissions import ROLE_NAMES,write_bank_provenance
from .bank_rebuild import settings,verify_prepared

CASE_CORPORA={'coco_control':('coco','coco'),'coco_visdrone':('coco','visdrone'),
              'aerial_uavdt':('visdrone','uavdt'),'aitod_control':('aitod','aitod'),
              'coco_exdark':('coco','exdark'),'coco_voc2007':('coco','voc2007'),
              'coco_bdd':('coco','bdd'),
              'bdd_day_to_night':('bdd_daytime','bdd_night'),
              'bdd_clear_to_adverse':('bdd_clear','bdd_adverse')}

BDD_TO_COCO={'pedestrian':1,'bicycle':2,'car':3,'motorcycle':4,'bus':6,'truck':8,'traffic light':10}


def _load_bdd_full(paths):
    """Load official BDD100K det_val.json once with physical ride_id and weather/timeofday attributes."""
    label=Path(paths['dataset_root'])/paths['bdd_labels']
    imgdir=Path(paths['dataset_root'])/paths['bdd_image_dir']
    if not label.is_file():raise FileNotFoundError(f'BDD labels not found: {label}')
    raw=read(label)
    if not isinstance(raw,list):raise ValueError('Expected official BDD list-format detection labels')
    images=[];annotations=[]
    for row in sorted(raw,key=lambda r:r['name']):
        fname=Path(row['name']).name
        p=imgdir/fname
        if not p.is_file():continue
        ride=str(row.get('ride_id') or Path(fname).stem.split('-')[0])
        iid=len(images)+1
        attrs=row.get('attributes') or {}
        ignores=[]
        for lb in row.get('labels',[]) or []:
            cat=lb.get('category')
            if 'box2d' not in lb:continue
            box=lb['box2d'];x,y,x2,y2=map(float,[box['x1'],box['y1'],box['x2'],box['y2']])
            if x2<=x or y2<=y:continue
            lattrs=lb.get('attributes') or {}
            if lattrs.get('ignore',False):
                ignores.append([x,y,x2-x,y2-y]);continue
            if cat not in BDD_TO_COCO:continue
            annotations.append({'id':len(annotations)+1,'image_id':iid,'category_id':BDD_TO_COCO[cat],
                                'bbox':[x,y,x2-x,y2-y],'area':(x2-x)*(y2-y),
                                'iscrowd':int(bool(lattrs.get('crowd',False)))})
        images.append({'id':iid,'file_name':str(Path(paths['bdd_image_dir'])/fname).replace('\\','/'),
                       'width':1280,'height':720,'group_id':'bdd_ride:'+ride,
                       'ignore_regions':ignores,'timeofday':attrs.get('timeofday','undefined'),
                       'weather':attrs.get('weather','undefined'),'scene':attrs.get('scene','undefined')})
    return {'images':images,'annotations':annotations,
            'categories':[{'id':c,'name':n} for n,c in sorted(BDD_TO_COCO.items(),key=lambda kv:kv[1])]}


def _native_bdd_splits(paths,seed,cal_limit=1000,eval_limit=2000):
    """Build ride-disjoint Cal and Eval corpora directly from official BDD100K det_val.json (zero V14 dependency)."""
    full=_load_bdd_full(paths)
    by_ride=defaultdict(list)
    for im in full['images']:by_ride[im['group_id']].append(im['id'])
    rides=sorted(by_ride,key=lambda g:hashlib.sha256(f'{seed}:bdd_split:{g}'.encode()).hexdigest())
    cal_ids=[];eval_ids=[]
    for r in rides:
        if len(cal_ids)<int(cal_limit):cal_ids.extend(by_ride[r])
        elif len(eval_ids)<int(eval_limit):eval_ids.extend(by_ride[r])
        else:break
    return {'Cal':subset(full,cal_ids),'Eval':subset(full,eval_ids)}


def _native_bdd_attr_splits(paths,seed,case_name,src_limit=2500,cal_limit=1000,eval_limit=2000):
    """Build strictly ride-disjoint Source / Cal / Eval splits by official BDD100K timeofday or weather attributes."""
    full=_load_bdd_full(paths)
    if case_name=='bdd_day_to_night':
        is_src=lambda im:im.get('timeofday')=='daytime'
        is_tgt=lambda im:im.get('timeofday')=='night'
    elif case_name=='bdd_clear_to_adverse':
        is_src=lambda im:im.get('weather')=='clear'
        is_tgt=lambda im:im.get('weather') in {'rainy','snowy'}
    else:
        raise ValueError(f'Unknown BDD attribute case: {case_name}')
    src_by_ride=defaultdict(list);tgt_by_ride=defaultdict(list)
    for im in full['images']:
        if is_src(im):src_by_ride[im['group_id']].append(im['id'])
        elif is_tgt(im):tgt_by_ride[im['group_id']].append(im['id'])
    tgt_rides=sorted(tgt_by_ride,key=lambda g:hashlib.sha256(f'{seed}:{case_name}:tgt:{g}'.encode()).hexdigest())
    cal_ids=[];eval_ids=[];used_tgt_rides=set()
    for r in tgt_rides:
        if len(cal_ids)<int(cal_limit):cal_ids.extend(tgt_by_ride[r]);used_tgt_rides.add(r)
        elif len(eval_ids)<int(eval_limit):eval_ids.extend(tgt_by_ride[r]);used_tgt_rides.add(r)
        else:break
    src_rides=[r for r in sorted(src_by_ride,key=lambda g:hashlib.sha256(f'{seed}:{case_name}:src:{g}'.encode()).hexdigest()) if r not in used_tgt_rides]
    src_ids=[]
    for r in src_rides:
        if len(src_ids)>=int(src_limit):break
        src_ids.extend(src_by_ride[r])
    return {'Source':subset(full,src_ids),'Cal':subset(full,cal_ids),'Eval':subset(full,eval_ids)}


def _subsample_by_groups(ds,limit,seed,tag,min_groups=None):
    """Deterministically subsample images while preserving group integrity and sequence diversity.

    When groups are small (e.g. single-image or small-cluster corpora), retains complete groups until reaching
    `limit`. When groups are large video sequences (e.g. UAVDT where 1 sequence alone exceeds `limit`), ensures
    coverage across at least `target_groups` sequences (all available sequences if `len(by_group) <= 64`) and
    samples evenly-spaced frames within each sequence so repeated Cal designs generalize across sequences.
    """
    if not limit or len(ds['images'])<=limit:return ds
    import numpy as np
    by_group=defaultdict(list)
    for im in sorted(ds['images'],key=lambda x:(str(x.get('file_name','')),int(x['id']))):
        by_group[str(im['group_id'])].append(int(im['id']))
    ordered_groups=sorted(by_group,key=lambda g:hashlib.sha256(f'{seed}:{tag}:{g}'.encode()).hexdigest())
    n_groups=len(ordered_groups)
    target_min=min(n_groups, int(min_groups)) if min_groups else min(n_groups, 10)
    # Check whether whole-group accumulation would cover fewer than target_min groups.
    whole_chosen=[];whole_groups=0
    for g in ordered_groups:
        if whole_chosen and len(whole_chosen)>=limit:break
        whole_chosen.extend(by_group[g]);whole_groups+=1
    if whole_groups>=target_min or n_groups<=1 or (min_groups is None and int(limit)<50):
        return subset(ds,whole_chosen)
    # Sequence-balanced strided frame sampling across all (or at least target_min) sequences.
    selected_groups=ordered_groups if n_groups<=64 else ordered_groups[:max(target_min,64)]
    m=len(selected_groups)
    base_q,rem=divmod(int(limit),m)
    chosen=[]
    for idx,g in enumerate(selected_groups):
        ids=by_group[g]
        quota=base_q+(1 if idx<rem else 0)
        if quota<=0:continue
        if len(ids)<=quota:
            chosen.extend(ids)
        else:
            pos=np.linspace(0,len(ids)-1,quota,dtype=int)
            chosen.extend(ids[p] for p in pos)
    return subset(ds,chosen)


def prepare_cases(run,config):
    from .datasets import role_audit
    c=settings();verify_prepared(c);base=ROOT/c['output'];statuses=[];known={};train_groups={}
    for bank,corpus in c['banks'].items():
        ds=read(base/'roles'/corpus/'TrainCore.json.gz')
        known[bank]=[{'file':im['file_name'],'group_id':im['group_id']} for im in ds['images']]
        dev=read(base/'roles'/corpus/'TrainDev.json.gz')
        known[bank]+=[{'file':im['file_name'],'group_id':im['group_id']} for im in dev['images']]
        train_groups[bank]={im['group_id'] for im in ds['images']+dev['images']}
    overlap=[]
    bdd_splits=None
    for name,case in config['cases'].items():
        if name not in CASE_CORPORA:raise ValueError('Case has no native-source definition: '+name)
        source,target=CASE_CORPORA[name];projected={}
        lim_cfg=config['raw_bank'].get('role_image_limits',{}).get(name,{})
        attr_splits=None
        if name in {'bdd_day_to_night','bdd_clear_to_adverse'}:
            attr_splits=_native_bdd_attr_splits(
                config['paths'],config['seed'],name,
                src_limit=lim_cfg.get('Source',2500),
                cal_limit=lim_cfg.get('Cal',1000 if name=='bdd_day_to_night' else 500),
                eval_limit=lim_cfg.get('Eval',2000 if name=='bdd_day_to_night' else 1000))
        elif target=='bdd' and bdd_splits is None:
            bdd_splits=_native_bdd_splits(config['paths'],config['seed'],
                                          cal_limit=lim_cfg.get('Cal',config.get('roles',{}).get('bdd_cal_images',1000)),
                                          eval_limit=lim_cfg.get('Eval',config.get('roles',{}).get('bdd_eval_images',2000)))
        for role,corpus in [('Source',source),('Cal',target),('Eval',target)]:
            ds=attr_splits[role] if attr_splits is not None else (bdd_splits[role] if corpus=='bdd' else read(base/'roles'/corpus/(role+'.json.gz')))
            flt=config['raw_bank'].get('source_filters',{}).get(corpus) if role=='Source' else None
            if flt:
                keep=[int(im['id']) for im in ds['images'] if all(im.get(k)==v for k,v in flt.items())]
                if not keep:raise ValueError(f'Source filter removed every image: {name} {flt}')
                ds=subset(ds,keep)
            limit=config['raw_bank']['role_image_limits'].get(name,{}).get(role)
            if limit and len(ds['images'])>limit:
                ds=_subsample_by_groups(ds,limit,config['seed'],f'{name}:{role}')
            mapping=case['source_map'] if role=='Source' else case['target_map']
            ds=project(ds,mapping,case['panel'],case.get('target_unmapped_ignore',[]) if role!='Source' else [])
            ds['paper1_role']=ROLE_NAMES[role]
            if case.get('class_names'):ds['categories']=[{'id':int(k),'name':case['class_names'][str(k)]} for k in case['panel']]
            validate(ds,config['paths'],check_files=True);projected[role]=ds
            write_json(Path(run)/'datasets'/name/(role+'.json.gz'),ds)
            shared=len({im['group_id'] for im in ds['images']}&train_groups[case['bank']])
            overlap.append({'case':name,'role':ROLE_NAMES[role],'known_training_shared_groups':shared,
                            'status':'raw_train_and_development_disjoint' if not shared else 'overlap',
                            'scope':'global_content_and_operational_components; not exhaustive geographic proof'})
        gate=config['support_gate'] if case.get('study_role')=='natural_utility' else None
        support=role_audit(projected,case['panel'],gate,strict_gate=config['support_gate'])
        write_csv(Path(run)/'tables'/name/'ROLE_SUPPORT.csv',support)
        if any(not r['support_pass'] for r in support):raise ValueError('Native role missing required class support: '+name)
        manifest={'case':name,'bank':case['bank'],'study_role':case['study_role'],
            'role_shas':{r:identity(ds) for r,ds in projected.items()},'prediction_accessed':False,
            'raw_rebuild_manifest_sha':sha(base/'COMPLETE.json'),'historical_training_material_used':False,
            'group_preserving_subsampling':True,
            'strict_gate_all_pass':all(r['strict_gate_pass'] for r in support)}
        write_json(Path(run)/'datasets'/name/'MANIFEST.json',manifest);statuses.append(manifest)
    if any(r['known_training_shared_groups'] for r in overlap):raise RuntimeError('New training/development groups overlap evaluation roles')
    write_csv(Path(run)/'tables/TRAIN_TARGET_OVERLAP.csv',overlap)
    write_json(Path(run)/'training/KNOWN_IMAGES.json',{'banks':known,'scope':'fresh_native_TrainCore_and_TrainDev; no historical materials'})
    write_bank_provenance(run,config)
    write_json(Path(run)/'PREPARED.json',{'cases':statuses,'target_AP_inspected':False,'training_enabled':False,
               'raw_rebuild_manifest_sha':sha(base/'COMPLETE.json')})
    return statuses
