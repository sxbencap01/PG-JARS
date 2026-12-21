"""Local annotation adapters and metadata-only role preparation.

Image data may be shared outside the checkout. Experiment code, labels,
memberships and detector weights are local to this checkout.
"""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import csv
import hashlib
import xml.etree.ElementTree as ET
import zipfile
import json
import numpy as np
from .io import ROOT, read, write_json, write_csv, identity, sha
from .grouping import apply_confirmed_groups
from .permissions import ROLE_NAMES, write_bank_provenance, audit_declared_training_groups

EXDARK_TO_COCO = {
    'People': 1, 'Bicycle': 2, 'Car': 3, 'Motorbike': 4, 'Bus': 6, 'Boat': 9,
    'Cat': 17, 'Dog': 18, 'Bottle': 44, 'Cup': 47, 'Chair': 62, 'Table': 67,
}
VOC_TO_COCO = {
    'person': 1, 'bicycle': 2, 'car': 3, 'motorbike': 4, 'aeroplane': 5,
    'bus': 6, 'train': 7, 'boat': 9, 'bird': 16, 'cat': 17,
    'dog': 18, 'horse': 19, 'sheep': 20, 'cow': 21, 'bottle': 44,
    'chair': 62, 'sofa': 63, 'pottedplant': 64, 'diningtable': 67, 'tvmonitor': 72,
}

def subset(data,ids):
    ids=set(map(int,ids))
    return {**data,'images':[im for im in data['images'] if int(im['id']) in ids],
            'annotations':[a for a in data['annotations'] if int(a['image_id']) in ids]}

def image_path(paths,image):
    p=Path(str(image.get('absolute_image_path',image['file_name'])).replace('\\','/'))
    return p if p.is_absolute() else Path(paths['dataset_root'])/p

def validate(data,paths=None,check_files=False):
    images=data['images'];ids={int(im['id']) for im in images};cats={int(c['id']) for c in data['categories']}
    if len(ids)!=len(images):raise ValueError('Duplicate image ids')
    aid=set()
    for a in data['annotations']:
        if a['id'] in aid or int(a['image_id']) not in ids or int(a['category_id']) not in cats:raise ValueError('Invalid annotation identity')
        aid.add(a['id'])
        if len(a['bbox'])!=4 or not np.isfinite(a['bbox']).all() or min(a['bbox'][2:])<=0:raise ValueError('Invalid native bbox')
    if check_files:
        missing=[str(image_path(paths,im)) for im in images if not image_path(paths,im).is_file()]
        if missing:raise FileNotFoundError(f'{len(missing)} images not ready. Examples: {missing[:3]}. Downloads are never cancelled or modified.')

def project(data,mapping,panel,unmapped_ignore=()):
    mapping={int(k):int(v) for k,v in mapping.items()};panel=list(map(int,panel));result=deepcopy(data)
    by_image={int(im['id']):im for im in result['images']}
    for im in result['images']:im.setdefault('ignore_regions',[])
    annotations=[]
    for a in result['annotations']:
        cid=int(a['category_id'])
        if not a.get('retain_toolkit_ignore',1) or cid in unmapped_ignore:
            by_image[int(a['image_id'])]['ignore_regions'].append(a['bbox']);continue
        if cid not in mapping or mapping[cid] not in panel:continue
        a['category_id']=mapping[cid];a.setdefault('iscrowd',0);a.setdefault('area',a['bbox'][2]*a['bbox'][3]);annotations.append(a)
    result['annotations']=annotations
    names={mapping[int(c['id'])]:c['name'] for c in data['categories'] if int(c['id']) in mapping}
    result['categories']=[{'id':c,'name':names.get(c,str(c))} for c in panel]
    return result

def native_visdrone(name):
    ds=read(ROOT/'inputs/annotations'/f'{name}.json.gz')
    aliases=read(ROOT/'inputs/annotations/group_aliases.json')
    for im in ds['images']:
        im['file_name']=im['file_name'].replace('\\','/')
        original='visdrone_seq:'+Path(im['file_name']).stem.split('_')[0]
        im['group_id']=aliases['operational_group_aliases'].get(original,original)
        if im['group_id']!=original:im['original_group_id']=original
    return ds

def native_coco(paths):
    ds=read(ROOT/'inputs/annotations/coco_val2017.json')
    for im in ds['images']:
        im['file_name']=str(Path(paths['coco_image_dir'])/Path(im['file_name']).name).replace('\\','/')
        im['group_id']=f'coco_image:{im["id"]}';im['ignore_regions']=[]
    return ds

def native_aitod(paths):
    rows=list(csv.DictReader((ROOT/'inputs/annotations/aitod_parent_roles.csv').open(encoding='utf-8-sig')))
    eligible_roles={'Source_Reserve','Target_CalPool','Target_Eval'}
    wanted=defaultdict(set)
    for row in rows:
        if row['role'] in eligible_roles:wanted[Path(row['img_path']).parent.name].add(Path(row['img_path']).name)
    native={};native_annotations={}
    with zipfile.ZipFile(ROOT/'inputs/annotations/aitod_native_annotations.zip') as archive:
        for split,names in wanted.items():
            raw=json.loads(archive.read(f'annotations/aitod_{split}_v1.json'))
            native[split]={Path(im['file_name']).name:im for im in raw['images'] if Path(im['file_name']).name in names}
            native_ids={im['id'] for im in native[split].values()};by_id=defaultdict(list)
            for a in raw['annotations']:
                if a['image_id'] in native_ids:by_id[a['image_id']].append({k:a[k] for k in ['bbox','category_id','area','iscrowd'] if k in a})
            native_annotations[split]=by_id
    images=[];annotations=[];roles=defaultdict(list)
    for i,row in enumerate(rows,1):
        if row['role'] not in eligible_roles:continue
        p=Path(row['img_path'])
        lower=[s.lower() for s in p.parts]
        if 'aitod' in lower:
            j=lower.index('aitod');p=Path(paths['dataset_root']).joinpath(*p.parts[j:])
        split=p.parent.name
        if p.name not in native.get(split,{}):raise ValueError(f'Image has no matching native AI-TOD annotation: {split}/{p.name}')
        original=native[split][p.name]
        im={'id':i,'file_name':str(p),'width':int(original['width']),'height':int(original['height']),'group_id':row['group_key'],'source':row['source'],
            'native_image_id':original['id'],'native_split':split,'GT_source':'native_COCO_annotations','ignore_regions':[]}
        images.append(im);roles[row['role']].append(i)
        for a in native_annotations[split][original['id']]:
            annotations.append({**a,'id':len(annotations)+1,'image_id':i,'iscrowd':int(a.get('iscrowd',0))})
    return {'images':images,'annotations':annotations,'categories':[{'id':i,'name':n} for i,n in enumerate(['airplane','bridge','storage-tank','ship','swimming-pool','vehicle','person','wind-mill'],1)]},roles

def native_bdd(paths,exclude_previous=True):
    label=Path(paths['dataset_root'])/paths['bdd_labels'];imgdir=Path(paths['dataset_root'])/paths['bdd_image_dir']
    if not label.is_file():raise FileNotFoundError(f'BDD labels not ready: {label}; leave the existing download running')
    raw=read(label)
    if not isinstance(raw,list):raise ValueError('Expected official BDD list-format detection labels; convert explicitly rather than guessing IDs')
    previous=read(ROOT/'inputs/exclusions/previous_bdd_access.json');blocked=set(previous['filename_prefix_groups']) if exclude_previous else set()
    images=[];annotations=[];missing=[];excluded=0
    names={'car':3,'bus':6,'truck':8}
    for row in sorted(raw,key=lambda r:r['name']):
        name=Path(row['name']).name;group=Path(name).stem.split('-')[0]
        if group in blocked:excluded+=1;continue
        p=imgdir/name
        if not p.is_file():missing.append(name);continue
        from PIL import Image
        with Image.open(p) as im:width,height=im.size
        iid=len(images)+1
        images.append({'id':iid,'file_name':str(p),'width':width,'height':height,'group_id':'bdd_prefix:'+group,
                       'group_unit':'conservative_filename_prefix_not_verified_physical_ride','ignore_regions':[],
                       'timeofday':(row.get('attributes') or {}).get('timeofday','undefined')})
        for lb in row.get('labels',[]) or []:
            if lb.get('category') not in names or 'box2d' not in lb:continue
            box=lb['box2d'];x,y,x2,y2=map(float,[box['x1'],box['y1'],box['x2'],box['y2']])
            if x2<=x or y2<=y:raise ValueError('Invalid BDD native bbox')
            attrs=lb.get('attributes') or {}
            annotations.append({'id':len(annotations)+1,'image_id':iid,'category_id':names[lb['category']],
                                'bbox':[x,y,x2-x,y2-y],'area':(x2-x)*(y2-y),'iscrowd':int(bool(attrs.get('crowd',False))),
                                'paper1_ignore':int(bool(attrs.get('ignore',False)))})
    if missing:raise FileNotFoundError(f'BDD download is incomplete: {len(missing)} eligible labelled images missing; no outputs were inspected')
    return {'images':images,'annotations':annotations,'categories':[{'id':c,'name':n} for n,c in names.items()],
            'provenance':{'label_sha':sha(label),'excluded_previously_accessed_images':excluded,'previous_access_policy':'whole filename-prefix groups excluded' if exclude_previous else 'reanalysis_previously_accessed'}}

def native_exdark(paths,exclude_shas=()):
    """Exclusively Dark (CVIU 2019) low-light cross-domain benchmark.

    Assigns byte-SHA group_id so identical images inside ExDark stay in the
    same operational cluster, and excludes any byte-identical overlap with Source.
    """
    base=Path(paths['dataset_root'])/paths['exdark_dir']
    meta_path=Path(paths['dataset_root'])/paths['exdark_metadata']
    if not meta_path.is_file():raise FileNotFoundError(f'ExDark metadata not ready: {meta_path}')
    by_file=defaultdict(list)
    with meta_path.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):by_file[row['file_name']].append(row)
    blocked=set(exclude_shas);images=[];annotations=[];excluded=0;missing=[]
    for fn in sorted(by_file):
        p=base/fn
        if not p.is_file():missing.append(fn);continue
        digest=sha(p)
        if digest in blocked:excluded+=1;continue
        rows=by_file[fn];width=int(float(rows[0]['img_w']));height=int(float(rows[0]['img_h']))
        iid=len(images)+1
        images.append({'id':iid,'file_name':str(p),'width':width,'height':height,
                       'group_id':'exdark_sha:'+digest[:16],'group_unit':'byte_dedup_scene_cluster','ignore_regions':[]})
        for r in rows:
            cid=EXDARK_TO_COCO.get(r['class'])
            if cid is None:continue
            x,y,w,h=map(float,[r['x'],r['y'],r['w'],r['h']])
            if w<=0 or h<=0:continue
            annotations.append({'id':len(annotations)+1,'image_id':iid,'category_id':cid,
                                'bbox':[x,y,w,h],'area':w*h,'iscrowd':0,'paper1_ignore':0})
    if missing:raise FileNotFoundError(f'ExDark incomplete: {len(missing)} images missing')
    result={'images':images,'annotations':annotations,'categories':[{'id':c,'name':n} for n,c in sorted(EXDARK_TO_COCO.items(),key=lambda kv:kv[1])],
            'provenance':{'metadata_sha':sha(meta_path),'excluded_source_byte_overlaps':excluded}}
    return apply_confirmed_groups(result,'exdark')

def native_voc2007(paths,exclude_shas=()):
    """PASCAL VOC 2007 (trainval + test, 9,963 images, 20 COCO-aligned classes).

    Maps official VOC difficult=1 objects to paper1_ignore=1 (never crowd),
    preserving native non-crowd ignore semantics.
    """
    base=Path(paths['dataset_root'])/paths['voc2007_dir']
    ann_dir=base/'Annotations';img_dir=base/'JPEGImages'
    if not ann_dir.is_dir() or not img_dir.is_dir():raise FileNotFoundError(f'VOC2007 not ready: {base}')
    xmls=sorted(ann_dir.glob('*.xml'))
    if not xmls:raise FileNotFoundError(f'No VOC2007 XML annotations in {ann_dir}')
    blocked=set(exclude_shas);images=[];annotations=[];excluded=0;missing=[]
    for xp in xmls:
        root=ET.parse(xp).getroot()
        fn=root.find('filename').text.strip();p=img_dir/fn
        if not p.is_file():missing.append(fn);continue
        digest=sha(p)
        if digest in blocked:excluded+=1;continue
        width=int(root.find('size/width').text);height=int(root.find('size/height').text)
        iid=len(images)+1
        images.append({'id':iid,'file_name':str(p),'width':width,'height':height,
                       'group_id':'voc2007_sha:'+digest[:16],'group_unit':'byte_dedup_scene_cluster','ignore_regions':[]})
        for obj in root.findall('object'):
            cname=obj.find('name').text.strip()
            cid=VOC_TO_COCO.get(cname)
            if cid is None:continue
            diff=int(obj.find('difficult').text) if obj.find('difficult') is not None else 0
            bb=obj.find('bndbox')
            x1,y1,x2,y2=[float(bb.find(k).text) for k in ('xmin','ymin','xmax','ymax')]
            if x2<x1 or y2<y1:raise ValueError('Invalid VOC inclusive bbox')
            x1,y1=x1-1.,y1-1.
            w,h=x2-x1,y2-y1
            annotations.append({'id':len(annotations)+1,'image_id':iid,'category_id':cid,
                                'bbox':[x1,y1,w,h],'area':w*h,'iscrowd':0,'paper1_ignore':int(diff>0)})
    if missing:raise FileNotFoundError(f'VOC2007 incomplete: {len(missing)} images missing')
    return {'images':images,'annotations':annotations,'categories':[{'id':c,'name':n} for n,c in sorted(VOC_TO_COCO.items(),key=lambda kv:kv[1])],
            'provenance':{'xml_count':len(xmls),'excluded_source_byte_overlaps':excluded}}

def group_split(data,cal_images,eval_images,seed):
    groups=defaultdict(list)
    for im in data['images']:groups[str(im['group_id'])].append(im['id'])
    ordered=sorted(groups,key=lambda g:hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    cal=[];ev=[]
    for group in ordered:
        if len(cal)<cal_images:cal.extend(groups[group])
        elif eval_images is None or len(ev)<eval_images:ev.extend(groups[group])
    if len(cal)<cal_images or (eval_images is not None and len(ev)<eval_images):raise ValueError('Not enough independent group capacity for frozen roles')
    return {'Cal':subset(data,cal),'Eval':subset(data,ev)}

def role_audit(roles,panel,gate=None,strict_gate=None):
    """Audit role support; always records strict_gate_pass alongside enforcement gate."""
    records=[];seen={}
    ref_gate=strict_gate or gate
    for role,ds in roles.items():
        groups={str(im['group_id']) for im in ds['images']};seen[role]=groups
        by_id={int(im['id']):str(im['group_id']) for im in ds['images']}
        for cid in panel:
            gt=[a for a in ds['annotations'] if a['category_id']==cid and not a.get('iscrowd',0) and not a.get('paper1_ignore',0)]
            positive={by_id[int(a['image_id'])] for a in gt};ok=bool(gt);strict_ok=bool(gt)
            if gate and role=='Eval':ok=len(gt)>=gate['eval_GT_per_class'] and len(positive)>=gate['eval_positive_groups_per_class'] and len(groups)>=gate['eval_groups']
            if gate and role=='Cal':ok=len(positive)>=gate['cal_positive_groups_per_class']
            if ref_gate and role=='Eval':strict_ok=len(gt)>=ref_gate['eval_GT_per_class'] and len(positive)>=ref_gate['eval_positive_groups_per_class'] and len(groups)>=ref_gate['eval_groups']
            if ref_gate and role=='Cal':strict_ok=len(positive)>=ref_gate['cal_positive_groups_per_class']
            records.append({'role':role,'class':cid,'images':len(ds['images']),'groups':len(groups),'positive_GT':len(gt),'positive_groups':len(positive),'support_pass':ok,'strict_gate_pass':strict_ok})
    if 'Cal' in seen and 'Eval' in seen and seen['Cal']&seen['Eval']:raise ValueError('Cal/Eval group leakage')
    return records

def prepare(run,config):
    """No model loading, prediction access, or target-AP access in this stage."""
    if config.get('raw_bank',{}).get('enabled'):
        from .raw_preparation import prepare_cases
        return prepare_cases(run,config)
    paths=read(ROOT/'configs/paths.json');members=read(ROOT/'inputs/annotations/memberships.json');statuses=[]
    coco=native_coco(paths);vd=native_visdrone('development');explore=native_visdrone('exploratory')
    rng=np.random.default_rng(config['seed']);coco_order=rng.permutation(sorted(im['id'] for im in coco['images'])).tolist()
    reserve=subset(coco,coco_order[:2500]);rest=coco_order[2500:]
    cal=subset(coco,rest[:500]);ev=subset(coco,rest[500:])
    reserve_vd=subset(vd,set(im['id'] for im in vd['images'])-set(members['core']))
    ai,airoles=native_aitod(paths)
    write_csv(run/'tables/validation/AI_TOD_NATIVE_GEOMETRY_EXCEPTIONS.csv',[{'image':im['file_name'],'width':im['width'],'height':im['height'],
          'native_image_id':im['native_image_id'],'native_split':im['native_split'],'GT_source':im['GT_source']} for im in ai['images'] if (im['width'],im['height'])!=(800,800)],
          fields=['image','width','height','native_image_id','native_split','GT_source'])
    val_images=[im for im in vd['images'] if '/val/' in im['file_name']];val_ids={im['id'] for im in val_images}
    transfer_vd={'images':val_images+explore['images'],'annotations':[a for a in vd['annotations'] if a['image_id'] in val_ids]+explore['annotations'],'categories':vd['categories']}
    metadata={
        'coco_control':{'Source':reserve,'Cal':cal,'Eval':ev},
        'coco_visdrone':{'Source':reserve,**group_split(transfer_vd,config['roles']['visdrone_cal_images'],None,config['seed']+1)},
        'aerial_uavdt':{'Source':reserve_vd,**group_split(read(ROOT/'inputs/annotations/uavdt_unused24.json.gz'),config['roles']['uavdt_cal_images'],None,config['seed']+2)},
        'aitod_control':{'Source':subset(ai,airoles['Source_Reserve']),'Cal':subset(ai,airoles['Target_CalPool']),'Eval':subset(ai,airoles['Target_Eval'])}}
    if config.get('legacy_bank_comparison',True):metadata['aerial_uavdt32']=metadata['aerial_uavdt']
    coco_source_shas=None
    def _coco_shas():
        nonlocal coco_source_shas
        if coco_source_shas is None:
            coco_source_shas={sha(image_path(paths,im)) for im in reserve['images']}
        return coco_source_shas
    if config.get('external_bdd',True):
        bdd=native_bdd(paths,config['roles']['bdd_exclude_previous'])
        metadata['coco_bdd']={'Source':reserve,**group_split(bdd,config['roles']['bdd_cal_images'],config['roles']['bdd_eval_images'],config['seed']+3)}
    if config.get('external_exdark',False):
        exdark=native_exdark(paths,exclude_shas=_coco_shas())
        metadata['coco_exdark']={'Source':reserve,**group_split(exdark,config['roles']['exdark_cal_images'],config['roles']['exdark_eval_images'],config['seed']+4)}
    if config.get('external_voc2007',False):
        voc=native_voc2007(paths,exclude_shas=_coco_shas())
        metadata['coco_voc2007']={'Source':reserve,**group_split(voc,config['roles']['voc2007_cal_images'],config['roles']['voc2007_eval_images'],config['seed']+5)}
    external_cases={'coco_bdd','coco_exdark','coco_voc2007'}
    for name,roles in metadata.items():
        case=config['cases'][name];projected={}
        for role,ds in roles.items():
            mapping=case['source_map'] if role=='Source' else case['target_map']
            projected[role]=project(ds,mapping,case['panel'],case.get('target_unmapped_ignore',[]) if role!='Source' else [])
            projected[role]['paper1_role']=ROLE_NAMES[role]
            if case.get('class_names'):
                projected[role]['categories']=[{'id':int(c),'name':case['class_names'][str(c)]} for c in case['panel']]
            validate(projected[role],paths,check_files=True)
        audit=role_audit(projected,case['panel'],config['support_gate'] if name in external_cases else None,strict_gate=config['support_gate'])
        write_csv(run/'tables'/name/'ROLE_SUPPORT.csv',audit)
        if not all(r['support_pass'] for r in audit):raise ValueError(f'{name}: metadata support gate failed; do not infer models')
        for role,ds in projected.items():write_json(run/'datasets'/name/(role+'.json.gz'),{**ds,'paper1_role':ROLE_NAMES[role]})
        role_label=('new_group_holdout_within_external_collection' if name=='coco_bdd' and config['roles']['bdd_exclude_previous']
                    else 'external_cross_domain_benchmark' if name in {'coco_exdark','coco_voc2007'} else 'development')
        manifest={'case':name,'bank':case['bank'],'role_shas':{role:identity(ds) for role,ds in projected.items()},'prediction_accessed':False,
                  'case_role':role_label,'strict_gate_all_pass':all(r['strict_gate_pass'] for r in audit),
                  'notes':'Group IDs are operational sampling units; physical collection independence is not inferred from filenames.'}
        write_json(run/'datasets'/name/'MANIFEST.json',manifest);statuses.append(manifest)
    for key in ['O','M','J','G']:
        if not set(members[key])<=set(im['id'] for im in reserve_vd['images']):raise ValueError('Historical list is not a subset of the frozen non-training Pool')
    hist={'Development':reserve_vd,'A':explore,'memberships':members}
    write_json(run/'datasets/historical/metadata.json.gz',hist)
    core_vd_groups={str(im['group_id']) for im in vd['images'] if im['id'] in set(members['core'])}
    with (ROOT/'inputs/annotations/aitod_parent_roles.csv').open(encoding='utf-8-sig') as stream:
        ai_training_rows=[row for row in csv.DictReader(stream) if row['role']=='Train_Core']
    ai_core_groups={str(row['group_key']) for row in ai_training_rows}
    vd_training=[{'file':str(image_path(paths,im)),'group_id':str(im['group_id'])} for im in vd['images'] if im['id'] in set(members['core'])]
    ai_training=[]
    for row in ai_training_rows:
        original=Path(row['img_path']);lower=[x.lower() for x in original.parts]
        if 'aitod' in lower:original=Path(paths['dataset_root']).joinpath(*original.parts[lower.index('aitod'):])
        ai_training.append({'file':str(original),'group_id':str(row['group_key'])})
    write_json(run/'training/KNOWN_IMAGES.json',{'banks':{'aerial':vd_training,'visdrone32':vd_training,'aitod':ai_training},
               'scope':'declared_local_training_corpora; upstream_pretraining_unknown; no_training_executed'})
    audit_declared_training_groups(run,config,core_vd_groups,ai_core_groups)
    write_bank_provenance(run,config)
    write_json(run/'PREPARED.json',{'cases':statuses,'target_AP_inspected':False,'training_enabled':False})
    return statuses
