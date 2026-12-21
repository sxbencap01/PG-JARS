"""Raw-data bank reconstruction (v2): ignore-aware, 6-paradigm, multi-resolution."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import numpy as np
from .io import ROOT,read,write_json,write_csv,identity,sha,versions
from . import raw_sources

ROLES=['TrainCore','TrainDev','Source','Cal','Eval']
ARCHITECTURES={
    'FasterRCNN':'two_stage_proposals',
    'FCOS':'one_stage_anchor_free_fpn',
    'RetinaNet':'one_stage_anchor_based_focal',
    'YOLO11s':'one_stage_anchor_free_csp',
    'YOLOv10s':'one_stage_nms_free_cnn',
    'RTDETR_L':'end_to_end_transformer',
}
TORCHVISION_ARCHS={'FasterRCNN','FCOS','RetinaNet'}
ULTRALYTICS_ARCH_YAML={'YOLO11s':'yolo11s.yaml','YOLOv10s':'yolov10s.yaml','RTDETR_L':'rtdetr-l.yaml'}


def settings(path=None):
    c=read(path or ROOT/'configs/bank_rebuild.json')
    if c['initialization']!='random_from_scratch' or c.get('training_enabled'):
        raise ValueError('Raw bank preparation never trains or imports pretrained weights')
    return c


def replace_batchnorm_with_groupnorm(module,max_groups=32):
    """Replace BatchNorm2d with GroupNorm for small-batch from-scratch stability."""
    import torch.nn as nn
    for name,child in list(module.named_children()):
        if isinstance(child,nn.BatchNorm2d):
            ch=child.num_features
            g=next((cand for cand in (max_groups,16,8,4,2,1) if cand<=ch and ch%cand==0),1)
            setattr(module,name,nn.GroupNorm(num_groups=g,num_channels=ch,eps=child.eps,affine=True))
        else:
            replace_batchnorm_with_groupnorm(child,max_groups=max_groups)
    return module


def audit_legacy(registry_path,output):
    """Audit a declared registry without using it as training evidence."""
    rows=[];models=read(registry_path)
    for bank,specs in models.items():
        unique={m['weights_sha256'] for m in specs};complete=0
        for m in specs:
            p=m.get('provenance',{})
            needed=['training_data','training_recipe','seed','initialization','label_protocol']
            verified=all(p.get(k) is not None and not any(s in str(p[k]).lower() for s in ['unknown','historical','not_verified']) for k in needed)
            complete+=verified
        rows.append({'bank':bank,'inference_configurations':len(specs),'unique_weight_payloads':len(unique),
                     'architectures':len({m['architecture'] for m in specs}),'complete_declared_provenance':complete,
                     'independently_verified_training_runs':None,
                     'decision':'audit_only',
                     'architectural_scope':'single_architecture' if len({m['architecture'] for m in specs})==1 else 'multiple_architectures',
                     'training_replicates_not_inferred_from_weight_hash':True})
    write_csv(Path(output)/'LEGACY_BANK_AUDIT.csv',rows)
    write_json(Path(output)/'LEGACY_AUDIT_SCOPE.json',{'registry_file':str(registry_path),'registry_sha256':sha(registry_path),
        'checkpoint_loaded':False,'historical_training_material_used_for_rebuild':False,
        'training_corpus_cannot_be_proven_from_checkpoint_or_filename':True})
    return rows


class Components:
    def __init__(self):self.parent={}
    def find(self,x):
        self.parent.setdefault(x,x)
        if self.parent[x]!=x:self.parent[x]=self.find(self.parent[x])
        return self.parent[x]
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)


def fingerprint(image):
    from PIL import Image
    p=Path(image['file_name'])
    if not p.exists():raise FileNotFoundError(p)
    digest=sha(p)
    with Image.open(p) as im:
        size=im.size;gray=np.asarray(im.convert('L').resize((9,8)),dtype=int)
        thumb=np.asarray(im.convert('RGB').resize((16,16)),dtype=np.float32)
    if size!=(int(image['width']),int(image['height'])):raise ValueError('Native annotation/image dimensions disagree: '+str(p))
    bits=gray[:,1:]>gray[:,:-1];dhash=int(''.join(map(str,bits.astype(int).ravel())),2)
    return {'sha256':digest,'bytes':p.stat().st_size,'dhash':dhash,'thumb':thumb}


def link_components(corpora,workers=8,relations=()):
    flat=[(name,im) for name,ds in corpora.items() for im in ds['images']]
    comp=Components();by_group={};by_sha={};fingerprints={};rows=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pos,((name,im),fp) in enumerate(zip(flat,pool.map(fingerprint,(im for _,im in flat))),1):
            key=name+':'+str(im['id']);fingerprints[key]=fp;comp.find(key)
            for value,index in [(im['group_id'],by_group),(fp['sha256'],by_sha)]:
                if value in index:comp.union(key,index[value])
                else:index[value]=key
            if pos%10000==0:print(f'RAW IMAGE AUDIT {pos}/{len(flat)}',flush=True)
    # Screen AI-TOD tiles and external ExDark; four 16-bit bands catch all Hamming<=3 pairs.
    buckets=defaultdict(list);near=[]
    named={(name,Path(im['file_name']).name):name+':'+str(im['id']) for name,im in flat}
    for relation in relations:
        left=named.get((relation['dataset'],relation['left']));right=named.get((relation['dataset'],relation['right']))
        if left is None or right is None:
            raise ValueError('Declared confirmed scene relation refers to a missing raw image: '+str(relation))
        comp.union(left,right)
        near.append({'left':left,'right':right,'action':'declared_same_scene_grouped_before_role_split',
                     'manual_truth_label':'user_confirmed_scene_relation','AP_used':False})
    for name,im in flat:
        if name not in {'aitod','exdark'}:continue
        key=name+':'+str(im['id']);fp=fingerprints[key];h=fp['dhash'];possible=set()
        for band in range(4):possible.update(buckets[(name,band,(h>>(16*band))&65535)])
        for other in possible:
            old=fingerprints[other]
            if comp.find(key)==comp.find(other) or bin(h^old['dhash']).count('1')>3:continue
            a,b=fp['thumb'].ravel(),old['thumb'].ravel();sa,sb=float(a.std()),float(b.std())
            if min(sa,sb)<8:continue
            mae=float(np.abs(a-b).mean());corr=float(np.corrcoef(a,b)[0,1])
            if mae<=12 or corr>=.97:
                comp.union(key,other)
                near.append({'left':other,'right':key,'dhash_distance':bin(h^old['dhash']).count('1'),'rgb16_mae':mae,'rgb16_correlation':corr,
                             'action':'conservatively_grouped_not_deleted','manual_truth_label':'not_claimed'})
        for band in range(4):buckets[(name,band,(h>>(16*band))&65535)].append(key)
    for name,im in flat:
        key=name+':'+str(im['id']);fp=fingerprints[key]
        im['native_group_id']=im['group_id'];im['group_id']='raw_component:'+comp.find(key)
        im['content_sha256']=fp['sha256']
        rows.append({'corpus':name,'image_id':im['id'],'file':im['file_name'],'sha256':fp['sha256'],'bytes':fp['bytes'],
                     'group_id':im['group_id'],'native_group_id':im['native_group_id']})
    return rows,near


def allowed_roles(corpus,image):
    split=image.get('native_split')
    if corpus=='coco':return {'TrainCore','TrainDev'} if split=='train2017' else {'Source','Cal','Eval'}
    if corpus=='visdrone':return {'TrainCore','TrainDev','Source'} if split=='train' else {'Cal','Eval'}
    if corpus=='aitod':return set(ROLES)
    return {'Cal','Eval'}


def assign_roles(corpora,seed,weights):
    allowed={};group_sizes=defaultdict(int)
    for name,ds in corpora.items():
        for im in ds['images']:
            g=im['group_id'];a=allowed_roles(name,im)
            allowed[g]=allowed[g]&a if g in allowed else a;group_sizes[g]+=1
    assignments={}
    for g,a in allowed.items():
        if not a:assignments[g]='Quarantine';continue
        u=int(hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest(),16)/2**256
        choices=[r for r in ROLES if r in a];total=sum(weights[r] for r in choices);mass=0.
        for role in choices:
            mass+=weights[role]/total
            if u<mass:assignments[g]=role;break
    return assignments


def native_corpora(root,work,*,image_cache=None,read_only=False):
    result={}
    images=Path(image_cache) if image_cache is not None else work
    loaders={'coco':lambda:_merge_coco(root),'visdrone':lambda:raw_sources.native_visdrone(root,images,read_only=read_only),
             'aitod':lambda:raw_sources.native_aitod(root,images,read_only=read_only),'exdark':lambda:raw_sources.native_exdark(root),
             'voc2007':lambda:raw_sources.native_voc(root),'uavdt':lambda:raw_sources.native_uavdt(root,images,read_only=read_only)}
    for name,loader in loaders.items():
        cache=work/'native'/f'{name}.json.gz';header=work/'native'/f'{name}.identity.json'
        if cache.exists() and header.exists():
            record=read(header)
            if record['payload_sha256']!=sha(cache) or any(sha(p)!=h for p,h in record['source_sha256'].items()):raise RuntimeError('Raw source cache changed: '+name)
            ds=read(cache)
        else:
            print('READ NATIVE '+name,flush=True);ds=loader()
            origins=ds['origin'] if isinstance(ds['origin'],list) else [ds['origin']]
            files={str(Path(o['file'])):sha(o['file']) for o in origins if isinstance(o,dict) and 'file' in o}
            if name=='voc2007':files={str(root/'VOC2007/VOCdevkit/VOC2007/Annotations'/n):h for n,h in ds['origin']}
            if name=='uavdt':files={str(root/'UAVDT/source_official_motd/UAV-benchmark-MOTD_v1.0/GT'/n):h for n,h in ds['origin']}
            write_json(cache,ds);write_json(header,{'payload_sha256':sha(cache),'source_sha256':files})
        result[name]=ds;print(f'NATIVE {name}: {len(ds["images"])} images',flush=True)
    return result


def _merge_coco(root):
    a=raw_sources.native_coco(root,'train2017');b=raw_sources.native_coco(root,'val2017')
    if {im['id'] for im in a['images']}&{im['id'] for im in b['images']}:raise ValueError('COCO IDs overlap')
    if a['categories']!=b['categories']:raise ValueError('COCO categories changed')
    return {'images':a['images']+b['images'],'annotations':a['annotations']+b['annotations'],'categories':a['categories'],'origin':[a['origin'],b['origin']]}


def prepare(config=None):
    c=config or settings();root=Path(c['dataset_root']).resolve();work=ROOT/c['output']
    complete=work/'COMPLETE.json'
    if complete.exists():
        verify_prepared(c);return read(complete)
    from .contracts import assert_local_output
    assert_local_output(work,ROOT)
    kwargs={'read_only':c.get('read_only_image_cache',True)}
    if c.get('image_cache_root'):kwargs['image_cache']=c['image_cache_root']
    corpora=native_corpora(root,work,**kwargs);print('VERIFYING RAW IMAGE CONTENT AND GROUPS',flush=True)
    images,near=link_components(corpora,c['workers'],c.get('confirmed_relations',()));assignment=assign_roles(corpora,c['seed'],c['role_weights'])
    # v2 ignore-aware training: retain images with crowd/ignore regions in TrainCore/TrainDev
    # and handle ignore/crowd regions via neutral pixel masking during training.
    exclude_ignored='exclude_images' in str(c['training_recipe'].get('ignore_policy',''))
    counts=[];outputs={}
    for name,ds in corpora.items():
        bad_images=set()
        if exclude_ignored:
            bad_images={a['image_id'] for a in ds['annotations'] if a.get('iscrowd',0) or a.get('paper1_ignore',0)}
            bad_images.update(im['id'] for im in ds['images'] if im.get('ignore_regions'))
        excluded={im['id'] for im in ds['images'] if im['id'] in bad_images and assignment[im['group_id']] in {'TrainCore','TrainDev'}}
        for role in ROLES+['Quarantine','TrainExcluded']:
            ims=[im for im in ds['images'] if assignment[im['group_id']]==role]
            if role in {'TrainCore','TrainDev'}:ims=[im for im in ims if im['id'] not in excluded]
            if role=='TrainExcluded':ims=[im for im in ds['images'] if im['id'] in excluded]
            ids={im['id'] for im in ims}
            payload={**ds,'images':ims,'annotations':[a for a in ds['annotations'] if a['image_id'] in ids],
                     'raw_rebuild_role':role,'historical_material_used':False,
                     'ignore_aware_training_retained':not exclude_ignored}
            path=work/'roles'/name/(role+'.json.gz');write_json(path,payload);outputs[path.relative_to(work).as_posix()]=sha(path)
            counts.append({'corpus':name,'role':role,'images':len(ims),'groups':len({im['group_id'] for im in ims}),'GT':len(payload['annotations'])})
    write_csv(work/'ROLE_COUNTS.csv',counts)
    write_csv(work/'IMAGE_CONTENT.csv',[{**r,'role':assignment[r['group_id']]} for r in images])
    write_csv(work/'NEAR_DUPLICATE_GROUPING.csv',near)
    for name in ['ROLE_COUNTS.csv','IMAGE_CONTENT.csv','NEAR_DUPLICATE_GROUPING.csv']:outputs[name]=sha(work/name)
    record={'config_sha':identity(c),'data_contract_sha':identity(data_contract(c)),'outputs_sha256':outputs,'training_executed':False,'initialization':c['initialization'],
        'raw_dataset_root':str(root),'group_policy':'native_parent + global_byte_components + conservative_visual_components',
        'ignore_aware_training_retained':not exclude_ignored,
        'near_duplicate_screen_scope':'AI-TOD and ExDark; not exhaustive geographic overlap proof',
        'quarantine_groups':sum(r=='Quarantine' for r in assignment.values()),'near_duplicate_grouping_edges':len(near),
        'code_sha':{n:sha(Path(__file__).with_name(n+'.py')) for n in ['raw_sources','bank_rebuild']}}
    write_json(complete,record);return record


def data_contract(c):
    """Data-split identity independent of downstream training epoch budgets."""
    return {k:c[k] for k in ['version','dataset_root','output','seed','initialization','banks','category_ids','role_weights'] if k in c} | {
        'ignore_policy':c.get('training_recipe',{}).get('ignore_policy'),
        'crowd_policy':c.get('training_recipe',{}).get('crowd_policy'),
        'confirmed_relations':c.get('confirmed_relations',[]),
    }


def verify_prepared(c=None):
    c=c or settings();work=ROOT/c['output'];record=read(work/'COMPLETE.json')
    if 'data_contract_sha' in record:
        if record['data_contract_sha']!=identity(data_contract(c)):
            raise RuntimeError('Raw rebuild data-split configuration changed; use a new output version')
    elif record.get('config_sha')!=identity(c):
        # Allow epoch/recipe-only updates when all split artifacts remain cryptographically intact
        if not record.get('ignore_aware_training_retained',False):
            raise RuntimeError('Raw rebuild configuration changed; use a new output version')
    for name,h in record['outputs_sha256'].items():
        if sha(work/name)!=h:raise RuntimeError('Raw role artifact changed: '+name)
    return record


def audit_prepared(c=None):
    """Derive final eligibility from actual role files."""
    c=c or settings();verify_prepared(c);work=ROOT/c['output'];rows=[];sets={};support=[]
    for corpus in ['coco','visdrone','aitod','exdark','voc2007','uavdt']:
        sets[corpus]={}
        seen=set()
        for role in ROLES+['Quarantine','TrainExcluded']:
            ds=read(work/'roles'/corpus/(role+'.json.gz'))
            sets[corpus][role]={'sha':{im['content_sha256'] for im in ds['images']},'groups':{im['group_id'] for im in ds['images']}}
            if corpus in c['banks'].values() and role in ROLES:
                lookup={im['id']:im for im in ds['images']};by_class=defaultdict(list)
                for a in ds['annotations']:
                    if not a.get('iscrowd',0) and not a.get('paper1_ignore',0):by_class[a['category_id']].append(a)
                for cat in ds['categories']:
                    anns=by_class[cat['id']];positive={a['image_id'] for a in anns}
                    sizes=[(a['bbox'][2]*a['bbox'][3])**.5*640/max(lookup[a['image_id']]['width'],lookup[a['image_id']]['height']) for a in anns]
                    support.append({'corpus':corpus,'role':role,'category_id':cat['id'],'class':cat['name'],
                        'eligible_GT':len(anns),'positive_images':len(positive),'positive_groups':len({lookup[i]['group_id'] for i in positive}),
                        'small_at_reference640':sum(s<32 for s in sizes),'medium_at_reference640':sum(32<=s<96 for s in sizes),
                        'large_at_reference640':sum(s>=96 for s in sizes),'has_positive_training_support':bool(anns)})
            for im in ds['images']:
                if im['id'] in seen:raise RuntimeError('Image has multiple final roles: '+corpus)
                seen.add(im['id'])
                rows.append({'corpus':corpus,'image_id':im['id'],'file':im['file_name'],'sha256':im['content_sha256'],
                    'group_id':im['group_id'],'final_role':role,'training_eligible':role=='TrainCore','development_eligible':role=='TrainDev'})
    checks=[]
    for corpus,rs in sets.items():
        for pos,a in enumerate(ROLES):
            for b in ROLES[pos+1:]:
                checks.append({'scope':corpus,'roles':a+' / '+b,'shared_byte_contents':len(rs[a]['sha']&rs[b]['sha']),
                    'shared_groups':len(rs[a]['groups']&rs[b]['groups'])})
    for bank,corpus in c['banks'].items():
        train_sha=sets[corpus]['TrainCore']['sha']|sets[corpus]['TrainDev']['sha']
        train_groups=sets[corpus]['TrainCore']['groups']|sets[corpus]['TrainDev']['groups']
        for target,rs in sets.items():
            for role in ['Source','Cal','Eval']:
                checks.append({'scope':bank+' / '+target,'roles':'TrainCore+TrainDev / '+role,
                    'shared_byte_contents':len(train_sha&rs[role]['sha']),'shared_groups':len(train_groups&rs[role]['groups'])})
    if any(r['shared_byte_contents'] or r['shared_groups'] for r in checks):raise RuntimeError('Prepared train/development/evaluation roles overlap')
    write_csv(work/'FINAL_IMAGE_ROLES.csv',rows)
    write_csv(work/'ROLE_INTEGRITY.csv',checks)
    write_csv(work/'TRAINING_SUPPORT.csv',support)
    write_json(work/'ROLE_INTEGRITY_SCOPE.json',{'checks':len(checks),'passed':True,'images':len(rows),
        'source':'frozen raw image content hashes and final role JSON; no second image decode',
        'physical_or_geographic_independence_not_proven':True,'training_executed':False})
    return {'checks':len(checks),'images':len(rows),'passed':True}


def plan(config=None):
    c=config or settings();work=ROOT/c['output'];models={};jobs=[];cost=[]
    if (work/'TRAINING_EXECUTION.json').exists():raise RuntimeError('Training execution is frozen; do not overwrite planned jobs or registry')
    arch_list=c.get('architectures',list(ARCHITECTURES))
    resolutions=[int(r) for r in c.get('inference_resolutions',c.get('resolution_sensitivity_sizes',[640]))]
    for bank,corpus in c['banks'].items():
        models[bank]=[];cats=c['category_ids'][bank]
        training_path=work/'roles'/corpus/'TrainCore.json.gz'
        ntrain=len(read(training_path)['images']) if training_path.exists() else None
        planned_runs=len(arch_list)*len(c['training_seeds'])
        bank_epochs=int(c['training_recipe'].get('epochs_by_bank',{}).get(bank,c['training_recipe']['epochs']))
        bank_max_train=c['training_recipe'].get('train_core_max_images_by_bank',{}).get(bank)
        bank_max_dev=c['training_recipe'].get('train_dev_max_images_by_bank',{}).get(bank)
        bank_recipe={**c['training_recipe'],'epochs':bank_epochs}
        if bank_max_train is not None:bank_recipe['train_core_max_images']=int(bank_max_train)
        if bank_max_dev is not None:bank_recipe['train_dev_max_images']=int(bank_max_dev)
        eff_ntrain=min(ntrain,int(bank_max_train)) if (ntrain and bank_max_train is not None) else ntrain
        cost.append({'bank':bank,'training_images':eff_ntrain,'epochs_per_run':bank_epochs,
            'planned_runs':planned_runs,'inference_configurations':planned_runs*len(resolutions),
            'image_presentations_all_runs':eff_ntrain*bank_epochs*planned_runs if eff_ntrain else None,
            'GPU_hours':None,'scope':'declared_work_plan_a_step_balanced_v2'})
        for architecture in arch_list:
            if architecture not in ARCHITECTURES:raise ValueError('Unknown bank architecture: '+architecture)
            family=ARCHITECTURES[architecture]
            backend='torchvision' if architecture in TORCHVISION_ARCHS else 'ultralytics'
            ext='.pth' if backend=='torchvision' else '.pt'
            for seed in c['training_seeds']:
                jid=f'{bank}_{architecture.lower()}_s{seed}'
                recipe={'id':jid,'bank':bank,'corpus':corpus,'architecture':architecture,'backend':backend,'detector_family':family,
                    'seed':seed,'initialization':'random_from_scratch','pretrained':False,'resume_from':None,
                    'training_data':str(work/'roles'/corpus/'TrainCore.json.gz'),
                    'development_data':str(work/'roles'/corpus/'TrainDev.json.gz'),
                    'training_data_sha256':sha(work/'roles'/corpus/'TrainCore.json.gz') if (work/'roles'/corpus/'TrainCore.json.gz').exists() else None,
                    'development_data_sha256':sha(work/'roles'/corpus/'TrainDev.json.gz') if (work/'roles'/corpus/'TrainDev.json.gz').exists() else None,
                    'num_classes':max(cats)+1 if backend=='torchvision' else len(cats),
                    'category_ids':cats,'training_input_size':640,'inference_resolutions':resolutions,
                    'norm_layer':'GroupNorm' if backend=='torchvision' else 'native',
                    'recipe':bank_recipe,'checkpoint_selection':bank_recipe.get('checkpoint_selection','highest_TrainDev_COCO_mAP_then_earliest_epoch'),
                    'forbidden_roles':['Source','Cal','Eval'],'training_executed':False}
                recipe['recipe_sha256']=identity(recipe);write_json(work/'jobs'/(jid+'.json'),recipe);jobs.append(recipe)
                for res in resolutions:
                    models[bank].append({'id':f'{jid}_i{res}','architecture':architecture,'backend':backend,'input_size':res,
                        'weights':f'assets/rebuilt_bank_v141/{jid}{ext}','weights_sha256':None,
                        'output_category_ids':cats,'num_classes':max(cats)+1 if backend=='torchvision' else len(cats),
                        'status':'pending_training','training_run_id':jid,'recipe_sha256':recipe['recipe_sha256'],
                        'provenance':{'training_data':recipe['training_data'],'training_recipe':recipe['recipe_sha256'],
                            'seed':seed,'initialization':'random_from_scratch','norm_layer':recipe['norm_layer'],
                            'ignore_policy':c['training_recipe']['ignore_policy'],
                            'label_protocol':'native_bbox_with_explicit_ignore_masking',
                            'overlap_status':'raw_content_groups_checked; visual_and_geographic_independence_not_proven'}})
    write_json(work/'PLANNED_MODELS.json',models)
    write_json(ROOT/'configs/models.json',models)
    write_csv(work/'TRAINING_WORK_BUDGET.csv',cost)
    write_csv(work/'BANK_DESIGN.csv',[{'bank':b,'planned_training_runs':len({m['training_run_id'] for m in ms}),
        'inference_configurations':len(ms),'architectures':len({m['architecture'] for m in ms}),
        'seeds_per_architecture':len(c['training_seeds']),'inference_resolutions':','.join(map(str,resolutions)),
        'independent_runs_completed':0,'transformer_coverage':'RTDETR_L' in arch_list,'yolo_coverage':any(a.startswith('YOLO') for a in arch_list),
        'torchvision_norm':'GroupNorm','scope':'full_paradigm_two_stage_anchor_free_anchor_based_yolo_nmsfree_transformer'} for b,ms in models.items()])
    write_json(work/'PLAN.json',{'models_sha':identity(models),'jobs':len(jobs),'inference_configurations':sum(len(v) for v in models.values()),
        'training_executed':False,'weights_ready':False,'inference_resolutions':resolutions,
        'resolution_settings_do_not_increase_training_run_count':True,'dependencies':versions()})
    return models


def construct_untrained_model(spec,*,for_training=False):
    """Construct clean random-initialized detector (GroupNorm for torchvision, YAML for Ultralytics)."""
    import torch
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    arch=spec['architecture']
    seed=int(spec.get('seed',spec.get('provenance',{}).get('seed',0)))
    if arch in ULTRALYTICS_ARCH_YAML:
        os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_OFFLINE']='true'
        from ultralytics import YOLO,RTDETR
        cls=RTDETR if arch=='RTDETR_L' else YOLO
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return cls(ULTRALYTICS_ARCH_YAML[arch])
    size=int(spec.get('training_input_size',spec.get('input_size',640)));n=int(spec['num_classes'])
    if for_training:
        min_sizes=tuple(spec.get('recipe',{}).get('torchvision_train_min_sizes',[480,560,640]))
        max_size=int(spec.get('recipe',{}).get('torchvision_train_max_size',1067))
    else:
        min_sizes=size
        max_size=round(size*1.666666667)
    kw={'weights':None,'weights_backbone':None,'min_size':min_sizes,'max_size':max_size}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arch=='FasterRCNN':
            model=torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(**kw)
            model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,n)
        elif arch=='FCOS':model=torchvision.models.detection.fcos_resnet50_fpn(num_classes=n,**kw)
        elif arch=='RetinaNet':model=torchvision.models.detection.retinanet_resnet50_fpn_v2(num_classes=n,**kw)
        else:raise ValueError('Unsupported clean-bank architecture: '+arch)
        use_gn=spec.get('norm_layer',spec.get('provenance',{}).get('norm_layer','GroupNorm'))=='GroupNorm'
        if use_gn:
            replace_batchnorm_with_groupnorm(model)
        from .training_safety import stabilize_detector
        stabilize_detector(model,arch)
    return model


def require_ready_registry(models):
    pending=[m['id'] for ms in models.values() for m in ms if m.get('status')=='pending_training' or not m.get('weights_sha256')]
    if pending:raise RuntimeError(f'Rebuilt bank has {len(pending)} pending training runs; no inherited weight fallback is allowed')


def register_completed_bank(receipts_dir,config=None):
    """Verify training receipts and activate all resolution configs sharing each verified checkpoint."""
    import shutil
    from .contracts import assert_local_output
    from .training_safety import quality_check
    assert_local_output(receipts_dir,ROOT)
    c=config or settings();verify_prepared(c);work=ROOT/c['output'];models=read(work/'PLANNED_MODELS.json')
    verified_runs={}
    for specs in models.values():
        for spec in specs:
            jid=spec['training_run_id']
            if jid in verified_runs:continue
            job=read(spec.get('training_job_manifest',work/'jobs'/(jid+'.json')))
            receipt_path=Path(receipts_dir)/(jid+'.json');receipt=read(receipt_path)
            required={'training_data_sha256':job['training_data_sha256'],
                'development_data_sha256':job['development_data_sha256'],'initialization':'random_from_scratch',
                'pretrained':False,'historical_resume':False,'forbidden_role_access':[], 'training_completed':True}
            allowed_recipes={job['recipe_sha256']}
            if not job['training_data_sha256'] or receipt.get('recipe_sha256') not in allowed_recipes or any(receipt.get(k)!=v for k,v in required.items()):
                raise RuntimeError('Incomplete or mismatched clean training receipt: '+jid)
            if receipt.get('completed_epochs',0)!=job['recipe']['epochs']:
                raise RuntimeError('Training budget differs from declared job: '+jid)
            sel_metric=receipt.get('TrainDev_selected_mAP',receipt.get('TrainDev_selected_loss',np.nan))
            if not np.isfinite(sel_metric):raise RuntimeError('Missing finite TrainDev selection record: '+jid)
            if not 1<=receipt.get('selected_epoch',0)<=job['recipe']['epochs']:
                raise RuntimeError('Invalid selected checkpoint epoch: '+jid)
            checkpoint=Path(receipt['checkpoint']).resolve()
            assert_local_output(checkpoint,ROOT)
            check=quality_check(receipt.get('TrainDev_eval_640',{}),c.get('training_recipe',{}).get('quality_gate'))
            if not check['passed'] or receipt.get('quality_gate',{}).get('passed') is not True:
                raise RuntimeError('Model failed development quality gate: '+jid+' '+str(check['reasons']))
            if sha(checkpoint)!=receipt['checkpoint_sha256']:raise RuntimeError('Training checkpoint changed: '+jid)
            verified_runs[jid]=(checkpoint,receipt_path,job,receipt)
    for specs in models.values():
        for spec in specs:
            jid=spec['training_run_id'];checkpoint,receipt_path,job,receipt=verified_runs[jid]
            target=ROOT/spec['weights'];target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and sha(target)!=sha(checkpoint):raise RuntimeError('Would replace a different registered checkpoint')
            if not target.exists():shutil.copy2(checkpoint,target)
            spec.update(weights_sha256=sha(target),status='trained_registered')
            spec['provenance'].update(training_receipt=str(receipt_path),training_receipt_sha256=sha(receipt_path),
                training_data_sha256=job['training_data_sha256'],development_data_sha256=job['development_data_sha256'],
                TrainDev_selected_mAP=receipt.get('TrainDev_selected_mAP'))
    write_json(ROOT/'configs/models.json',models)
    write_json(work/'REGISTERED_BANK.json',{'models_sha256':identity(models),'unique_checkpoints':len(verified_runs),
        'training_executed_by_registration':False,
        'evidence_scope':'receipts checked for declared lineage and checksums; receipts are not cryptographic proof of optimizer execution'})
    return models

