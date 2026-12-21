"""Dual-backend (Torchvision-GN + Ultralytics) ignore-aware training & TrainDev COCO mAP evaluation."""
from pathlib import Path
import contextlib
import gc
import json
import math
import os
import random
import shutil
import sqlite3
import time
import traceback
import numpy as np
from .io import ROOT,read,write_json,sha,versions
from .bank_rebuild import construct_untrained_model,ULTRALYTICS_ARCH_YAML,TORCHVISION_ARCHS
from .training_data import build_index,export_ultralytics_dataset,select_group_subset,DetectionDataset,EpochSampler,collate,initialize_worker
from .inference import _ensure_ultralytics_safe_nms
from .evaluation import match
from .metrics import weighted_ap
from .training_safety import job_runtime,quality_check,configure_detection,development_health
from .contracts import assert_new_execution,assert_local_output


def learning_rate(step,total,recipe,base_lr=None):
    base=float(base_lr if base_lr is not None else recipe.get('torchvision_learning_rate',recipe.get('learning_rate',0.0002)))
    warm=int(recipe.get('warmup_updates',max(1,int(0.05*total))))
    start=float(recipe.get('warmup_start_factor',0.05))
    if step<warm:return base*(start+(1-start)*step/max(warm,1))
    progress=(step-warm)/max(total-warm,1)
    return base*.5*(1+math.cos(math.pi*min(1.,progress)))


def implementation():
    return {path.name:sha(path) for path in sorted(Path(__file__).parent.glob('*.py'))}


def verify_execution(run):
    run=assert_new_execution(run,ROOT);execution=read(run/'EXECUTION.json')
    if execution.get('runtime',{}).get('version')!='bank_training_execution_v141':raise RuntimeError('Historical execution is not accepted in V14.1')
    if execution['implementation']!=implementation():
        raise RuntimeError('Training implementation changed; frozen execution cannot continue')
    if execution.get('dependencies')!=versions():
        raise RuntimeError('Training dependency versions changed; use a new frozen execution')
    for jid,h in execution['job_sha256'].items():
        if sha(run/'jobs'/(jid+'.json'))!=h:
            raise RuntimeError('Training job changed: '+jid)
    return execution


def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def atomic_torch_save(path,payload):
    import torch
    path=assert_local_output(path,ROOT);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.writing')
    torch.save(payload,tmp);os.replace(tmp,path)


def cuda_context(runtime):
    import torch
    if runtime['precision']=='bfloat16':return torch.autocast('cuda',dtype=torch.bfloat16)
    if runtime['precision']!='float32':raise ValueError('Unsupported declared precision')
    return contextlib.nullcontext()


def transfer(batch,device):
    images,targets=batch
    return [im.to(device,non_blocking=True) for im in images],[{k:v.to(device,non_blocking=True) for k,v in t.items()} for t in targets]


def make_loader(dataset,batch,workers,runtime,sampler=None):
    import torch
    kw={'batch_size':batch,'num_workers':workers,'collate_fn':collate,'pin_memory':runtime['pin_memory'],
        'worker_init_fn':initialize_worker,'persistent_workers':workers>0}
    if workers:kw.update(prefetch_factor=runtime['prefetch_factor'],multiprocessing_context='spawn')
    if sampler is not None:kw['sampler']=sampler
    return torch.utils.data.DataLoader(dataset,**kw)


def select_resources(job,train_ds,runtime,batch_limit=None):
    """Discarded TrainCore probes size activations and optimizer state memory."""
    import torch
    device=runtime['device'];measurements=[]
    with sqlite3.connect(train_ds.index) as c:
        dense=[r[0] for r in c.execute('SELECT idx FROM images ORDER BY gt_count DESC LIMIT 2')]
        extremes=[c.execute('SELECT idx FROM images ORDER BY 1.0*width/height '+order+' LIMIT 1').fetchone()[0] for order in ['ASC','DESC']]
    chosen=None
    for batch in runtime['physical_batch_candidates']:
        if batch_limit and batch>batch_limit:continue
        if job['recipe']['effective_batch_images']%batch!=0:continue
        model=None;optimizer=None;losses=None;images=None;targets=None
        try:
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            free_bytes,total_bytes=torch.cuda.mem_get_info(device)
            frac=float(runtime.get('gpu_memory_fraction',0.85))
            vram_cap_bytes=min(free_bytes,total_bytes*frac)*0.92
            model=construct_untrained_model(job,for_training=True).to(device)
            if str(device).startswith('cuda'):model=model.to(memory_format=torch.channels_last)
            model=model.train()
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
            indices=(dense+extremes)*math.ceil(batch/len(extremes+dense))
            data=collate([train_ds[(0,i)] for i in indices[:batch]])
            images,targets=transfer(data,device);torch.cuda.synchronize();start=time.monotonic()
            with cuda_context(runtime):losses=model(images,targets);loss=sum(losses.values())
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite resource-probe loss')
            loss.backward();optimizer.step();torch.cuda.synchronize()
            seconds=time.monotonic()-start
            peak_bytes=torch.cuda.max_memory_reserved()
            if peak_bytes>vram_cap_bytes and batch>1:
                measurements.append({'batch':batch,'status':'exceeds_free_vram_margin','seconds':seconds,
                    'peak_reserved_GB':peak_bytes/2**30,'free_GB_before_probe':free_bytes/2**30,
                    'vram_cap_GB':vram_cap_bytes/2**30})
                print(f'RESOURCE PROBE batch={batch}: peak {peak_bytes/2**30:.2f}GB > safe cap {vram_cap_bytes/2**30:.2f}GB, trying smaller batch',flush=True)
                continue
            measurements.append({'batch':batch,'status':'fit','seconds':seconds,'images_per_second':batch/max(seconds,1e-9),
                'peak_reserved_GB':peak_bytes/2**30,'free_GB_before_probe':free_bytes/2**30,
                'vram_cap_GB':vram_cap_bytes/2**30,'loss':float(loss.detach())})
            chosen=batch
            print('RESOURCE PROBE '+json.dumps(measurements[-1]),flush=True)
            break
        except torch.cuda.OutOfMemoryError:
            measurements.append({'batch':batch,'status':'CUDA_OOM'})
            print(f'RESOURCE PROBE batch={batch}: OOM, trying smaller batch',flush=True)
        finally:
            model=None;optimizer=None;losses=None;images=None;targets=None
            if 'loss' in locals():del loss
            gc.collect();torch.cuda.empty_cache()
    if chosen is None:raise torch.cuda.OutOfMemoryError('Even batch=1 does not fit the declared GPU budget')
    return {'physical_batch':chosen,'data_workers':runtime['max_data_workers'],'probe_measurements':measurements,
            'probes_discarded_before_seeded_training':True,'precision':runtime['precision']}


def development_loss(model,loader,runtime,seed,progress=None):
    """Torchvision loss mode with frozen BN/GN stats and deterministic proposal sampling."""
    import torch
    bn=[m for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
    prior=[m.training for m in bn];model.train()
    for m in bn:m.eval()
    totals={};n=0;last=time.monotonic()
    try:
        dev_obj=torch.device(runtime['device'])
        fork_devs=[dev_obj.index or 0] if dev_obj.type=='cuda' else []
        with torch.inference_mode(),torch.random.fork_rng(devices=fork_devs):
            for batch_idx,batch in enumerate(loader):
                torch.manual_seed(seed+7919+batch_idx)
                if dev_obj.type=='cuda':torch.cuda.manual_seed_all(seed+7919+batch_idx)
                images,targets=transfer(batch,runtime['device'])
                with cuda_context(runtime) if dev_obj.type=='cuda' else contextlib.nullcontext():
                    losses=model(images,targets)
                if not all(torch.isfinite(v) for v in losses.values()):raise RuntimeError('Nonfinite TrainDev loss')
                size=len(images);n+=size
                for k,v in losses.items():totals[k]=totals.get(k,0.)+float(v)*size
                if progress and time.monotonic()-last>=runtime['progress_seconds']:
                    progress(n);last=time.monotonic()
    finally:
        for m,old in zip(bn,prior):m.train(old)
    return sum(totals.values())/max(n,1),{k:v/max(n,1) for k,v in totals.items()}


def _subset_traindev(ds,max_dev_images=None):
    if max_dev_images is None or int(max_dev_images)<=0 or len(ds['images'])<=int(max_dev_images):
        return ds
    selected=select_group_subset(ds['images'],max_images=max_dev_images)
    keep_ids={im['id'] for im in selected}
    return {**ds,'images':selected,'annotations':[a for a in ds['annotations'] if a['image_id'] in keep_ids]}


def evaluate_torchvision_traindev_map(model,dev_json,category_ids,runtime,*,input_size=640,architecture='FasterRCNN',batch=8,max_dev_images=None):
    """Official DeclaredCOCOeval mAP on raw TrainDev (never Source/Cal/Eval)."""
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    ds=_subset_traindev(read(dev_json),max_dev_images=max_dev_images)
    if ds.get('raw_rebuild_role')!='TrainDev':
        raise ValueError('TrainDev mAP evaluator only accepts TrainDev metadata')
    panel=list(map(int,category_ids));panel_set=set(panel)
    old_min=model.transform.min_size;old_max=model.transform.max_size
    model.transform.min_size=(int(input_size),);model.transform.max_size=round(int(input_size)*1.666666667)
    settings=runtime.get('evaluation',{'score_floor':.001,'nms_iou':.5,'max_det':100})
    configure_detection(model,architecture,settings)
    was_training=model.training;model.eval();preds=[]
    images=sorted(ds['images'],key=lambda x:int(x['id']))
    def _load_tensor(path):
        with Image.open(path) as pil:
            return to_tensor(pil.convert('RGB'))
    try:
        with ThreadPoolExecutor(max_workers=min(8,max(1,batch))) as io_pool:
            for start in range(0,len(images),batch):
                chunk=images[start:start+batch]
                cpu_tensors=list(io_pool.map(_load_tensor,[im['file_name'] for im in chunk]))
                tensors=[t.to(runtime['device'],non_blocking=True) for t in cpu_tensors]
                with torch.inference_mode(),torch.autocast(device_type=tensors[0].device.type,enabled=False):
                    outputs=model(tensors)
                for im,res in zip(chunk,outputs):
                    xyxy=res['boxes'].detach().float().cpu().numpy()
                    scores=res['scores'].detach().float().cpu().numpy()
                    labels=res['labels'].detach().cpu().numpy()
                    keep=scores>=0.001
                    for box,sc,lb in zip(xyxy[keep],scores[keep],labels[keep]):
                        if int(lb) in panel_set and box[2]>box[0] and box[3]>box[1]:
                            preds.append({'image_id':int(im['id']),'category_id':int(lb),
                                          'bbox':[float(box[0]),float(box[1]),float(box[2]-box[0]),float(box[3]-box[1])],
                                          'score':float(sc)})
    finally:
        model.transform.min_size=old_min;model.transform.max_size=old_max
        model.train(was_training)
    return _score_traindev_predictions(ds,preds,panel,input_size,architecture)


def evaluate_ultralytics_traindev_map(weight_path,dev_json,category_ids,runtime,*,input_size=640,architecture='YOLO11s',batch=16,max_dev_images=None):
    """Official DeclaredCOCOeval mAP on raw TrainDev for Ultralytics checkpoints."""
    import torch
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_OFFLINE']='true'
    from ultralytics import YOLO,RTDETR
    import ultralytics.utils.checks as _uchecks
    import ultralytics.engine.trainer as _utrainer
    # Prevent Ultralytics AMP check from attempting any offline download of yolo11n.pt
    _uchecks.check_amp=lambda m:True
    _utrainer.check_amp=lambda m:True
    _ensure_ultralytics_safe_nms()
    ds=_subset_traindev(read(dev_json),max_dev_images=max_dev_images)
    if ds.get('raw_rebuild_role')!='TrainDev':
        raise ValueError('TrainDev mAP evaluator only accepts TrainDev metadata')
    panel=list(map(int,category_ids))
    model=(RTDETR if architecture=='RTDETR_L' else YOLO)(str(weight_path))
    images=sorted(ds['images'],key=lambda x:int(x['id']));preds=[]
    nms_free=architecture in {'RTDETR_L','YOLOv10s','YOLOv10m'}
    try:
        for start in range(0,len(images),batch):
            chunk=images[start:start+batch]
            kw={'source':[str(im['file_name']) for im in chunk],'imgsz':int(input_size),'conf':0.001,
                'max_det':100,'device':runtime['device'],'half':False,'verbose':False,'stream':True,'save':False,'rect':False}
            if not nms_free:kw.update(iou=0.5,agnostic_nms=False)
            for im,res in zip(chunk,model.predict(**kw)):
                xyxy=res.boxes.xyxy.detach().cpu().numpy()
                scores=res.boxes.conf.detach().cpu().numpy()
                cats=res.boxes.cls.detach().cpu().numpy().astype(int)
                for box,sc,c in zip(xyxy,scores,cats):
                    if 0<=int(c)<len(panel) and box[2]>box[0] and box[3]>box[1]:
                        preds.append({'image_id':int(im['id']),'category_id':int(panel[int(c)]),
                                      'bbox':[float(box[0]),float(box[1]),float(box[2]-box[0]),float(box[3]-box[1])],
                                      'score':float(sc)})
    finally:
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    return _score_traindev_predictions(ds,preds,panel,input_size,architecture)


def _score_traindev_predictions(ds,preds,panel,input_size,architecture):
    pack=match(ds,preds,max_det=100,score_floor=0.001,ignore_mode='dataset_regions',input_size=int(input_size),architecture=architecture)
    w=np.ones(len(ds['images']),float)
    eligible=list(panel)  # Never silently remove unsupported fixed-panel classes
    m_all=weighted_ap(pack,w,'all',eligible) if eligible else {'ap':np.nan,'per_class':{}}
    # Extract AP50 directly from IoU=0.50 slice (index 0)
    ap50_vals=[]
    for cid in eligible:
        base=f'all__c{int(cid)}_';tot=float(pack[base+'gt']@w)
        if tot<=0:continue
        tp=pack[base+'tp'][0].astype(float);fp=pack[base+'fp'][0].astype(float)
        if not len(tp):ap50_vals.append(0.0);continue
        tp=np.cumsum(tp);fp=np.cumsum(fp);rec=tp/tot;prec=tp/np.maximum(tp+fp,np.finfo(float).eps)
        prec=np.maximum.accumulate(prec[::-1])[::-1]
        ix=np.searchsorted(rec,np.linspace(0,1,101),side='left');good=ix<len(prec)
        s=np.zeros(101);s[good]=prec[ix[good]];ap50_vals.append(float(s.mean()*100))
    scales={}
    for area in ['native_small','native_medium','native_large']:
        elig_a=[c for c in panel if pack[f'{area}__c{c}_gt'].sum()>0]
        scales[area]=weighted_ap(pack,w,area,elig_a)['ap'] if elig_a else np.nan
    per_class_gt={str(int(cid)):int(pack[f'all__c{int(cid)}_gt'].sum()) for cid in eligible}
    return {'mAP50_95':float(m_all['ap']),'mAP50':float(np.mean(ap50_vals)) if len(ap50_vals)==len(panel) and ap50_vals else np.nan,
            'AP_small':float(scales['native_small']),'AP_medium':float(scales['native_medium']),
            'AP_large':float(scales['native_large']),'per_class_AP':m_all.get('per_class',{}),
            'per_class_gt':per_class_gt,'predictions':len(preds),'eligible_classes':len(eligible)}


def _run_ultralytics_job(run,execution,job,*,epochs_override=None,report=None,batch_limit=None):
    """Preserve every attempt; resume failures never erase or silently reset training.

    Official TrainDev AP selects among interval snapshots after training. Native
    fitness remains auxiliary. Stop requests finish the current epoch so native
    optimizer checkpoints are valid; no partial-epoch completion is fabricated.
    """
    import torch
    import csv
    from ultralytics import YOLO,RTDETR
    runtime=job_runtime(execution['runtime'],job);jid=job['id'];arch=job['architecture']
    folder=run/'models'/jid;folder.mkdir(parents=True,exist_ok=True)
    epochs=int(epochs_override or job['recipe']['epochs']);interval=int(job['recipe'].get('val_interval_epochs',5))
    max_train=job['recipe'].get('train_core_max_images');max_dev=job['recipe'].get('train_dev_max_images')
    yaml_path=export_ultralytics_dataset(job['training_data'],job['development_data'],run/'ultralytics_data'/job['corpus'],
        job['category_ids'],max_train_images=max_train,max_dev_images=max_dev)
    rtdetr=arch=='RTDETR_L';batch=int(runtime.get('ultralytics_batch_rtdetr',2) if rtdetr else runtime.get('ultralytics_batch_yolo',16))
    if batch_limit:batch=min(batch,int(batch_limit))
    workers=int(runtime.get('ultralytics_workers',2));use_amp=bool(runtime.get('ultralytics_amp',False)) and not rtdetr
    lr=float(job['recipe'].get('rtdetr_learning_rate',.00015) if rtdetr else job['recipe'].get('ultralytics_learning_rate',.001))
    active=folder/'ULTRALYTICS_ACTIVE.json';project_dir=None;resume_pt=None
    if active.exists():
        project_dir=assert_local_output(read(active)['project'],ROOT)
        candidate=folder/'resume.pt' if (folder/'resume.pt').exists() else project_dir/'train/weights/last.pt'
        identity_path=folder/'RESUME.identity.json'
        if candidate==folder/'resume.pt' and (not identity_path.exists() or sha(candidate)!=read(identity_path)['sha256']):raise RuntimeError('Ultralytics resume checkpoint identity changed')
        if candidate.exists():resume_pt=candidate
    if resume_pt is None:
        attempt=0
        while (folder/f'ultralytics_attempt_{attempt:03d}').exists():attempt+=1
        project_dir=folder/f'ultralytics_attempt_{attempt:03d}'
        write_json(active,{'project':str(project_dir.resolve()),'attempt':attempt,'previous_attempts_preserved':True})
    cls=RTDETR if rtdetr else YOLO
    snapshots=folder/'selection_snapshots';snapshots.mkdir(exist_ok=True)
    native_history=project_dir/'train/results.csv'
    native_complete=False
    if native_history.exists() and (snapshots/f'epoch_{epochs:04d}.pt').exists():
        with native_history.open(encoding='utf-8-sig') as stream:
            native_rows=list(csv.DictReader(stream));native_complete=bool(native_rows) and max(int(float(row.get('epoch',row.get(' epoch',0)))) for row in native_rows)>=epochs
    model=None if native_complete else cls(str(resume_pt) if resume_pt else ULTRALYTICS_ARCH_YAML[arch])
    stopped=False;last_update=0.
    def heartbeat(trainer):
        nonlocal stopped,last_update
        control=read(run/'CONTROL.json').get('action','run')
        if control in {'stop','pause'}:
            trainer.stop=True;stopped=True
        now=time.monotonic()
        if report and now-last_update>=runtime.get('progress_seconds',10):
            report(status='stop_requested_finishing_epoch' if stopped else 'training',phase='TrainCore',backend='ultralytics',
                epoch=int(trainer.epoch)+1,epochs=epochs,physical_batch=batch,data_workers=workers,
                effective_batch_target=int(job['recipe']['effective_batch_images']),
                actual_accumulation=int(getattr(trainer,'accumulate',1)),precision='native_fp16_amp' if use_amp else 'float32',
                batch_semantics='native_Ultralytics_warmup_accumulation_not_exact_Torchvision_update_equivalence')
            last_update=now
    def snapshot(trainer):
        ep=int(trainer.epoch)+1
        last=Path(trainer.last)
        if last.exists():
            shutil.copy2(last,folder/'resume.pt')
            write_json(folder/'RESUME.identity.json',{'sha256':sha(folder/'resume.pt'),'epoch':ep,'execution_sha256':execution['execution_sha256']})
        if ep==1 or ep%interval==0 or ep==epochs:
            last=Path(trainer.last)
            if last.exists():shutil.copy2(last,snapshots/f'epoch_{ep:04d}.pt')
    if model is not None:
        model.add_callback('on_train_batch_end',heartbeat)
        model.add_callback('on_model_save',snapshot)
    actual_ultralytics_batch=batch
    try:
        args=dict(device=0 if 'cuda' in str(runtime['device']) else 'cpu',workers=workers,batch=batch)
        if report:report(status='training',backend='ultralytics',physical_batch=batch,resumed=resume_pt is not None)
        if native_complete:
            pass  # Retry evaluation without retraining a completed native run.
        elif resume_pt:
            # Resume errors propagate; a failed resume is never a fresh start.
            model.train(resume=True,**args)
            trainer=getattr(model,'trainer',None)
            t_args=getattr(trainer,'args',None)
            if t_args is not None and getattr(t_args,'batch',None) is not None:
                actual_ultralytics_batch=int(t_args.batch)
        else:
            model.train(data=str(yaml_path),epochs=epochs,imgsz=640,pretrained=False,optimizer='AdamW',lr0=lr,
                warmup_epochs=float(job['recipe'].get('warmup_epochs',5)),warmup_bias_lr=lr if rtdetr else .1,
                nbs=int(job['recipe']['effective_batch_images']),close_mosaic=15 if epochs>=50 else 5,
                cos_lr=True,seed=int(job['seed']),deterministic=True,patience=0,amp=use_amp,val=True,plots=False,save=True,
                project=str(project_dir),name='train',exist_ok=False,verbose=True,**args)
    except torch.cuda.OutOfMemoryError:
        if report:report(status='CUDA_OOM',physical_batch=batch,error='Ultralytics CUDA OOM; attempt and checkpoints preserved')
        raise
    finally:
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    if stopped or read(run/'CONTROL.json').get('action') in {'pause','stop'}:
        if report:report(status='paused',checkpoint_preserved=True)
        return 0
    history=project_dir/'train/results.csv'
    if not history.is_file():raise RuntimeError('Missing native epoch history')
    with history.open(encoding='utf-8-sig') as stream:
        records=[{k.strip():v for k,v in row.items()} for row in csv.DictReader(stream)]
    actual_epochs=max(int(float(row['epoch'])) for row in records)
    if actual_epochs!=epochs:raise RuntimeError('Actual training epochs differ from declared budget')
    candidate_rows=[];selected=None
    for candidate in sorted(snapshots.glob('epoch_*.pt')):
        ep=int(candidate.stem.split('_')[-1])
        if ep>epochs:continue
        if report:report(status='evaluating_TrainDev_COCO_mAP',phase='TrainDev',candidate_epoch=ep)
        ev=evaluate_ultralytics_traindev_map(candidate,job['development_data'],job['category_ids'],runtime,
            architecture=arch,batch=min(batch,2),max_dev_images=max_dev)
        candidate_rows.append({'epoch':ep,**ev})
        if np.isfinite(ev['mAP50_95']) and (selected is None or ev['mAP50_95']>selected[2]['mAP50_95']+1e-9):selected=(ep,candidate,ev)
    write_json(folder/'CHECKPOINT_SELECTION.json',{'metric':'declared_TrainDev_COCO_AP50_95','candidates':candidate_rows,'Eval_accessed':False})
    if selected is None:raise RuntimeError('No fixed-panel-evaluable development checkpoint')
    ep,checkpoint,ev=selected;gate=quality_check(ev,runtime.get('quality_gate',job['recipe'].get('quality_gate')))
    write_json(folder/'QUALITY.json',gate)
    if not gate['passed']:
        if report:report(status='quality_failed',quality_gate=gate)
        return 43
    final_best=folder/'best.pt';shutil.copy2(checkpoint,final_best)
    receipt={'job':jid,'backend':'ultralytics','architecture':arch,'recipe_sha256':job['recipe_sha256'],
        'training_data_sha256':job['training_data_sha256'],'development_data_sha256':job['development_data_sha256'],
        'initialization':'random_from_scratch','pretrained':False,'historical_resume':False,'forbidden_role_access':[],
        'training_completed':True,'completed_epochs':actual_epochs,'selected_epoch':ep,
        'TrainDev_selected_mAP':ev['mAP50_95'],'TrainDev_selected_mAP50':ev['mAP50'],'TrainDev_eval_640':ev,
        'checkpoint':str(final_best.resolve()),'checkpoint_sha256':sha(final_best),'quality_gate':gate,
        'checkpoint_selection_metric':'declared_TrainDev_COCO_AP50_95','evaluation_contract':runtime.get('evaluation'),
        'physical_batch':actual_ultralytics_batch,'requested_physical_batch':batch,
        'effective_batch_target':int(job['recipe']['effective_batch_images']),
        'batch_semantics':'native_warmup_accumulation','precision':'native_fp16_amp' if use_amp else 'float32',
        'execution_sha256':execution['execution_sha256']}
    write_json(run/'receipts'/(jid+'.json'),receipt)
    if report:report(status='completed',completed_epochs=actual_epochs,TrainDev_selected_mAP=ev['mAP50_95'])
    return 0


def run_job(run,job_id,*,stop_after_updates=None,batch_limit=None,epochs_override=None,val_interval_override=None):
    import torch
    run=assert_new_execution(run,ROOT);execution=verify_execution(run);job=read(run/'jobs'/(job_id+'.json'));runtime=job_runtime(execution['runtime'],job)
    folder=run/'models'/job_id;folder.mkdir(parents=True,exist_ok=True)
    progress_path=folder/'progress.json';start=time.monotonic();profile=None
    def report(**extra):
        old=read(progress_path) if progress_path.exists() else {}
        if extra.get('status') in {'training','validating','completed','epoch_completed','probing_GPU_batch'}:old.pop('error',None)
        payload={**old,'job':job_id,'worker_pid':os.getpid(),'updated_unix':time.time(),**extra}
        write_json(progress_path,payload)
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA is required; CPU fallback is not authorized for this queue')
        if runtime['precision']=='bfloat16' and not torch.cuda.is_bf16_supported():raise RuntimeError('Declared BF16 is unsupported')
        torch.set_num_threads(runtime['cpu_threads']);torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=runtime['allow_tf32'];torch.backends.cudnn.allow_tf32=runtime['allow_tf32']
        torch.backends.cudnn.benchmark=runtime['cudnn_benchmark']
        torch.cuda.set_per_process_memory_fraction(runtime['gpu_memory_fraction'],runtime['device'])
        for role,key in [('TrainCore','training'),('TrainDev','development')]:
            source=Path(job[key+'_data'])
            if sha(source)!=job[key+'_data_sha256']:raise RuntimeError('Training data identity changed: '+role)
            if source.name!=role+'.json.gz':raise RuntimeError('Forbidden data role in training job')
        if job['architecture'] in ULTRALYTICS_ARCH_YAML:
            return _run_ultralytics_job(run,execution,job,epochs_override=epochs_override,report=report,batch_limit=batch_limit)
        max_train_images=job['recipe'].get('train_core_max_images')
        max_dev_images=job['recipe'].get('train_dev_max_images')
        report(status='building_data_index',phase='TrainCore_TrainDev_only')
        indexes={}
        for role,key,cap in [('TrainCore','training',max_train_images),('TrainDev','development',max_dev_images)]:
            path=run/'indexes'/job['corpus']/(role+'.sqlite')
            build_index(job[key+'_data'],path,role,job['num_classes'],max_images=cap);indexes[role]=path
        train_ds=DetectionDataset(indexes['TrainCore'],seed=job['seed'],training=True)
        dev_ds=DetectionDataset(indexes['TrainDev'],seed=job['seed'],training=False)
        resource_file=folder/'resource_profile.json'
        if resource_file.exists():profile=read(resource_file)
        if profile is None or (batch_limit and profile['physical_batch']>batch_limit):
            report(status='probing_GPU_batch')
            profile=select_resources(job,train_ds,runtime,batch_limit)
            write_json(resource_file,profile)
        physical=profile['physical_batch'];workers=profile['data_workers'];effective=job['recipe']['effective_batch_images']
        if effective%physical:raise ValueError('Physical batch must divide the effective batch')
        seed_all(job['seed']);model=construct_untrained_model(job,for_training=True).to(runtime['device'])
        if str(runtime['device']).startswith('cuda'):model=model.to(memory_format=torch.channels_last)
        model=model.train()
        base_lr=float(job['recipe'].get('torchvision_learning_rate',0.0002))
        wd=float(job['recipe'].get('torchvision_weight_decay',0.0001))
        grad_clip=float(job['recipe'].get('torchvision_grad_clip_norm',10.0))
        optimizer=torch.optim.AdamW(model.parameters(),lr=base_lr,weight_decay=wd)
        ntrain=len(train_ds);epochs=int(epochs_override or job['recipe']['epochs'])
        val_interval=int(val_interval_override or job['recipe'].get('val_interval_epochs',5))
        steps_per_epoch=math.ceil(ntrain/effective);total_updates=steps_per_epoch*epochs
        warm_updates=int(job['recipe'].get('warmup_epochs',3))*steps_per_epoch
        lr_recipe={**job['recipe'],'warmup_updates':warm_updates,'torchvision_learning_rate':base_lr}
        epoch=0;cursor=0;updates=0;best_map=-1.0;best_loss=float('inf');best_epoch=1;samples=0;epoch_loss=0.;epoch_images=0
        last=folder/'last.pth';best_path=folder/'best.pth'
        if last.exists():
            header=read(folder/'last.identity.json')
            if sha(last)!=header['sha256']:raise RuntimeError('Resume checkpoint checksum mismatch')
            state=torch.load(last,map_location='cpu',weights_only=False)
            if state['execution_sha256']!=execution['execution_sha256'] or state['recipe_sha256']!=job['recipe_sha256']:
                raise RuntimeError('Resume checkpoint belongs to another execution')
            model.load_state_dict(state['model_state_dict']);optimizer.load_state_dict(state['optimizer'])
            epoch=state['epoch'];cursor=state['cursor'];updates=state['updates']
            epoch_loss=float(state.get('epoch_loss_sum',0.));epoch_images=int(state.get('epoch_images',0))
            best_map=state.get('best_map',-1.0);best_loss=state.get('best_loss',float('inf'))
            best_epoch=state.get('best_epoch',1);samples=state['samples']
            random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
            del state
            print(f'RESUMED {job_id}: epoch={epoch+1} cursor={cursor} updates={updates}',flush=True)
        sampler=EpochSampler(ntrain,job['seed']);loader=make_loader(train_ds,physical,workers,runtime,sampler)
        # Keep dev_loader in-process (workers=0) so idle validation workers never consume Windows RAM
        dev_loader=make_loader(dev_ds,physical,0,runtime)
        last_save=time.monotonic();last_report=0.;throughput_start=time.monotonic();throughput_samples=samples
        def save_checkpoint():
            nonlocal last_save
            atomic_torch_save(last,{'model_state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),
                'epoch':epoch,'cursor':cursor,'updates':updates,'epoch_loss_sum':epoch_loss,'epoch_images':epoch_images,'best_map':best_map,'best_loss':best_loss,
                'best_epoch':best_epoch,'samples':samples,'execution_sha256':execution['execution_sha256'],
                'recipe_sha256':job['recipe_sha256'],'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()})
            write_json(folder/'last.identity.json',{'sha256':sha(last),'epoch':epoch,'cursor':cursor,'updates':updates})
            last_save=time.monotonic()
        while epoch<epochs:
            if stop_after_updates is not None and updates>=stop_after_updates:
                save_checkpoint();report(status='pilot_checkpoint_saved',epoch=epoch+1,updates=updates,samples_optimized=samples);return 0
            sampler.epoch=epoch;sampler.cursor=cursor;model.train();optimizer.zero_grad(set_to_none=True)
            group_seen=0
            if cursor==0:epoch_loss=0.;epoch_images=0
            group_total=min(effective,ntrain-cursor)
            for batch in loader:
                if group_seen==0:
                    lr=learning_rate(updates,total_updates,lr_recipe,base_lr=base_lr)
                    for group in optimizer.param_groups:group['lr']=lr
                images,targets=transfer(batch,runtime['device']);size=len(images)
                with cuda_context(runtime):losses=model(images,targets);loss=sum(losses.values())
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite TrainCore loss; stopping without fabricated completion')
                (loss*(size/group_total)).backward();group_seen+=size;cursor+=size
                loss_value=float(loss.detach());epoch_loss+=loss_value*size;epoch_images+=size
                if group_seen==group_total:
                    if grad_clip>0:
                        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),grad_clip)
                        if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient norm; optimizer update was not committed')
                    optimizer.step();optimizer.zero_grad(set_to_none=True);updates+=1;samples+=group_seen;group_seen=0
                    group_total=min(effective,ntrain-cursor)
                    now=time.monotonic()
                    if updates<=2 or now-last_report>=runtime['progress_seconds']:
                        ips=(samples-throughput_samples)/max(now-throughput_start,1e-6)
                        report(status='training',phase='TrainCore',backend='torchvision_GN',epoch=epoch+1,epochs=epochs,cursor=cursor,training_images=ntrain,
                            updates=updates,total_updates=total_updates,samples_optimized=samples,loss=loss_value,learning_rate=lr,
                            physical_batch=physical,effective_batch=effective,data_workers=workers,precision=runtime['precision'],
                            images_per_second=ips,GPU_peak_reserved_GB=torch.cuda.max_memory_reserved()/2**30)
                        print(f'TRAIN {job_id} epoch={epoch+1}/{epochs} {cursor}/{ntrain} update={updates} loss={loss_value:.5f} lr={lr:.6g} images/s={ips:.2f}',flush=True);last_report=now
                    if now-last_save>=runtime['checkpoint_minutes']*60:save_checkpoint()
                    control=read(run/'CONTROL.json') if (run/'CONTROL.json').exists() else {'action':'run'}
                    if control['action'] in {'pause','stop'} or (stop_after_updates is not None and updates>=stop_after_updates):
                        save_checkpoint();report(status='paused' if control['action']!='run' else 'pilot_checkpoint_saved',epoch=epoch+1,cursor=cursor,updates=updates,samples_optimized=samples);return 0
            if group_seen:raise RuntimeError('Uncommitted gradient group at epoch boundary')
            cur_ep=epoch+1
            report(status='validating',phase='TrainDev',epoch=cur_ep,updates=updates)
            dev_loss,parts=development_loss(model,dev_loader,runtime,job['seed'])
            do_map=(cur_ep%val_interval==0) or (cur_ep==epochs) or (cur_ep==1)
            map_stats=evaluate_torchvision_traindev_map(model,job['development_data'],job['category_ids'],runtime,input_size=640,architecture=job['architecture'],batch=min(physical,2),max_dev_images=max_dev_images) if do_map else None
            row={'epoch':cur_ep,'updates':updates,'TrainCore_loss':epoch_loss/max(epoch_images,1),'TrainDev_loss':dev_loss,
                 'predictions':map_stats['predictions'] if map_stats else None,
                 'TrainDev_mAP50_95':map_stats['mAP50_95'] if map_stats else None,
                 'TrainDev_mAP50':map_stats['mAP50'] if map_stats else None,'components':parts,'samples_optimized':samples}
            with (folder/'epochs.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
            if map_stats is not None:
                history=[json.loads(line) for line in (folder/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
                health=development_health(history,**runtime.get('development_health',{}))
                if not health['passed']:
                    epoch=cur_ep;cursor=0;save_checkpoint();write_json(folder/'QUALITY.json',health)
                    report(status='quality_failed',quality_gate=health,epoch=epoch,cursor=cursor,updates=updates);return 43
            improved=False
            if map_stats is not None and np.isfinite(map_stats['mAP50_95']):
                if map_stats['mAP50_95']>best_map+1e-9:
                    best_map=map_stats['mAP50_95'];best_loss=dev_loss;best_epoch=cur_ep;improved=True
            elif best_map<0 and dev_loss<best_loss:
                best_loss=dev_loss;best_epoch=cur_ep;improved=True
            if improved or not best_path.exists():
                atomic_torch_save(best_path,{'model_state_dict':model.state_dict(),'job':job_id,'recipe_sha256':job['recipe_sha256'],
                    'selected_epoch':best_epoch,'TrainDev_selected_mAP':best_map,'TrainDev_selected_loss':best_loss,
                    'execution_sha256':execution['execution_sha256']})
            epoch+=1;cursor=0;save_checkpoint()
            report(status='epoch_completed',epoch=epoch,epochs=epochs,updates=updates,TrainDev_loss=dev_loss,
                   TrainDev_mAP50_95=map_stats['mAP50_95'] if map_stats else None,best_TrainDev_mAP=best_map,best_epoch=best_epoch)
        # Final check of the official-AP-selected checkpoint on TrainDev @640
        best_state=torch.load(best_path,map_location='cpu',weights_only=False)
        model.load_state_dict(best_state['model_state_dict'])
        eval640=evaluate_torchvision_traindev_map(model,job['development_data'],job['category_ids'],runtime,input_size=640,architecture=job['architecture'],batch=min(physical,2),max_dev_images=max_dev_images)
        receipt={'job':job_id,'backend':'torchvision_GN','architecture':job['architecture'],'recipe_sha256':job['recipe_sha256'],
            'training_data_sha256':job['training_data_sha256'],'development_data_sha256':job['development_data_sha256'],
            'initialization':'random_from_scratch','pretrained':False,'historical_resume':False,'same_execution_resume_allowed':True,
            'forbidden_role_access':[],'training_completed':True,'completed_epochs':epochs,'selected_epoch':best_epoch,
            'TrainDev_selected_mAP':eval640['mAP50_95'],'TrainDev_selected_mAP50':eval640['mAP50'],'TrainDev_selected_loss':best_loss,
            'TrainDev_eval_640':eval640,'checkpoint':str(best_path.resolve()),'checkpoint_sha256':sha(best_path),
            'optimizer_updates':updates,'samples_successfully_optimized':samples,'physical_batch':physical,'effective_batch':effective,
            'precision':runtime['precision'],'execution_sha256':execution['execution_sha256'],'worker_elapsed_seconds':time.monotonic()-start}
        if samples!=ntrain*epochs or updates!=total_updates:raise RuntimeError('Training coverage/update accounting mismatch')
        gate=quality_check(eval640,runtime.get('quality_gate',job['recipe'].get('quality_gate')))
        write_json(folder/'QUALITY.json',gate)
        if not gate['passed']:
            report(status='quality_failed',quality_gate=gate);return 43
        receipt['quality_gate']=gate
        receipt['evaluation_contract']=runtime.get('evaluation')
        write_json(run/'receipts'/(job_id+'.json'),receipt)
        report(status='completed',completed_epochs=epochs,updates=updates,TrainDev_selected_mAP=eval640['mAP50_95'],TrainDev_selected_mAP50=eval640['mAP50'])
        return 0
    except BaseException as exc:
        oom=isinstance(exc,torch.cuda.OutOfMemoryError)
        report(status='CUDA_OOM' if oom else 'failed',error=str(exc),physical_batch=profile.get('physical_batch') if profile else (read(progress_path).get('physical_batch') if progress_path.exists() else None))
        traceback.print_exc();return 42 if oom else 1
