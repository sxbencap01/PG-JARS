"""Local-weight inference, raw prediction caches and frozen image features.

GPU dependencies are lazy. CPU tests and protocol preparation do not import
torch or ultralytics. No implicit model downloads are permitted.
"""
from __future__ import annotations
from pathlib import Path
import gc
import os
import numpy as np
from .io import ROOT, identity, sha, checked_cache, cache_write, versions
from .datasets import image_path

ULTRALYTICS_YOLO_ARCHS = {'YOLO11n','YOLO11s','YOLOv9c','YOLOv10s','YOLOv10m','YOLO12s'}
NMS_FREE_ARCHS = {'RTDETR_L','YOLOv10s','YOLOv10m'}
TORCHVISION_ARCHS = {'FasterRCNN','FCOS','RetinaNet','SSD300_VGG16','SSDLite320_MobileNetV3',
                     'FasterRCNN_MobileNetV3_FPN','FasterRCNN_MobileNetV3_320_FPN'}

def raw_to_predictions(raw,mapping,panel):
    mapping={int(k):int(v) for k,v in mapping.items()};panel=set(panel);out=[]
    for i,iid in enumerate(raw['image_ids']):
        for j in range(int(raw['offsets'][i]),int(raw['offsets'][i+1])):
            native=int(raw['category'][j]);target=mapping.get(native)
            if target in panel:out.append({'image_id':int(iid),'category_id':target,'bbox':raw['bbox'][j].astype(float).tolist(),'score':float(raw['score'][j])})
    return out

def load_model(spec,device,inference_config):
    if spec.get('status')=='pending_training' or not spec.get('weights_sha256'):
        raise RuntimeError('Rebuilt detector has not been trained and registered; inherited weights are not a fallback')
    import torch
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    path=ROOT/spec['weights']
    if not path.is_file() or sha(path)!=spec['weights_sha256']:raise RuntimeError(f'Local model asset missing or changed: {spec["id"]}')
    arch=spec['architecture']
    if arch in ULTRALYTICS_YOLO_ARCHS or arch=='RTDETR_L':
        from ultralytics import YOLO,RTDETR
        return (RTDETR if arch=='RTDETR_L' else YOLO)(str(path))
    max_size=round(spec['input_size']*1.666666667)
    nclasses=int(spec.get('num_classes') or 91)
    if arch=='FasterRCNN':
        model=torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=spec['input_size'],
                max_size=max_size,box_score_thresh=inference_config['score_floor'],box_nms_thresh=inference_config['nms_iou'],box_detections_per_img=inference_config['max_det'])
        if nclasses!=91:model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,nclasses)
    elif arch=='FCOS':
        model=torchvision.models.detection.fcos_resnet50_fpn(weights=None,weights_backbone=None,num_classes=nclasses,min_size=spec['input_size'],
                max_size=max_size,score_thresh=inference_config['score_floor'],nms_thresh=inference_config['nms_iou'],detections_per_img=inference_config['max_det'])
    elif arch=='RetinaNet':
        model=torchvision.models.detection.retinanet_resnet50_fpn_v2(weights=None,weights_backbone=None,num_classes=nclasses,min_size=spec['input_size'],
                max_size=max_size,score_thresh=inference_config['score_floor'],nms_thresh=inference_config['nms_iou'],detections_per_img=inference_config['max_det'])
    elif arch=='SSD300_VGG16':
        model=torchvision.models.detection.ssd300_vgg16(weights=None,weights_backbone=None,num_classes=nclasses,
                score_thresh=inference_config['score_floor'],nms_thresh=inference_config['nms_iou'],detections_per_img=inference_config['max_det'])
    elif arch=='SSDLite320_MobileNetV3':
        model=torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=nclasses,
                score_thresh=inference_config['score_floor'],nms_thresh=inference_config['nms_iou'],detections_per_img=inference_config['max_det'])
    elif arch=='FasterRCNN_MobileNetV3_FPN':
        model=torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None,weights_backbone=None,min_size=spec['input_size'],
                max_size=max_size,box_score_thresh=inference_config['score_floor'],box_nms_thresh=inference_config['nms_iou'],box_detections_per_img=inference_config['max_det'])
        if nclasses!=91:model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,nclasses)
    elif arch=='FasterRCNN_MobileNetV3_320_FPN':
        model=torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=None,weights_backbone=None,min_size=spec['input_size'],
                max_size=max_size,box_score_thresh=inference_config['score_floor'],box_nms_thresh=inference_config['nms_iou'],box_detections_per_img=inference_config['max_det'])
        if nclasses!=91:model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,nclasses)
    else:
        raise ValueError(f'Unknown architecture: {arch}')
    use_gn=spec.get('norm_layer',spec.get('provenance',{}).get('norm_layer'))=='GroupNorm'
    if use_gn:
        from .bank_rebuild import replace_batchnorm_with_groupnorm
        replace_batchnorm_with_groupnorm(model)
    state=torch.load(path,map_location='cpu',weights_only=True)
    if 'model_state_dict' in state:state=state['model_state_dict']
    from .training_safety import stabilize_detector
    stabilize_detector(model,arch)
    model.load_state_dict(state,strict=True);return model.to(device).eval()

def _ensure_ultralytics_safe_nms():
    """Prevent Ultralytics NMS time_limit from silently dropping dense high-res images at conf=0.001."""
    import ultralytics.utils.nms as _unms
    if getattr(_unms.non_max_suppression, '_paper1_safe_nms', False):
        return
    _orig = _unms.non_max_suppression
    def _safe_nms(*args, **kwargs):
        kwargs['max_time_img'] = max(float(kwargs.get('max_time_img', 0.05)), 60.0)
        kwargs['max_nms'] = min(int(kwargs.get('max_nms', 30000)), 5000)
        return _orig(*args, **kwargs)
    _safe_nms._paper1_safe_nms = True
    _unms.non_max_suppression = _safe_nms


def infer_raw(run,dataset,spec,paths,conf,content_sha,role_tag):
    if spec.get('status')=='pending_training' or not spec.get('weights_sha256'):
        raise RuntimeError('Rebuilt detector is pending training; no inherited prediction or weight fallback is allowed')
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    os.environ['YOLO_CONFIG_DIR']=str(run/'settings');os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_OFFLINE']='true'
    images=sorted(dataset['images'],key=lambda x:x['id']);device=conf['device'];arch=spec['architecture']
    if sha(ROOT/spec['weights'])!=spec['weights_sha256']:raise RuntimeError('Weights changed since registration; refusing cached predictions')
    if device=='auto':device='cuda:0' if torch.cuda.is_available() else 'cpu'
    settings={k:v for k,v in conf.items() if k not in {'ignore_mode','device'}}
    pre_tag=('short_side_resize_with_1.6667_max_side' if arch in TORCHVISION_ARCHS else
             'square_stretch_scale_fill' if arch=='RTDETR_L' else 'square_letterbox_rectFalse')
    cache_identity={'schema':'raw_prediction_v1','images':identity([im['id'] for im in images]),'image_content_sha':content_sha,
                    'weights_sha':spec['weights_sha256'],'model':{k:v for k,v in spec.items() if k in {'architecture','input_size','weights_sha256','output_category_ids','num_classes'}},'settings':settings,'device_type':str(device).split(':')[0],
                    'effective_nms_iou':None if arch in NMS_FREE_ARCHS else conf['nms_iou'],
                    'preprocessing':pre_tag,'libraries':{k:v for k,v in versions().items() if k in {'numpy','torch','torchvision','ultralytics','pillow'}},'implementation_sha':sha(Path(__file__))}
    cache_root=Path(paths.get('prediction_cache_root',run/'cache/raw'))
    if not cache_root.is_absolute():cache_root=ROOT/cache_root
    path=cache_root/identity(cache_identity)[:20]/'predictions.npz';existing=checked_cache(path,cache_identity)
    if existing is not None:return existing,path
    model=load_model(spec,device,conf);boxes=[];scores=[];classes=[];offsets=[0];batch=int(conf['batch'])
    try:
        start=0;actual_batches=[]
        while start<len(images):
            chunk=images[start:start+batch];paths_batch=[image_path(paths,im) for im in chunk]
            try:
                batch_outputs=_predict_batch(model,paths_batch,spec,conf,device)
                if len(batch_outputs)!=len(chunk):raise RuntimeError('Inference batch/result count mismatch')
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
                if batch<=1:raise
                batch=max(1,batch//2)
                print(f'INFERENCE OOM {role_tag}/{spec["id"]}: retry same images with batch={batch}',flush=True)
                continue
            # Commit only a complete batch; generator failures cannot duplicate
            # already appended images when the batch is retried.
            for xywh,score,native in batch_outputs:
                boxes.extend(xywh.tolist());scores.extend(score.tolist());classes.extend(native.tolist());offsets.append(len(scores))
            actual_batches.append(len(chunk));start+=len(chunk)
            print(f'INFER {role_tag}/{spec["id"]}: {start}/{len(images)} batch={batch}',flush=True)
        if len(offsets)!=len(images)+1:raise RuntimeError('Inference image/result order mismatch')
        arrays={'image_ids':np.array([im['id'] for im in images],np.int64),'offsets':np.array(offsets,np.int64),
                'bbox':np.asarray(boxes,np.float32).reshape(-1,4),'score':np.array(scores,np.float32),'category':np.array(classes,np.int32),'actual_batch_sizes':np.array(actual_batches,np.int32)}
        cache_write(path,cache_identity,arrays);return arrays,path
    finally:
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()


def _predict_batch(model,paths_batch,spec,conf,device):
    """Collect a whole batch transactionally before committing cached predictions."""
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    arch=spec['architecture'];out=[]
    if arch in ULTRALYTICS_YOLO_ARCHS or arch=='RTDETR_L':
        _ensure_ultralytics_safe_nms()
        kwargs={'source':[str(p) for p in paths_batch],'imgsz':spec['input_size'],'conf':conf['score_floor'],
                'max_det':conf['max_det'],'device':device,'half':False,'verbose':False,'stream':True,'save':False,'rect':False}
        if arch not in NMS_FREE_ARCHS:kwargs.update(iou=conf['nms_iou'],agnostic_nms=False)
        for result in model.predict(**kwargs):
            xyxy=result.boxes.xyxy.detach().float().cpu().numpy();score=result.boxes.conf.detach().float().cpu().numpy()
            cats=result.boxes.cls.detach().cpu().numpy().astype(int)
            use=np.argsort(-score,kind='stable');use=use[score[use]>=conf['score_floor']][:conf['max_det']]
            xywh=xyxy[use].copy();xywh[:,2:]-=xywh[:,:2]
            native=np.array([spec['output_category_ids'][int(c)] for c in cats[use]],int)
            out.append((xywh,score[use],native))
    else:
        tensors=[]
        for path in paths_batch:
            with Image.open(path) as image:tensors.append(to_tensor(image.convert('RGB')).to(device))
        with torch.inference_mode(),torch.autocast(device_type=tensors[0].device.type,enabled=False):results=model(tensors)
        for result in results:
            xyxy=result['boxes'].detach().float().cpu().numpy();score=result['scores'].detach().float().cpu().numpy()
            native=result['labels'].detach().cpu().numpy();use=score>=conf['score_floor']
            xywh=xyxy[use].copy();xywh[:,2:]-=xywh[:,:2];out.append((xywh,score[use],native[use]))
    return out

def frozen_embeddings(run,dataset,paths,content_sha,role_tag,device='auto'):
    import torch
    import torchvision
    from PIL import Image
    weights=ROOT/paths['feature_weights']
    if sha(weights)!=paths['feature_weights_sha256']:raise RuntimeError('Frozen embedding weights changed')
    images=sorted(dataset['images'],key=lambda x:x['id'])
    if device=='auto':device='cuda:0' if torch.cuda.is_available() else 'cpu'
    key={'image_content_sha':content_sha,'weights_sha':sha(weights),'preprocessing':'ImageNet_ResNet18_V1_resize256_center224',
         'device_type':str(device).split(':')[0],'library_versions':versions(),'code_sha':sha(Path(__file__))}
    path=run/'cache/features'/(identity(key)[:20]+'.npz')
    cached=checked_cache(path,key)
    if cached is not None:return cached['features']
    model=torchvision.models.resnet18(weights=None);model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));model.fc=torch.nn.Identity()
    model=model.to(device).eval();pre=torchvision.models.ResNet18_Weights.IMAGENET1K_V1.transforms();rows=[]
    for start in range(0,len(images),32):
        tensors=[]
        for im in images[start:start+32]:
            with Image.open(image_path(paths,im)) as pil:tensors.append(pre(pil.convert('RGB')))
        with torch.inference_mode():rows.append(model(torch.stack(tensors).to(device)).cpu().numpy())
    X=np.concatenate(rows);X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    cache_write(path,key,{'image_ids':np.array([im['id'] for im in images]),'features':X});return X
