"""Official COCO matching; weighted accumulation is audited against native AP.

Native crowd is never converted into a class-independent ignore rectangle.
Dataset-defined ignore rectangles are an explicit, separate protocol operation.
"""
from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
import io
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from .metrics import weighted_ap

AREAS = {'all':[0.,1e12], 'native_small':[0.,32.**2], 'native_medium':[32.**2,96.**2], 'native_large':[96.**2,1e12]}
DESCRIPTIVE_AREAS = {'stratum_small':[0.,np.nextafter(32.**2,-np.inf)],
                     'stratum_medium':[32.**2,np.nextafter(96.**2,-np.inf)],
                     'stratum_large':[96.**2,1e12]}
YOLO_LETTERBOX_ARCHS = {'YOLO11n','YOLO11s','YOLOv9c','YOLOv10s','YOLOv10m','YOLO12s'}
TORCHVISION_RCNN_ARCHS = {'FasterRCNN','FCOS','RetinaNet','FasterRCNN_MobileNetV3_FPN','FasterRCNN_MobileNetV3_320_FPN'}
SQUARE_STRETCH_ARCHS = {'RTDETR_L','SSD300_VGG16','SSDLite320_MobileNetV3'}

class DeclaredCOCOeval(COCOeval):
    """Preserve an explicitly declared non-crowd ignore bit without making it crowd."""
    def _prepare(self):
        super()._prepare()
        for rows in self._gts.values():
            for row in rows:row['ignore']=bool(row.get('ignore',False) or row.get('paper1_ignore',False))

    def evaluateImg(self,imgId,catId,aRng,maxDet):
        row=super().evaluateImg(imgId,catId,aRng,maxDet)
        if row is None or not getattr(self,'region_ignore',False):return row
        regions=self.cocoGt.imgs[imgId].get('ignore_regions',[])
        thr=float(getattr(self,'ignore_ioa',.5))
        if regions:
            regional=np.array([ignored_fraction(self.cocoDt.anns[d]['bbox'],regions)>=thr for d in row['dtIds']],bool)
            # A valid GT match has priority. Only otherwise-unmatched detections
            # are absorbed by a class-independent dataset ignore region.
            row['dtIgnore'] |= (np.asarray(row['dtMatches'])==0)&regional[None,:]
        return row

def ignored_fraction(box, regions):
    """Exact continuous union IoA, half-open rectangles; no raster rounding."""
    x,y,w,h=map(float,box)
    if w<=0 or h<=0: return 0.
    clipped=[]
    for rx,ry,rw,rh in regions:
        a,b=max(x,float(rx)),min(x+w,float(rx+rw)); c,d=max(y,float(ry)),min(y+h,float(ry+rh))
        if b>a and d>c: clipped.append((a,b,c,d))
    if not clipped:return 0.
    edges=sorted(set(v for r in clipped for v in r[:2])); area=0.
    for a,b in zip(edges,edges[1:]):
        intervals=sorted((c,d) for l,r,c,d in clipped if l<b and r>a)
        lo=hi=None; total=0.
        for c,d in intervals:
            if hi is None:lo,hi=c,d
            elif c<=hi:hi=max(hi,d)
            else:total+=hi-lo;lo,hi=c,d
        if hi is not None:total+=hi-lo
        area+=(b-a)*total
    return min(1.,max(0.,area/(w*h)))

def filter_predictions(dataset,predictions,score_floor,ignore_mode='dataset_regions',ignore_ioa=.5):
    ims={int(x['id']):x for x in dataset['images']};cats={int(x['id']) for x in dataset['categories']};kept=[]
    if ignore_mode not in {'dataset_regions','none'}:raise ValueError('Unknown ignore mode')
    if not 0.<float(ignore_ioa)<=1.:raise ValueError('Invalid ignore_ioa threshold')
    for det in predictions:
        if int(det['image_id']) not in ims or int(det['category_id']) not in cats:raise ValueError('Unknown prediction image/category')
        if not np.isfinite(det['score']) or len(det['bbox'])!=4 or not np.isfinite(det['bbox']).all():raise ValueError('Nonfinite detection')
        if det['score']<score_floor or min(det['bbox'][2:])<=0:continue
        kept.append(det)
    return kept

def input_resize_factors(image,input_size,architecture='YOLO11n'):
    """Declared input geometry; padding translates boxes but does not change area.

    RT-DETR stretches to a square. Torchvision detectors (FasterRCNN, FCOS,
    RetinaNet) resize the short side with a max-side cap and floor dimensions.
    Ultralytics YOLO detectors use LetterBox scalar gain.
    """
    width,height=int(image['width']),int(image['height'])
    if architecture in SQUARE_STRETCH_ARCHS:return input_size/width,input_size/height
    if architecture in TORCHVISION_RCNN_ARCHS:
        ratio=min(input_size/min(width,height),round(input_size*1.666666667)/max(width,height))
        return int(width*ratio)/width,int(height*ratio)/height
    if architecture not in YOLO_LETTERBOX_ARCHS:raise ValueError(f'Unknown input resize geometry: {architecture}')
    ratio=input_size/max(width,height);return ratio,ratio


def match(dataset,predictions,*,max_det=100,score_floor=.001,ignore_mode='dataset_regions',ignore_ioa=.5,input_size=640,scale_edges=(8,16,24,32,64,96),architecture='YOLO11n'):
    images=sorted(deepcopy(dataset['images']),key=lambda im:im['id']);lookup={int(x['id']):i for i,x in enumerate(images)}
    categories=sorted(dataset['categories'],key=lambda c:c['id']);cids=[int(x['id']) for x in categories]
    if len(lookup)!=len(images):raise ValueError('Duplicate image IDs')
    annotations=deepcopy(dataset['annotations']);known=set(lookup)
    if len({a['id'] for a in annotations})!=len(annotations):raise ValueError('Duplicate annotation IDs')
    # Official crowd semantics are preserved. Invalid/custom ignored annotations
    # must have been explicitly translated by the dataset adapter.
    for a in annotations:
        if a['image_id'] not in known:raise ValueError('Unknown annotation image')
        a.setdefault('area',float(a['bbox'][2]*a['bbox'][3]));a.setdefault('iscrowd',0)
    kept=filter_predictions(dataset,predictions,score_floor,ignore_mode,ignore_ioa)
    gt=COCO();gt.dataset={'info':{},'images':images,'categories':categories,'annotations':annotations}
    # Input-scale bins use an area change of coordinates before official matching.
    bounds=[0.,*map(float,scale_edges),float('inf')]
    area_specs={**AREAS,**DESCRIPTIVE_AREAS,**{f'input_{int(lo)}_{int(hi) if np.isfinite(hi) else "inf"}':[lo**2,np.nextafter(hi**2,-np.inf) if np.isfinite(hi) else 1e12] for lo,hi in zip(bounds,bounds[1:])}}
    out={'image_ids':np.array([x['id'] for x in images],dtype=np.int64),'category_ids':np.array(cids,dtype=np.int64)}
    for coord in ['native','input']:
        local_gt=deepcopy(gt.dataset);local_kept=deepcopy(kept)
        if coord=='input':
            for a in local_gt['annotations']:
                im=images[lookup[a['image_id']]];sx,sy=input_resize_factors(im,input_size,architecture);a['area']=a['bbox'][2]*a['bbox'][3]*sx*sy
                a['bbox']=[float(v)*factor for v,factor in zip(a['bbox'],[sx,sy,sx,sy])]
            for d in local_kept:
                im=images[lookup[d['image_id']]];sx,sy=input_resize_factors(im,input_size,architecture);d['bbox']=[float(v)*factor for v,factor in zip(d['bbox'],[sx,sy,sx,sy])]
            for im in local_gt['images']:
                sx,sy=input_resize_factors(im,input_size,architecture);im['ignore_regions']=[[float(v)*factor for v,factor in zip(box,[sx,sy,sx,sy])] for box in im.get('ignore_regions',[])]
        with redirect_stdout(io.StringIO()):
            cg=COCO();cg.dataset=local_gt;cg.createIndex()
            if local_kept:dt=cg.loadRes(local_kept)
            else:dt=COCO();dt.dataset={**local_gt,'annotations':[]};dt.createIndex()
            ev=DeclaredCOCOeval(cg,dt,'bbox');ev.region_ignore=ignore_mode=='dataset_regions';ev.ignore_ioa=float(ignore_ioa)
            ev.params.imgIds=list(lookup);ev.params.catIds=cids;ev.params.maxDets=[int(max_det)]
            specs={k:v for k,v in area_specs.items() if k.startswith('input_')==(coord=='input')}
            ev.params.areaRng=[v for v in specs.values()];ev.params.areaRngLbl=list(specs);ev.evaluate();ev.accumulate()
        for ai,area in enumerate(specs):
            for ci,cid in enumerate(cids):
                counts=np.zeros(len(images),np.int32);ix=[];score=[];tp=[];fp=[]
                rows=ev.evalImgs[(ci*len(specs)+ai)*len(images):(ci*len(specs)+ai+1)*len(images)]
                for row in rows:
                    if row is None:continue
                    i=lookup[int(row['image_id'])];counts[i]=np.count_nonzero(~np.asarray(row['gtIgnore'],bool))
                    scores=np.asarray(row['dtScores'],float);use=~np.asarray(row['dtIgnore'],bool);hit=np.asarray(row['dtMatches'])>0
                    ix.extend([i]*len(scores));score.extend(scores);tp.append(hit&use);fp.append(~hit&use)
                order=np.argsort(-np.asarray(score),kind='stable');base=f'{area}__c{cid}_'
                out[base+'gt']=counts;out[base+'image']=np.asarray(ix,np.int32)[order];out[base+'score']=np.asarray(score,float)[order]
                out[base+'tp']=np.concatenate(tp,axis=1)[:,order] if tp else np.zeros((10,0),bool)
                out[base+'fp']=np.concatenate(fp,axis=1)[:,order] if fp else np.zeros((10,0),bool)
            precision=ev.eval['precision'][:,:,:,ai,-1];valid=precision>=0
            native=float(precision[valid].mean()*100) if valid.any() else np.nan
            eligible=[c for c in cids if out[f'{area}__c{c}_gt'].sum()>0]
            reproduced=weighted_ap(out,np.ones(len(images)),area,eligible)['ap'] if eligible else np.nan
            if np.isfinite(native) and not np.isclose(native,reproduced,atol=1e-8,rtol=0):raise RuntimeError(f'Official AP parity failed: {area}: {native} vs {reproduced}')
            out[area+'__reference_ap']=np.array(native)
            has_extensions=any(a.get('paper1_ignore',False) for a in annotations) or (ignore_mode=='dataset_regions' and any(im.get('ignore_regions') for im in images))
            out[area+'__official_ap']=np.array(np.nan if has_extensions else native)
    return out

def subset_pack(pack,ids):
    ix=np.flatnonzero(np.isin(pack['image_ids'],list(ids)));mapping=np.full(len(pack['image_ids']),-1,int);mapping[ix]=np.arange(len(ix))
    out={'image_ids':pack['image_ids'][ix],'category_ids':pack['category_ids']}
    for key,value in pack.items():
        if key.endswith('_gt'):out[key]=value[ix]
        elif key.endswith('_image'):
            base=key[:-5];keep=mapping[value]>=0;out[key]=mapping[value[keep]].astype(np.int32)
            for suffix in ['score','tp','fp']:
                a=pack[base+suffix];out[base+suffix]=a[:,keep] if a.ndim==2 else a[keep]
    return out
