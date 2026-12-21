"""Auditable Torchvision ports of PCR (ICCV 2025) and BoS (ICLR 2024).

These are protocol adaptations, not claimed bitwise reproductions: multiclass
class-aware matching, FPN feature dropout, a declared candidate cap, and Source
group-subsample calibration replace upstream single-class corruption meta-sets.
NMS-free and unsupported backends are explicitly unavailable, never substituted
with fake pre-NMS boxes. No TargetEval metadata or labels are used in fitting.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from .io import ROOT, identity, sha, checked_cache, cache_write, read
from .metrics import weighted_ap

SUPPORTED={'FasterRCNN','FCOS','RetinaNet'}
REFERENCES={
    'PCR':{'paper':'https://arxiv.org/abs/2508.12082',
           'repository':'https://github.com/YonseiML/autoeval-det',
           'reviewed_revision':'a63b07f0cd7f5f42c24612eb02c3c3e3ce2715a2'},
    'BoS':{'paper':'https://arxiv.org/abs/2403.13803',
           'repository':'https://github.com/YangYangGirl/BoS',
           'reviewed_revision':'4dc055e3ded5bdc4cb07547255aad63629a096a3'}}


def iou_matrix(a,b):
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(2)
    aa=np.maximum(a[:,2:]-a[:,:2],0).prod(1);bb=np.maximum(b[:,2:]-b[:,:2],0).prod(1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)


def bos_score(normal,perturbed):
    """Class-aware Hungarian IoU; unmatched predictions receive zero stability."""
    a,la=normal;b,lb=perturbed
    if not len(a) and not len(b):return np.nan
    value=0.
    for label in np.union1d(la,lb):
        x=np.asarray(a)[np.asarray(la)==label];y=np.asarray(b)[np.asarray(lb)==label]
        if len(x) and len(y):
            matrix=iou_matrix(x,y);ii,jj=linear_sum_assignment(-matrix);value+=matrix[ii,jj].sum()
    return float(value/max(len(a),len(b),1))


def pcr_scores(boxes,scores,labels,*,nms_iou=.5,confidence=.6,candidate_cap=1000):
    """Consistency and reliability from genuine pre-NMS candidates.

    Confidence sigmoid slopes -10/+10 and reliability floor .1 are declared.
    Empty/undefined images stay NaN; they are not positive evidence of quality.
    """
    boxes=np.asarray(boxes,float).reshape(-1,4);scores=np.asarray(scores,float);labels=np.asarray(labels)
    keep=(scores>.05)&np.isfinite(scores)&np.isfinite(boxes).all(1)&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    order=np.flatnonzero(keep);order=order[np.argsort(-scores[order],kind='stable')[:candidate_cap]]
    boxes,scores,labels=boxes[order],scores[order],labels[order]
    if not len(boxes):return np.array([np.nan,np.nan])
    overlaps=iou_matrix(boxes,boxes);active=np.ones(len(boxes),bool);final=[];cons=[];neighbors=[]
    for i in range(len(boxes)):
        if not active[i]:continue
        related=(overlaps[i]>nms_iou)&(labels==labels[i]);related[i]=False
        final.append(i);neighbors.append(related)
        others=boxes[related]
        if len(others):
            envelope=np.r_[others[:,:2].min(0),others[:,2:].max(0)]
            overlap=float(iou_matrix(boxes[i:i+1],envelope[None])[0,0])
            distance=np.linalg.norm((envelope[:2]+envelope[2:]-boxes[i,:2]-boxes[i,2:])/2)
            radius=max(np.linalg.norm(boxes[i,2:]-boxes[i,:2])/4,1e-12)
            cons.append(.5*overlap+.5*float(np.clip(1-distance/radius,0.0,1.0)))
        else:cons.append(0.)
        active[related]=False
    final=np.array(final,int)
    consistency=float(np.mean(np.array(cons)*expit(-10*(scores[final]-confidence))))
    suppressed=np.ones(len(boxes),bool);suppressed[final]=False
    reliability_mass=.1+.9*expit(10*(scores-confidence))
    denominator=float(reliability_mass[suppressed].sum())
    supported=np.zeros(len(boxes),bool)
    for i,related in zip(final,neighbors):
        if scores[i]>confidence:supported|=related&suppressed
    reliability=float(reliability_mass[supported].sum()/denominator) if denominator>0 else np.nan
    return np.array([consistency,reliability])


def diagnostic_path(run,name,role,mid):
    return Path(run)/'cache/detector_diagnostics'/name/role/(mid+'.npz')


def collect(run,dataset,spec,paths,settings,content_sha,name,role,options):
    if role not in {'Source','Cal'}:raise ValueError('Detection baseline fitting diagnostics only read Source/Cal')
    if spec['architecture'] not in SUPPORTED:return {'status':'unsupported_backend_or_NMS_free','architecture':spec['architecture']}
    dest=diagnostic_path(run,name,role,spec['id'])
    key={'content':content_sha,'weights':spec['weights_sha256'],'settings':settings,'options':options,
         'implementation':sha(Path(__file__)),'scope':'PCR_BoS_Torchvision_protocol_ports'}
    if checked_cache(dest,key) is not None:return {'status':'verified_cached'}
    import torch
    from torchvision.ops import boxes as box_ops
    from torchvision.transforms.functional import to_tensor
    from PIL import Image
    from .inference import load_model
    from .datasets import image_path
    device=settings['device']
    if device=='auto':device='cuda:0' if torch.cuda.is_available() else 'cpu'
    model=load_model(spec,device,settings);captured=[];original=box_ops.batched_nms
    def capture(boxes,scores,labels,threshold):
        captured.append((boxes.detach().float().cpu().numpy(),scores.detach().float().cpu().numpy(),labels.detach().cpu().numpy()))
        return original(boxes,scores,labels,threshold)
    rows=[];ids=[]
    try:
        # Single-image forwards allow the final NMS call to be distinguished
        # from Faster R-CNN RPN calls. Restored even when inference raises.
        box_ops.batched_nms=capture
        for im in sorted(dataset['images'],key=lambda x:x['id']):
            with Image.open(image_path(paths,im)) as pil:t=to_tensor(pil.convert('RGB')).to(device)
            captured.clear()
            with torch.inference_mode():normal=model([t])[0]
            if captured:
                pre_boxes,pre_scores,pre_labels=captured[-1]
                use=np.isin(pre_labels,options.get('native_categories',spec.get('output_category_ids',np.unique(pre_labels))))
                pcr=pcr_scores(pre_boxes[use],pre_scores[use],pre_labels[use],candidate_cap=int(options.get('candidate_cap',1000)))
            else:pcr=np.full(2,np.nan)
            def drop(module,args,output):
                return type(output)((k,torch.nn.functional.dropout(v,p=float(options.get('dropout_probability',.01)),training=True)) for k,v in output.items())
            hook=model.backbone.register_forward_hook(drop)
            try:
                devices=[t.device.index or 0] if t.is_cuda else []
                with torch.random.fork_rng(devices=devices),torch.inference_mode():
                    torch.manual_seed(int(options.get('seed',17))+int(im['id']));perturbed=model([t])[0]
            finally:hook.remove()
            selected_outputs=[]
            for result in [normal,perturbed]:
                labels=result['labels'].cpu().numpy();boxes=result['boxes'].cpu().numpy()
                use=np.isin(labels,options.get('native_categories',np.unique(labels)))
                selected_outputs.append((boxes[use],labels[use]))
            score=bos_score(*selected_outputs)
            ids.append(im['id']);rows.append([*pcr,score])
    finally:
        box_ops.batched_nms=original;del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
    cache_write(dest,key,{'image_ids':np.array(ids),'features':np.asarray(rows,float)})
    return {'status':'computed_protocol_port','images':len(ids),'extra_forward_passes_per_image':1}


def fit_predict(source_features,cal_features,source_pack,source_groups,panel,cal_indices,*,seed=17,draws=24,minimum_groups=10):
    """Source-only meta-regression, applied to the designated Cal image sample."""
    groups=np.asarray(source_groups,str);unique=np.unique(groups);rng=np.random.default_rng(seed)
    if len(unique)<minimum_groups:return np.nan,{'status':'too_few_Source_groups'}
    X=[];Y=[]
    def aggregate(values):
        valid=np.isfinite(values).all(1)
        if not valid.any():return None
        # Keep coverage as a predictor; undefined images are not assigned zero
        # quality or silently treated as a fully observed target domain.
        return np.r_[values[valid].mean(0),float(valid.mean())]
    for _ in range(draws):
        selected=rng.choice(unique,size=max(2,int(.7*len(unique))),replace=False);ix=np.flatnonzero(np.isin(groups,selected))
        w=np.zeros(len(groups));w[ix]=1;ap=weighted_ap(source_pack,w,panel=panel)
        values=aggregate(source_features[ix])
        if ap['evaluable'] and values is not None:X.append(values);Y.append(ap['ap'])
    if len(X)<max(8,source_features.shape[1]+3):return np.nan,{'status':'insufficient_evaluable_Source_meta_samples','valid_samples':len(X)}
    target=cal_features[np.asarray(cal_indices,int)]
    target_mean=aggregate(target) if len(target) else None
    if target_mean is None:return np.nan,{'status':'undefined_Cal_diagnostic_feature'}
    X=np.asarray(X);center=X.mean(0);scale=np.maximum(X.std(0),1e-6)
    design=np.c_[np.ones(len(X)),(X-center)/scale];penalty=np.eye(design.shape[1])*1e-3;penalty[0,0]=0
    beta=np.linalg.solve(design.T@design+penalty,design.T@np.array(Y))
    estimate=float(np.clip(np.r_[1.,(target_mean-center)/scale]@beta,0,100))
    return estimate,{'status':'ok','coefficients':beta.tolist(),'valid_Source_meta_samples':len(X),
                     'fit_roles':['Source'],'apply_role':'Cal','Eval_accessed':False,
                     'Cal_diagnostic_image_coverage':float(target_mean[-1]),
                     'missingness_coverage_is_regression_covariate':True,
                     'upstream_corruption_meta_set_reproduced':False}


def frozen_scores(run,name,specs,source_packs,source_groups,panel,record,options=None):
    options=options or {};methods=options.get('methods',list(REFERENCES))
    scores={method:{} for method in methods};ledger=[]
    for spec in specs:
        mid=spec['id'];files=[diagnostic_path(run,name,r,mid) for r in ['Source','Cal']]
        for method,columns in [('PCR',[0,1]),('BoS',[2])]:
            if method not in methods:continue
            if spec['architecture'] not in SUPPORTED:
                value=np.nan;meta={'status':'unsupported_backend_or_NMS_free'}
            elif not all(p.is_file() for p in files):
                value=np.nan;meta={'status':'diagnostic_cache_missing'}
            else:
                source,cal=[np.load(p,allow_pickle=False) for p in files]
                try:
                    if not np.array_equal(source['image_ids'],source_packs[mid]['image_ids']):raise RuntimeError('Baseline Source image order changed')
                    if not np.array_equal(cal['image_ids'][record['indices']],record['image_ids']):raise RuntimeError('Baseline Cal design image order changed')
                    value,meta=fit_predict(source['features'][:,columns],cal['features'][:,columns],source_packs[mid],source_groups,panel,record['indices'],seed=record['seed'],
                        minimum_groups=int(options.get('meta_fit_min_groups',10)),draws=int(options.get('meta_fit_draws',24)))
                finally:source.close();cal.close()
            scores[method][mid]=value;ledger.append({'method':method,'model':mid,**meta})
    return scores,ledger

