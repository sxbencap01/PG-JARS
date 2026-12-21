"""One-time read-only migration, not a runtime dependency on the source checkout.

Usage: python tools/migrate_assets.py --source PATH_TO_HISTORICAL_CHECKOUT
Copies only required annotations, memberships, trained weights and paper tables.
No training, prediction, download or alteration of the source is performed.
"""
from __future__ import annotations
import argparse
import ast
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile
import numpy as np
from PIL import Image

DEST=Path(__file__).resolve().parents[1]
def read(path):
    p=Path(path)
    with (gzip.open(p,'rt',encoding='utf-8-sig') if p.suffix=='.gz' else p.open(encoding='utf-8-sig')) as f:return json.load(f)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with (gzip.open(p,'wt',encoding='utf-8') if p.suffix=='.gz' else p.open('w',encoding='utf-8')) as f:json.dump(d,f,ensure_ascii=False,indent=None if p.suffix=='.gz' else 2)

def main():
    raise RuntimeError("V14.1 forbids migration of historical detector weights, memberships and result tables")
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--rtdetr-weights',type=Path);a=ap.parse_args();src=a.source.resolve()
    if src==DEST:raise ValueError('Source must be a different checkout')
    if (DEST/'configs/paper1.json').exists() and read(DEST/'configs/paper1.json').get('training_enabled') is False:
        raise RuntimeError('Archived migration template cannot overwrite a fixed-bank protocol; use a separate destination')
    log=[]
    def copy(p,relative):
        p=Path(p);out=DEST/relative
        if not p.is_file():raise FileNotFoundError(p)
        expected=sha(p);out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists() and sha(out)!=expected:raise RuntimeError(f'Refusing to overwrite different asset: {out}')
        if not out.exists():shutil.copyfile(p,out)
        if sha(out)!=expected:raise RuntimeError('Copy checksum failure')
        log.append({'source':str(p),'copy':str(out.relative_to(DEST)).replace('\\','/'),'sha256':expected,'bytes':out.stat().st_size});return str(out.relative_to(DEST)).replace('\\','/')
    cfg=read(src/'configs/e8.json');data=Path(cfg['dataset_root'])
    for name in ['development.json.gz','exploratory.json.gz','memberships.json']:
        copy(src/'inputs'/name,'inputs/annotations/'+name)
    ai=src/'artifacts/20261123_170200/p2_b0_aitod_gate'
    copy(ai/'P2B0_IMAGE_MANIFEST.csv','inputs/annotations/aitod_parent_roles.csv')
    copy(ai/'P2B0_FROZEN_DATA.json','inputs/annotations/aitod_original_metadata.json')
    raw_zip=next((data/'aitod').glob('aitod/v2/*/AI-TOD.zip'))
    with zipfile.ZipFile(raw_zip) as archive:payload=archive.read('AI-TOD/annotations.zip')
    native_zip=DEST/'inputs/annotations/aitod_native_annotations.zip'
    if native_zip.exists() and native_zip.read_bytes()!=payload:raise RuntimeError('Native AI-TOD annotation asset changed')
    native_zip.write_bytes(payload)
    log.append({'source':str(raw_zip)+'!AI-TOD/annotations.zip','copy':native_zip.relative_to(DEST).as_posix(),'sha256':sha(native_zip),'bytes':native_zip.stat().st_size})
    # Materialise the exact unused-sequence native UAVDT annotations once.
    text=(src/'e9_suite/src/e9_common.py').read_text(encoding='utf-8-sig');node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='load_uavdt_24seq_unified')
    env={'ROOT':src,'read':read,'Path':Path,'defaultdict':defaultdict,'Image':Image,'re':re,'UAVDT_CLS_MAP':{0:4,1:6,2:9}}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(src/'e9_suite/src/e9_common.py'),'exec'),env)
    save(DEST/'inputs/annotations/uavdt_unused24.json.gz',env['load_uavdt_24seq_unified'](cfg))
    coco_path=data/cfg['coco']['official_instances_json'];copy(coco_path,'inputs/annotations/coco_val2017.json')
    coco=read(coco_path);coco_cats=sorted(c['id'] for c in coco['categories'])
    weights={}
    def model(identifier,arch,size,path,output_ids,num_classes=None,expected=None):
        p=Path(path);digest=sha(p)
        if expected and expected!=digest:raise RuntimeError(f'Weight manifest mismatch: {identifier}')
        target='assets/weights/'+digest[:16]+p.suffix
        if digest not in weights:copy(p,target);weights[digest]=target
        return {'id':identifier,'architecture':arch,'input_size':int(size),'weights':weights[digest],'weights_sha256':digest,
                'output_category_ids':output_ids,'num_classes':num_classes}
    bank={}
    coco_models=[]
    for size in [320,480,640,960]:coco_models.append(model(f'yolo11n_i{size}','YOLO11n',size,src/'assets/yolo11n.pt',coco_cats))
    fc=Path.home()/'.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'
    for size in [400,600,800,1000]:coco_models.append(model(f'frcnn_r50v2_i{size}','FasterRCNN',size,fc,coco_cats,91))
    rt=a.rtdetr_weights or src.parent/'V11.2/assets/rtdetr-l.pt'
    rt_expected=read(src/'artifacts/20261124_092600/e8/a0_cache/coco_raw_preds/rtdetrl_i480.meta.json')['identity']['weights_sha']
    for size in [480,640,800]:coco_models.append(model(f'rtdetrl_i{size}','RTDETR_L',size,rt,coco_cats,expected=rt_expected))
    bank['coco']=coco_models
    historical=read(src/'artifacts/20261119_183331/e4/CANDIDATES.json')
    bank['visdrone32']=[model(m['id'],'YOLO11n',m['infer'],m['path'],list(range(1,11)),expected=m['sha256']) for m in historical]
    wanted=['yolo11n_t640_i640_s17_e35','yolo11n_t640_i960_s17_e50','yolo11n_t960_i640_s17_e50','yolo11n_t960_i960_s17_e50']
    aerial=[next(m for m in bank['visdrone32'] if m['id']==mid) for mid in wanted]
    ck=src/'e9_suite/runs/20261125_141500/caches/aerial_1A/checkpoints'
    ck_manifest=read(ck.parent/'P01B_AERIAL_3ARCH_MANIFEST.json')['checkpoint_shas']
    for stem,arch in [('rtdetrl','RTDETR_L'),('frcnn','FasterRCNN')]:
        for epoch in [3,6]:
            tag=f'{"rtdetr" if stem=="rtdetrl" else stem}_e{epoch:02d}'
            for size in [640,960]:aerial.append(model(f'{stem}_vd_e{epoch:02d}_i{size}',arch,size,ck/(tag+'.pt'),list(range(1,11)),11 if arch=='FasterRCNN' else None,ck_manifest[tag]))
    bank['aerial']=aerial
    aim=read(src/'artifacts/20261123_214800/p2_b1_aitod_train/P2B_MODELS_MANIFEST.json')['models']
    bank['aitod']=[model(m['id'],'YOLO11n',m['infer_size'],m['path'],list(range(1,9)),expected=m['sha256']) for m in aim]
    save(DEST/'configs/models.json',bank)
    resnet=Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
    resnet_copy=copy(resnet,'assets/weights/resnet18-f37072fd.pth')
    settings={'dataset_root':str(data).replace('\\','/'),'coco_image_dir':cfg['coco']['images_dir'],
              'bdd_image_dir':'BDD100K/bdd100k/images/100k/val','bdd_labels':'BDD100K/labels/det_20/det_val.json',
              'feature_weights':resnet_copy,'feature_weights_sha256':sha(resnet)}
    save(DEST/'configs/paths.json',settings)
    # Preserve previously accessed BDD groups as exclusions; new code never reads
    # the old run at execution time and never assumes BDD itself is untouched.
    f1=src/'paper1_validation_suite/runs/20261125_p1v1/protocol/F1_FROZEN_N3_MANIFEST.json'
    previous=read(f1) if f1.exists() else {}
    old_names=previous.get('cal_images',[])+previous.get('eval_images',[])
    save(DEST/'inputs/exclusions/previous_bdd_access.json',{'image_names':old_names,'filename_prefix_groups':sorted({Path(x).stem.split('-')[0] for x in old_names}),
          'group_interpretation':'conservative filename-prefix exclusion; not an assertion of independent physical rides','original_manifest_sha':sha(f1) if f1.exists() else None})
    # Historical tables are explicitly read-only evidence, not fresh V14 outputs.
    package=src/'submission/paper1_matching_utility_E1_E8_20261125'
    for group in ['data/raw','data/derived','data/reanalysis','data/reanalysis_sources']:
        for p in (package/group).glob('*'):
            if p.is_file() and p.suffix in {'.json','.csv'}:copy(p,'historical/'+group+'/'+p.name)
    for name in ['plot_paper.py']:
        copy(package/'scripts'/name,'historical/scripts/'+name)
    for p in (package/'audit').glob('*'):
        if p.name in ['FIGURE_INDEX.json','DATA_TRANSFORMS.json','PDF_TEXT_AUDIT.json']:copy(p,'historical/audit/'+p.name)
    save(DEST/'audit/MIGRATION_MANIFEST.json',{'source_checkout':str(src),'files':log,'training_started':False,'inference_started':False,'runtime_imports_from_source':False})
    print(json.dumps({'copied_files':len(log),'unique_detector_weights':len(weights),'banks':{k:len(v) for k,v in bank.items()},'bytes':sum(x['bytes'] for x in log)},ensure_ascii=False))

if __name__=='__main__':main()
