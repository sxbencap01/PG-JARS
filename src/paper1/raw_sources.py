"""Native dataset readers. Only raw labels and optionally read-only existing image caches; no prior splits or trained weights."""
from collections import defaultdict
from pathlib import Path
import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from .io import read,sha


def categories(names):return [{'id':i+1,'name':n} for i,n in enumerate(names)]


def native_coco(root,split):
    direct=root/'COCO/annotations'/f'instances_{split}.json'
    archive=root/'COCO/source_official/annotations_trainval2017.zip'
    if direct.exists():ds=read(direct);origin={'file':str(direct),'sha256':sha(direct)}
    elif archive.exists():
        with zipfile.ZipFile(archive) as z:payload=z.read(f'annotations/instances_{split}.json')
        import hashlib
        ds=json.loads(payload);origin={'file':str(archive),'member':f'annotations/instances_{split}.json','member_sha256':hashlib.sha256(payload).hexdigest()}
    else:raise FileNotFoundError('Official COCO instances_'+split+'.json missing; converted YOLO labels are not an admissible substitute')
    for im in ds['images']:
        im.update(file_name=str(root/'COCO/coco2017_yolo/images'/split/Path(im['file_name']).name),
                  group_id='coco_image:'+str(im['id']),native_split=split,ignore_regions=[])
    # Segmentation is not used; retain native area, crowd and bounding boxes.
    kept=[];dropped=[]
    for a in ds['annotations']:
        b=a['bbox']
        # Official COCO contains a few zero-extent boxes (undefined IoU); drop them from the native corpus and record each one.
        if len(b)!=4 or min(b[2:])<=0:dropped.append({'id':a['id'],'image_id':a['image_id'],'bbox':b,'category_id':a.get('category_id')});continue
        kept.append({k:v for k,v in a.items() if k!='segmentation'})
    ds['annotations']=kept
    origin['dropped_degenerate_boxes']=dropped;origin['dropped_degenerate_box_count']=len(dropped)
    ds['origin']=origin;return ds


def _member_image(z,member,destination,*,read_only=False):
    """Extract exactly a named image, never archive paths or executable content."""
    p=destination/Path(member).name
    if read_only and not p.is_file():
        raise FileNotFoundError('Read-only image cache is incomplete; no extraction permitted: '+str(p))
    if not read_only:p.parent.mkdir(parents=True,exist_ok=True)
    info=z.getinfo(member)
    if not p.exists():
        with z.open(member) as src,p.open('wb') as dst:
            import shutil
            shutil.copyfileobj(src,dst)
    # CRC is checked even when reusing an extracted raw image.
    import zlib
    crc=0
    with p.open('rb') as f:
        while block:=f.read(1024*1024):crc=zlib.crc32(block,crc)
    if p.stat().st_size!=info.file_size or crc!=info.CRC:raise RuntimeError('Raw archive/image mismatch: '+str(p))
    return p


def native_visdrone(root,work,*,read_only=False):
    from PIL import Image
    images=[];annotations=[];origins=[];exceptions=[]
    names=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
    for split in ['train','val','test-dev']:
        p=root/'visdroneTask1ObjectDetectioninImages'/f'VisDrone2019-DET-{split}.zip'
        origins.append({'file':str(p),'sha256':sha(p)})
        with zipfile.ZipFile(p) as z:
            anns={Path(n).stem:n for n in z.namelist() if '/annotations/' in '/'+n and n.endswith('.txt')}
            ims=sorted(n for n in z.namelist() if '/images/' in '/'+n and n.lower().endswith(('.jpg','.png')))
            for member in ims:
                stem=Path(member).stem
                if stem not in anns:raise FileNotFoundError('Unlabelled VisDrone image '+member)
                # Native pixels already unpacked under dataset_root are primary.
                # Validate their bytes against the original labelled archive.
                direct=root/'visdrone/images'/('test' if split=='test-dev' else split)
                destination=direct if (direct/Path(member).name).is_file() else work/'images/visdrone'/split
                file=_member_image(z,member,destination,read_only=read_only)
                with Image.open(file) as im:w,h=im.size
                iid=len(images)+1;regions=[]
                for line in z.read(anns[stem]).decode('utf-8-sig').splitlines():
                    if not line.strip():continue
                    fields=[float(x) for x in line.strip().rstrip(',').split(',')]
                    if len(fields)<8:raise ValueError('Malformed native VisDrone annotation')
                    x,y,bw,bh,score,cat=fields[:6];cat=int(cat)
                    if bw<=0 or bh<=0:
                        exceptions.append({'split':split,'image':stem,'raw_fields':fields,'action':'exclude_native_nonpositive_area_box'})
                        continue
                    if cat==0 or cat==11 or score==0:regions.append([x,y,bw,bh]);continue
                    if not 1<=cat<=10:raise ValueError('Unknown native VisDrone category')
                    annotations.append({'id':len(annotations)+1,'image_id':iid,'category_id':cat,'bbox':[x,y,bw,bh],'area':bw*bh,'iscrowd':0})
                images.append({'id':iid,'file_name':str(file),'width':w,'height':h,'native_split':split,
                    'group_id':'visdrone_seq:'+stem.split('_')[0],'ignore_regions':regions})
    return {'images':images,'annotations':annotations,'categories':categories(names),'origin':origins,'geometry_exceptions':exceptions}


def aitod_parent(filename):
    stem=Path(filename).stem;base=stem.split('__')[0]
    # Video-derived tiles share a sequence across AI-TOD and native VisDrone.
    if re.match(r'^\d{7}_\d+_d_',base):return 'visdrone_seq:'+base.split('_')[0]
    return 'aitod_parent:'+base


def native_aitod(root,work,*,read_only=False):
    official=root/'aitod/source_official/annotations_v1.zip'
    if official.is_file():
        images=[];annotations=[];cats=None
        with zipfile.ZipFile(official) as labels:
            for split in ['train','val','test']:
                member=f'annotations/aitod_{split}_v1.json'
                ds=json.loads(labels.read(member));mapping={}
                if cats is not None and ds['categories']!=cats:raise ValueError('AI-TOD category schema changed')
                cats=ds['categories']
                for im in sorted(ds['images'],key=lambda r:r['id']):
                    fn=Path(im['file_name']).name;p=root/'aitod/images'/split/fn
                    if not p.is_file():raise FileNotFoundError('Missing original AI-TOD image: '+str(p))
                    iid=len(images)+1;mapping[im['id']]=iid
                    images.append({**im,'id':iid,'file_name':str(p),'native_split':split,'ignore_regions':[],
                        'group_id':aitod_parent(fn),'parent_group_scope':'filename_parent_conservative_not_geographic_proof'})
                for a in ds['annotations']:
                    annotations.append({k:v for k,v in {**a,'id':len(annotations)+1,'image_id':mapping[a['image_id']]}.items() if k!='segmentation'})
        if len(images)!=28036 or len(annotations)!=700621:raise ValueError('Incomplete native AI-TOD v1 release')
        return {'images':images,'annotations':annotations,'categories':cats,'origin':{'file':str(official),'sha256':sha(official),'annotation_version':'v1'}}
    candidates=sorted((root/'aitod').rglob('AI-TOD.zip'))
    if len(candidates)!=1:raise ValueError('Expected exactly one native AI-TOD archive')
    archive=candidates[0];images=[];annotations=[];cats=None
    with zipfile.ZipFile(archive) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read('AI-TOD/annotations.zip'))) as labels:
            for split in ['train','val','test']:
                ds=json.loads(labels.read(f'annotations/aitod_{split}_v1.json'))
                if cats is not None and ds['categories']!=cats:raise ValueError('AI-TOD category schema changed')
                cats=ds['categories'];mapping={}
                # Native image bundles are materialized once; external YOLO views are not used.
                bundle=work/'sources/aitod'/f'{split}.zip'
                if read_only and not bundle.is_file():raise FileNotFoundError('Missing read-only AI-TOD image bundle: '+str(bundle))
                if not read_only:bundle.parent.mkdir(parents=True,exist_ok=True)
                if not bundle.exists():
                    import shutil
                    with outer.open(f'AI-TOD/{split}.zip') as src,bundle.open('wb') as dst:shutil.copyfileobj(src,dst)
                with zipfile.ZipFile(bundle) as z:
                    lookup={Path(n).name:n for n in z.namelist() if n.lower().endswith(('.png','.jpg'))}
                    for im in sorted(ds['images'],key=lambda r:r['id']):
                        fn=Path(im['file_name']).name;iid=len(images)+1;mapping[im['id']]=iid
                        p=_member_image(z,lookup[fn],work/'images/aitod'/split,read_only=read_only)
                        images.append({**im,'id':iid,'file_name':str(p),'native_split':split,'ignore_regions':[],
                                       'group_id':aitod_parent(fn),'parent_group_scope':'filename_parent_conservative_not_geographic_proof'})
                for a in ds['annotations']:
                    annotations.append({k:v for k,v in {**a,'id':len(annotations)+1,'image_id':mapping[a['image_id']]}.items() if k!='segmentation'})
    return {'images':images,'annotations':annotations,'categories':cats,'origin':{'file':str(archive),'sha256':sha(archive)}}


def native_exdark(root):
    from PIL import Image
    from .datasets import EXDARK_TO_COCO
    p=root/'ExDark/source_official/groundtruth.zip'
    if not p.exists():raise FileNotFoundError('Official ExDark groundtruth.zip missing; metadata.csv alone is not independently verified native labels')
    images=[];annotations=[];missing=[];label_count=0
    with zipfile.ZipFile(p) as z:
        for member in sorted(n for n in z.namelist() if n.endswith('.txt')):
            if '__MACOSX/' in member:continue
            label_count+=1
            fn=Path(member).name[:-4];file=root/'ExDark/ExDark'/fn
            if not file.exists():missing.append(fn);continue
            with Image.open(file) as im:w,h=im.size
            iid=len(images)+1
            images.append({'id':iid,'file_name':str(file),'width':w,'height':h,'group_id':'exdark_image:'+fn,'ignore_regions':[]})
            for line in z.read(member).decode('utf-8-sig').splitlines():
                fields=line.split()
                if not fields or fields[0].startswith('%'):continue
                if fields[0] not in EXDARK_TO_COCO:raise ValueError('Unknown ExDark raw class: '+fields[0])
                x,y,bw,bh=map(float,fields[1:5])
                annotations.append({'id':len(annotations)+1,'image_id':iid,'category_id':EXDARK_TO_COCO[fields[0]],
                                    'bbox':[x,y,bw,bh],'area':bw*bh,'iscrowd':0})
    if label_count!=7363 or missing:raise ValueError('Incomplete official ExDark data: '+str({'labels':label_count,'missing_images':missing}))
    return {'images':images,'annotations':annotations,'categories':[{'id':v,'name':k} for k,v in EXDARK_TO_COCO.items()],
            'origin':{'file':str(p),'sha256':sha(p),'coordinate_convention':'native_ltwh'},
            'missing_raw_images':missing,'official_label_files':label_count}


def native_voc(root):
    # Standalone native XML parser: no exclusions, aliases or historical manifests.
    from .datasets import VOC_TO_COCO
    base=root/'VOC2007/VOCdevkit/VOC2007';images=[];annotations=[];origins=[]
    for xp in sorted((base/'Annotations').glob('*.xml')):
        obj=ET.parse(xp).getroot();file=base/'JPEGImages'/obj.findtext('filename');iid=len(images)+1
        images.append({'id':iid,'file_name':str(file),'width':int(obj.findtext('size/width')),'height':int(obj.findtext('size/height')),
                       'group_id':'voc_image:'+file.stem,'ignore_regions':[]})
        origins.append([xp.name,sha(xp)])
        for a in obj.findall('object'):
            cid=VOC_TO_COCO[a.findtext('name')];b=a.find('bndbox');x,y,x2,y2=[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']]
            if x2<x or y2<y:raise ValueError('Invalid VOC box')
            bw,bh=x2-x+1,y2-y+1
            annotations.append({'id':len(annotations)+1,'image_id':iid,'category_id':cid,'bbox':[x-1,y-1,bw,bh],
                                'area':bw*bh,'iscrowd':0,'paper1_ignore':int(a.findtext('difficult','0'))})
    if not images:raise FileNotFoundError('Native VOC XML unavailable')
    return {'images':images,'annotations':annotations,'categories':[{'id':v,'name':k} for k,v in VOC_TO_COCO.items()],'origin':origins}


def native_uavdt(root,work,*,read_only=False):
    from PIL import Image
    raw=root/'UAVDT/source_official_motd/UAV-benchmark-MOTD_v1.0/GT'
    records=defaultdict(list);ignored=defaultdict(list);origins=[]
    for p in sorted(raw.glob('*_gt_whole.txt')):
        seq=p.name.removesuffix('_gt_whole.txt');origins.append([p.name,sha(p)])
        for line in p.read_text().splitlines():
            f=list(map(float,line.split(',')))
            if len(f)!=9:raise ValueError('Malformed official UAVDT GT')
            records[(seq,int(f[0]))].append(f)
    for p in sorted(raw.glob('*_gt_ignore.txt')):
        seq=p.name.removesuffix('_gt_ignore.txt');origins.append([p.name,sha(p)])
        for line in p.read_text().splitlines():
            f=list(map(float,line.split(',')));ignored[(seq,int(f[0]))].append(f[2:6])
    if not origins:raise FileNotFoundError('Native UAVDT whole GT unavailable')
    images=[];annotations=[];seen=set()
    direct=sorted((root/'UAVDT/images').glob('*/*.jpg'))
    def frames():
        if direct:
            for p in direct:
                m=re.fullmatch(r'(M\d+)_img(\d+)',p.stem)
                if not m:raise ValueError('Unexpected native UAVDT frame name: '+str(p))
                yield m[1],int(m[2]),p
        else:
            with zipfile.ZipFile(root/'UAVDT/data/UAV-benchmark-M.zip') as z:
                for member in sorted(n for n in z.namelist() if n.endswith('.jpg')):
                    seq=Path(member).parent.name;frame=int(Path(member).stem.removeprefix('img'))
                    yield seq,frame,_member_image(z,member,work/'images/uavdt'/seq,read_only=read_only)
    for seq,frame,p in frames():
            if (seq,frame) in seen:raise ValueError('Duplicate native UAVDT frame')
            seen.add((seq,frame))
            with Image.open(p) as im:w,h=im.size
            iid=len(images)+1
            images.append({'id':iid,'file_name':str(p),'width':w,'height':h,'group_id':'uavdt_seq:'+seq,'ignore_regions':ignored[(seq,frame)]})
            for f in records.get((seq,frame),[]):
                x,y,bw,bh=f[2:6];cat=int(f[8])
                if cat not in {1,2,3}:raise ValueError('Unknown UAVDT native category')
                annotations.append({'id':len(annotations)+1,'image_id':iid,'category_id':cat,'bbox':[x,y,bw,bh],'area':bw*bh,'iscrowd':0})
    if set(records)-seen:raise ValueError('UAVDT labelled frames missing from original image directory')
    if len(images)!=40735:raise ValueError('Incomplete native UAVDT frame set: '+str(len(images)))
    return {'images':images,'annotations':annotations,'categories':categories(['car','truck','bus']),'origin':origins}
