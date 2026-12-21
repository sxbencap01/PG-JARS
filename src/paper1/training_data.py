"""Ignore-aware, multi-process training data index & Ultralytics exporter (TrainCore/TrainDev only)."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import shutil
import sqlite3
import numpy as np
from PIL import Image
from .io import read,sha,write_json,writable


def mask_ignore_pixels(rgb_array,ignore_boxes,valid_boxes,fill_value=114):
    """Fill non-overlapping ignore/crowd pixels with neutral gray while preserving valid GT pixels."""
    if not ignore_boxes:
        return rgb_array
    out=rgb_array.copy()
    h,w=out.shape[:2]
    mask=np.zeros((h,w),dtype=bool)
    for bx in ignore_boxes:
        x1,y1,x2,y2=int(np.floor(max(0.,bx[0]))),int(np.floor(max(0.,bx[1]))),int(np.ceil(min(w,bx[2]))),int(np.ceil(min(h,bx[3])))
        if x2>x1 and y2>y1:
            mask[y1:y2,x1:x2]=True
    for vb in valid_boxes:
        x1,y1,x2,y2=int(np.floor(max(0.,vb[0]))),int(np.floor(max(0.,vb[1]))),int(np.ceil(min(w,vb[2]))),int(np.ceil(min(h,vb[3])))
        if x2>x1 and y2>y1:
            mask[y1:y2,x1:x2]=False
    if mask.any():
        out[mask]=fill_value
    return out


def _verify_image_sha(args):
    file_path,expected_sha=args
    p=Path(file_path);stat=p.stat()
    if sha(p)!=expected_sha:
        raise RuntimeError('Raw training image changed: '+str(p))
    return stat.st_size,stat.st_mtime_ns


def _export_ultralytics_one(task):
    src_str,dst_img_str,dst_lbl_str,w,h,valid_boxes,ig_boxes,mask_ignore=task
    src=Path(src_str);dst_img=Path(dst_img_str);dst_lbl=Path(dst_lbl_str)
    staging=dst_img.parents[2]/'_export_writing'/dst_img.parent.name
    staging.mkdir(parents=True,exist_ok=True)
    if not dst_img.exists():
        temporary_image=staging/dst_img.name
        if mask_ignore and ig_boxes:
            with Image.open(src) as pil:
                arr=np.asarray(pil.convert('RGB'))
            masked=mask_ignore_pixels(arr,ig_boxes,[b[:4] for b in valid_boxes])
            Image.fromarray(masked).save(temporary_image,quality=92)
        else:
            # A hardlink would allow downstream JPEG repair to mutate the
            # protected original. The derived training view owns its bytes.
            shutil.copy2(src,temporary_image)
        os.replace(temporary_image,dst_img)
    if not dst_lbl.exists():
        lines=[]
        for x1,y1,x2,y2,cidx in valid_boxes:
            cx=((x1+x2)*0.5)/w;cy=((y1+y2)*0.5)/h;bw=(x2-x1)/w;bh=(y2-y1)/h
            if bw>1e-6 and bh>1e-6:
                lines.append(f'{cidx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
        temporary_label=staging/dst_lbl.name
        temporary_label.write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
        os.replace(temporary_label,dst_lbl)
    return 1


def select_group_subset(images,max_images=None,seed=20261127):
    """Deterministically select up to max_images preserving whole group_id clusters."""
    ordered=sorted(images,key=lambda x:int(x['id']))
    if max_images is None or int(max_images)<=0 or len(ordered)<=int(max_images):
        return ordered
    cap=int(max_images)
    groups={}
    for im in ordered:
        gid=str(im.get('group_id',im['id']))
        groups.setdefault(gid,[]).append(im)
    gids=sorted(groups.keys())
    rng=np.random.default_rng(int(seed))
    perm=rng.permutation(len(gids))
    chosen=[]
    for idx in perm:
        grp=groups[gids[int(idx)]]
        if len(chosen)+len(grp)<=cap or not chosen:
            chosen.extend(grp)
        if len(chosen)>=cap:
            break
    chosen=chosen[:cap]
    return sorted(chosen,key=lambda x:int(x['id']))


def build_index(metadata,path,role,num_classes,*,workers=16,max_images=None,subset_seed=20261127):
    if role not in {'TrainCore','TrainDev'}:
        raise ValueError('Training loader cannot open Source, Cal or Eval')
    metadata=Path(metadata);path=writable(path);header=path.with_suffix('.identity.json')
    key={'metadata_sha256':sha(metadata),'role':role,'num_classes':int(num_classes),
         'schema':'ignore_aware_v2'}
    if max_images is not None:
        key['max_images']=int(max_images);key['subset_seed']=int(subset_seed)
    if path.exists() and header.exists():
        record=read(header)
        if record['identity']==key and sha(path)==record['index_sha256']:
            return record
        raise RuntimeError('Training index changed')
    ds=read(metadata)
    if ds.get('raw_rebuild_role')!=role:
        raise ValueError('Training metadata role mismatch')
    selected_ims=select_group_subset(ds['images'],max_images=max_images,seed=subset_seed)
    selected_ids={im['id'] for im in selected_ims}
    by_image={im['id']:[] for im in selected_ims}
    ignore_by_image={im['id']:[] for im in selected_ims}
    sizes={im['id']:(int(im['width']),int(im['height'])) for im in selected_ims}
    clipped=0;removed=0;ignored_boxes=0
    for im in selected_ims:
        w,h=sizes[im['id']]
        for reg in im.get('ignore_regions',[]) or []:
            x,y,bw,bh=map(float,reg)
            box=[max(0.,x),max(0.,y),min(float(w),x+bw),min(float(h),y+bh)]
            if box[2]>box[0] and box[3]>box[1]:
                ignore_by_image[im['id']].append(box);ignored_boxes+=1
    for a in ds['annotations']:
        if a['image_id'] not in selected_ids:
            continue
        w,h=sizes[a['image_id']];x,y,bw,bh=map(float,a['bbox'])
        box=[max(0.,x),max(0.,y),min(float(w),x+bw),min(float(h),y+bh)]
        if a.get('iscrowd',0) or a.get('paper1_ignore',0):
            if box[2]>box[0] and box[3]>box[1]:
                ignore_by_image[a['image_id']].append(box);ignored_boxes+=1
            continue
        cat=int(a['category_id'])
        if not 0<cat<int(num_classes):
            raise ValueError('Training category outside declared model head')
        clipped+=box!=[x,y,x+bw,y+bh]
        if box[2]<=box[0] or box[3]<=box[1]:
            removed+=1;continue
        by_image[a['image_id']].append([*box,cat])
    ordered_ims=selected_ims
    max_w=min(int(workers),max(1,os.cpu_count() or 4),max(1,len(ordered_ims)))
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        stats=list(pool.map(_verify_image_sha,((im['file_name'],im['content_sha256']) for im in ordered_ims)))
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.building.sqlite')
    if tmp.exists():tmp.unlink()
    con=sqlite3.connect(tmp)
    con.execute('CREATE TABLE images(idx INTEGER PRIMARY KEY,image_id INTEGER,path TEXT,width INTEGER,height INTEGER,boxes TEXT,ignore_boxes TEXT,bytes INTEGER,mtime_ns INTEGER,gt_count INTEGER)')
    rows_to_insert=[]
    for i,(im,(nbytes,mtime)) in enumerate(zip(ordered_ims,stats)):
        boxes=by_image[im['id']];ig=ignore_by_image[im['id']]
        rows_to_insert.append((i,im['id'],str(Path(im['file_name'])),im['width'],im['height'],json.dumps(boxes),json.dumps(ig),nbytes,mtime,len(boxes)))
    con.executemany('INSERT INTO images VALUES(?,?,?,?,?,?,?,?,?,?)',rows_to_insert)
    con.commit();con.close();os.replace(tmp,path)
    if not rows_to_insert:raise ValueError('Empty training/development dataset')
    record={'identity':key,'index_sha256':sha(path),'images':len(rows_to_insert),'clipped_boxes':clipped,
            'zero_area_after_clip_removed':removed,'ignore_boxes_recorded':ignored_boxes}
    write_json(header,record);return record


def export_ultralytics_dataset(train_json,dev_json,dest_dir,category_ids,*,workers=16,max_train_images=None,max_dev_images=None,subset_seed=20261127):
    """Multi-process ignore-masked TrainCore and raw TrainDev exporter (never Source/Cal/Eval)."""
    train_json=Path(train_json);dev_json=Path(dev_json);dest=writable(dest_dir)
    if train_json.name!='TrainCore.json.gz' or dev_json.name!='TrainDev.json.gz':
        raise ValueError('Ultralytics export permits only TrainCore and TrainDev')
    key={'train_sha':sha(train_json),'dev_sha':sha(dev_json),'category_ids':list(map(int,category_ids)),
         'schema':'ultralytics_ignore_aware_v2'}
    if max_train_images is not None:
        key['max_train_images']=int(max_train_images);key['subset_seed']=int(subset_seed)
    if max_dev_images is not None:
        key['max_dev_images']=int(max_dev_images);key['subset_seed']=int(subset_seed)
    header=dest/'EXPORT.identity.json';yaml_path=dest/'dataset.yaml'
    if header.exists() and yaml_path.exists():
        old=read(header)
        if old.get('identity')==key and sha(yaml_path)==old.get('yaml_sha'):
            files=old.get('export_file_sha256',{})
            actual={str(p.relative_to(dest)).replace('\\','/') for directory in ['images','labels']
                    for p in (dest/directory).rglob('*') if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.txt'}}
            if not files or actual!=set(files) or any(not (dest/name).is_file() or sha(dest/name)!=digest for name,digest in files.items()):
                raise RuntimeError('Exported training image/label content changed')
            return yaml_path
        raise RuntimeError('Export identity changed; use a new directory, existing training data are never deleted')
    pending=dest/'EXPORT.pending.json'
    if pending.exists() and read(pending)!=key:raise RuntimeError('Partial export belongs to a different data identity')
    if not pending.exists() and ((dest/'images').exists() or (dest/'labels').exists()):
        raise RuntimeError('Unidentified export directory; refusing to reuse or delete its files')
    write_json(pending,key)
    cat_to_idx={int(c):i for i,c in enumerate(category_ids)}
    cat_names={}
    for split,meta_path,mask_ignore,max_ims in [('train',train_json,True,max_train_images),('val',dev_json,False,max_dev_images)]:
        ds=read(meta_path)
        expected='TrainCore' if split=='train' else 'TrainDev'
        if ds.get('raw_rebuild_role')!=expected:
            raise ValueError('Ultralytics metadata role mismatch')
        for cat in ds['categories']:
            if int(cat['id']) in cat_to_idx:
                cat_names[cat_to_idx[int(cat['id'])]]=cat['name']
        img_out=dest/'images'/split;lbl_out=dest/'labels'/split
        img_out.mkdir(parents=True,exist_ok=True);lbl_out.mkdir(parents=True,exist_ok=True)
        selected_ims=select_group_subset(ds['images'],max_images=max_ims,seed=subset_seed)
        if any(not im.get('content_sha256') for im in selected_ims):raise RuntimeError('Missing raw image content identity in training export')
        with ThreadPoolExecutor(max_workers=max(1,min(int(workers),8))) as pool:
            list(pool.map(_verify_image_sha,[(im['file_name'],im['content_sha256']) for im in selected_ims]))
        selected_ids={im['id'] for im in selected_ims}
        by_img={im['id']:[] for im in selected_ims}
        ig_img={im['id']:[] for im in selected_ims}
        sizes={im['id']:(int(im['width']),int(im['height'])) for im in selected_ims}
        for im in selected_ims:
            w,h=sizes[im['id']]
            for reg in im.get('ignore_regions',[]) or []:
                x,y,bw,bh=map(float,reg)
                box=[max(0.,x),max(0.,y),min(float(w),x+bw),min(float(h),y+bh)]
                if box[2]>box[0] and box[3]>box[1]:ig_img[im['id']].append(box)
        for a in ds['annotations']:
            if a['image_id'] not in selected_ids:
                continue
            w,h=sizes[a['image_id']];x,y,bw,bh=map(float,a['bbox'])
            box=[max(0.,x),max(0.,y),min(float(w),x+bw),min(float(h),y+bh)]
            if a.get('iscrowd',0) or a.get('paper1_ignore',0):
                if box[2]>box[0] and box[3]>box[1]:ig_img[a['image_id']].append(box)
                continue
            cid=int(a['category_id'])
            if cid not in cat_to_idx or box[2]<=box[0] or box[3]<=box[1]:continue
            by_img[a['image_id']].append([*box,cat_to_idx[cid]])
        tasks=[]
        for im in selected_ims:
            src=Path(im['file_name']);w,h=sizes[im['id']];stem=f'img_{int(im["id"]):08d}'
            ext=src.suffix.lower() if src.suffix.lower() in {'.jpg','.jpeg','.png'} else '.jpg'
            dst_img=img_out/(stem+ext);dst_lbl=lbl_out/(stem+'.txt')
            if dst_img.exists() and dst_lbl.exists():
                continue
            tasks.append((str(src),str(dst_img),str(dst_lbl),w,h,by_img[im['id']],ig_img[im['id']],mask_ignore))
        if tasks:
            if len(tasks)>=16 and mask_ignore:
                nproc=min(int(workers),max(1,(os.cpu_count() or 8)-2),len(tasks))
                with ProcessPoolExecutor(max_workers=nproc) as pool:
                    for _ in pool.map(_export_ultralytics_one,tasks,chunksize=8):
                        pass
            else:
                nthreads=min(int(workers),max(1,os.cpu_count() or 8),len(tasks))
                with ThreadPoolExecutor(max_workers=nthreads) as pool:
                    for _ in pool.map(_export_ultralytics_one,tasks):
                        pass
    names_block='\n'.join(f'  {i}: {json.dumps(cat_names.get(i,str(category_ids[i])))}' for i in range(len(category_ids)))
    yaml_text=f'path: {dest.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names_block}\n'
    yaml_path.write_text(yaml_text,encoding='utf-8')
    files={str(p.relative_to(dest)).replace('\\','/'):sha(p) for directory in ['images','labels']
           for p in (dest/directory).rglob('*') if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.txt'}}
    write_json(header,{'identity':key,'yaml_sha':sha(yaml_path),'export_file_sha256':files})
    pending.unlink(missing_ok=True)
    return yaml_path


class DetectionDataset:
    def __init__(self,index,*,seed,training):
        self.index=str(index);self.seed=seed;self.training=training;self.connection=None
        with sqlite3.connect(self.index) as c:self.length=c.execute('SELECT COUNT(*) FROM images').fetchone()[0]
    def __len__(self):return self.length
    def __getstate__(self):return {**self.__dict__,'connection':None}
    def __getitem__(self,item):
        import torch
        from torchvision.transforms.functional import to_tensor
        epoch,idx=item if isinstance(item,tuple) else (0,item)
        if self.connection is None:
            self.connection=sqlite3.connect('file:'+Path(self.index).as_posix()+'?mode=ro',uri=True)
        row=self.connection.execute('SELECT image_id,path,width,height,boxes,ignore_boxes,bytes,mtime_ns FROM images WHERE idx=?',(int(idx),)).fetchone()
        iid,file,w,h,encoded,encoded_ig,nbytes,mtime=row;stat=Path(file).stat()
        if stat.st_size!=nbytes or stat.st_mtime_ns!=mtime:
            raise RuntimeError('Training image changed after index verification: '+file)
        raw=json.loads(encoded);ig_raw=json.loads(encoded_ig)
        with Image.open(file) as image:
            if image.size!=(w,h):raise RuntimeError('Training image geometry changed')
            rgb=np.asarray(image.convert('RGB'))
        if self.training and ig_raw:
            rgb=mask_ignore_pixels(rgb,ig_raw,[r[:4] for r in raw])
        tensor=torch.from_numpy(np.array(rgb,copy=True,order='C')).permute(2,0,1).float().div_(255.0)
        boxes=torch.tensor([r[:4] for r in raw],dtype=torch.float32).reshape(-1,4)
        labels=torch.tensor([int(r[4]) for r in raw],dtype=torch.int64)
        digest=hashlib.blake2b(f'{self.seed}:{epoch}:{idx}'.encode(),digest_size=8).digest()
        if self.training and int.from_bytes(digest,'little')<2**63:
            tensor=tensor.flip(-1)
            if len(boxes):boxes[:,[0,2]]=w-boxes[:,[2,0]]
        if self.training:
            jit=hashlib.blake2b(f'{self.seed}:jit:{epoch}:{idx}'.encode(),digest_size=8).digest()
            u=int.from_bytes(jit,'little')/float(2**64)
            gain=0.85+0.30*u
            tensor=(tensor*gain).clamp(0.0,1.0)
        target={'boxes':boxes,'labels':labels,'image_id':torch.tensor([iid]),
                'area':(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]),
                'iscrowd':torch.zeros(len(boxes),dtype=torch.int64)}
        return tensor,target


class EpochSampler:
    def __init__(self,length,seed):self.length=length;self.seed=seed;self.epoch=0;self.cursor=0
    def __iter__(self):
        import torch
        g=torch.Generator().manual_seed(self.seed+1009*self.epoch)
        order=torch.randperm(self.length,generator=g).tolist()
        return iter((self.epoch,i) for i in order[self.cursor:])
    def __len__(self):return self.length-self.cursor


def collate(batch):return tuple(zip(*batch))


def initialize_worker(worker_id):
    import torch
    torch.set_num_threads(2)
