"""Content and role-overlap audits; unknown is never represented as zero."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from .io import ROOT, read, write_json, write_csv, sha, identity
from .datasets import image_path

def _triage_near_duplicate(left_path,right_path,thumb_cache):
    """Automated RGB64 MAE/correlation/texture screen for dHash<=3 candidates."""
    for p in (left_path,right_path):
        if p not in thumb_cache:
            with Image.open(p) as pil:
                arr=np.asarray(pil.convert('RGB').resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)/255.0
            thumb_cache[p]=(arr,float(arr.std()))
    a,sa=thumb_cache[left_path];b,sb=thumb_cache[right_path]
    mae=float(np.abs(a-b).mean())
    va=a.ravel()-float(a.mean());vb=b.ravel()-float(b.mean())
    denom=float(np.linalg.norm(va)*np.linalg.norm(vb))
    corr=float((va@vb)/denom) if denom>1e-12 else 0.0
    low_texture=min(sa,sb)<0.05
    if mae<0.02 and corr>0.98 and not low_texture:
        verdict='likely_true_near_duplicate'
    elif low_texture and mae<0.05:
        verdict='low_texture_uniform_background_collision'
    elif mae<0.05 and corr>0.95:
        verdict='possible_overlap_requires_visual_spotcheck'
    else:
        verdict='false_positive_dhash_collision'
    return {'left_std':round(sa,4),'right_std':round(sb,4),'rgb64_mae':round(mae,4),'rgb64_corr':round(corr,4),'automated_triage':verdict}

def audit_images(run,paths):
    """Hash image contents once, then bind inference to the frozen manifest."""
    file_cache={};thumb_cache={};manifest={};records=[];near_records=[];within_role=[]
    for folder in sorted((run/'datasets').iterdir()):
        if folder.name=='historical':continue
        role_hashes={};image_sets={};group_sets={}
        for role in ['Source','Cal','Eval']:
            ds=read(folder/(role+'.json.gz'));rows=[]
            for im in sorted(ds['images'],key=lambda x:x['id']):
                p=image_path(paths,im).resolve();stat=p.stat();finger=(str(p),stat.st_size,stat.st_mtime_ns)
                if finger not in file_cache:
                    with Image.open(p) as pil:
                        actual_size=pil.size;gray=np.asarray(pil.convert('L').resize((9,8)),dtype=np.int16)
                    bits=(gray[:,1:]>gray[:,:-1]).ravel();perceptual=int(''.join('1' if b else '0' for b in bits),2)
                    file_cache[finger]=(sha(p),perceptual,actual_size)
                digest,perceptual,actual_size=file_cache[finger]
                if im.get('content_sha256') and digest!=im['content_sha256']:raise RuntimeError('Image changed since native bank reconstruction: '+str(p))
                if actual_size!=(int(im['width']),int(im['height'])):raise RuntimeError(f'Image/annotation dimensions disagree: {p}: {actual_size} versus {(im["width"],im["height"])}')
                rows.append({'id':im['id'],'file':str(p),'sha256':digest,'bytes':stat.st_size,'dhash64':f'{perceptual:016x}'})
            role_hashes[role]=identity(rows);image_sets[role]={x['sha256'] for x in rows};group_sets[role]={str(im['group_id']) for im in ds['images']}
            by_digest=defaultdict(list)
            for row in rows:by_digest[row['sha256']].append(row)
            image_groups={int(im['id']):str(im['group_id']) for im in ds['images']}
            for digest,duplicates in by_digest.items():
                if len(duplicates)>1:
                    duplicate_groups={image_groups[int(r['id'])] for r in duplicates}
                    record={'case':folder.name,'role':role,'sha256':digest,'count':len(duplicates),'distinct_sampling_groups':len(duplicate_groups),
                        'files':' | '.join(r['file'] for r in duplicates),'status':'retained_records_in_one_sampling_cluster; no_independent_replication_claim'}
                    within_role.append(record)
                    if len(duplicate_groups)>1:
                        write_csv(run/'tables/WITHIN_ROLE_DUPLICATES.csv',within_role)
                        raise RuntimeError(f'Identical images assigned to distinct sampling clusters in {folder.name}/{role}; consolidate metadata-only group aliases and start a new run-id')
            target=run/'integrity'/folder.name/(role+'.json')
            if target.exists() and read(target)!=rows:raise RuntimeError('Image contents changed after identity was recorded')
            write_json(target,rows)
            # Hamming <=3 implies at least one of four 16-bit chunks matches.
            if role=='Source':source_rows=rows
            if role=='Cal':cal_rows=rows
            if role in {'Cal','Eval'}:
                left_roles=[('Source',source_rows)]+([('Cal',cal_rows)] if role=='Eval' else [])
                for left_name,left_rows in left_roles:
                    buckets=defaultdict(set)
                    for j,r in enumerate(left_rows):
                        h=int(r['dhash64'],16)
                        for part in range(4):buckets[part,(h>>(16*part))&65535].add(j)
                    for rr in rows:
                        h=int(rr['dhash64'],16);candidates=set()
                        for part in range(4):candidates.update(buckets.get((part,(h>>(16*part))&65535),()))
                        for j in sorted(candidates):
                            ll=left_rows[j];distance=bin(int(ll['dhash64'],16)^h).count('1')
                            if distance<=3:
                                triage=_triage_near_duplicate(ll['file'],rr['file'],thumb_cache)
                                near_records.append({'case':folder.name,'roles':left_name+' / '+role,'left':ll['file'],'right':rr['file'],
                                    'dhash_Hamming':distance,'byte_identical':ll['sha256']==rr['sha256'],**triage,
                                    'review_status':'triaged_auto_screen_requires_manual_confirmation' if triage['automated_triage'] in {'likely_true_near_duplicate','possible_overlap_requires_visual_spotcheck'} else 'triaged_auto_screen_nonduplicate'})
        for a,b in [('Source','Cal'),('Source','Eval'),('Cal','Eval')]:
            overlap=len(image_sets[a]&image_sets[b]);groups=len(group_sets[a]&group_sets[b]);records.append({'case':folder.name,'roles':a+' / '+b,'duplicate_bytes':overlap,'shared_groups':groups})
            if overlap or groups:raise RuntimeError(f'Role leakage: {folder.name} {a}/{b}, bytes={overlap}, groups={groups}')
        manifest[folder.name]=role_hashes
    write_csv(run/'tables/ROLE_OVERLAP.csv',records)
    write_csv(run/'tables/WITHIN_ROLE_DUPLICATES.csv',within_role,fields=['case','role','sha256','count','distinct_sampling_groups','files','status'])
    write_csv(run/'tables/NEAR_DUPLICATE_REVIEW.csv',near_records,fields=['case','roles','left','right','dhash_Hamming','byte_identical','left_std','right_std','rgb64_mae','rgb64_corr','automated_triage','review_status'])
    write_json(run/'integrity/IMAGE_MANIFEST.json',manifest)
    triage_counts=defaultdict(int)
    for r in near_records:triage_counts[r['case']+' | '+r['automated_triage']]+=1
    flagged=sum(1 for r in near_records if r['automated_triage'] in {'likely_true_near_duplicate','possible_overlap_requires_visual_spotcheck'})
    # This check covers evaluation role corpora, not every pretraining source.
    write_json(run/'integrity/SCOPE.json',{'verified':'Source/Cal/Eval byte SHA and operational group isolation','near_duplicate_candidates':len(near_records),
        'near_duplicate_flagged_for_manual_check':flagged,'near_duplicate_triage_counts':dict(sorted(triage_counts.items())),
        'near_duplicate_review_complete':flagged==0,'not_proven':'all upstream pretraining corpora; independent physical rides from filename prefixes',
        'quality_gate':'Review flagged likely/possible near-duplicate pairs before making external-independence claims; candidates are not silently removed.'})
    audit_training_content(run)
    return manifest

def audit_training_content(run):
    path=Path(run)/'training/KNOWN_IMAGES.json'
    if not path.exists():return
    banks=read(path)['banks'];known={};hash_cache={};records=[]
    for bank,images in banks.items():
        known[bank]=set()
        for im in images:
            p=Path(im['file']).resolve()
            if not p.is_file():raise FileNotFoundError('Declared training image missing: '+str(p))
            if str(p) not in hash_cache:hash_cache[str(p)]=sha(p)
            known[bank].add(hash_cache[str(p)])
    manifests=read(Path(run)/'PREPARED.json')['cases']
    # Case manifests explicitly declare their bank; never infer it from filenames.
    for case in manifests:
        name=case['case'];bank=case['bank']
        for role in ['Source','Cal','Eval']:
            rows=read(Path(run)/'integrity'/name/(role+'.json'))
            overlap=len({r['sha256'] for r in rows}&known[bank]) if bank in known else None
            records.append({'case':name,'role':role,'bank':bank,'training_byte_overlap':overlap,
                            'scope':'declared_local_corpus_only' if bank in known else 'upstream_training_unknown'})
    write_csv(Path(run)/'tables/TRAIN_IMAGE_OVERLAP.csv',records)
    if any(r['training_byte_overlap'] for r in records):raise RuntimeError('Training/evaluation image byte overlap detected')

def verify_image_manifest(run,case,role):
    rows=read(run/'integrity'/case/(role+'.json'))
    for row in rows:
        p=Path(row['file'])
        if not p.is_file() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise RuntimeError(f'Image changed after integrity freeze: {p}')

def static_independence():
    import ast
    issues=[]
    for p in (ROOT/'src').rglob('*.py'):
        txt=p.read_text(encoding='utf-8');tree=ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.module and node.module.split('.')[0] in {'v13','e9_suite','paper1_validation_suite'}:issues.append(str(p))
            if isinstance(node,ast.Import):
                issues.extend(str(p) for x in node.names if x.name.split('.')[0] in {'v13','e9_suite','paper1_validation_suite'})
        if any(isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='sys' and n.attr=='path' for n in ast.walk(tree)):
            issues.append(str(p)+' runtime path injection')
    return {'pass':not issues,'issues':issues}

