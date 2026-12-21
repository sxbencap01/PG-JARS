"""Audit real native metadata after preparation; no predictions or training."""
from collections import Counter
from pathlib import Path
import csv
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from paper1.io import read,sha,write_json,write_csv
from paper1.bank_rebuild import settings,verify_prepared
from paper1.datasets import validate


def main():
    c=settings();base=ROOT/c['output'];record=verify_prepared(c);root=Path(c['dataset_root']).resolve()
    rows=[];checks=[]
    expected={'coco':123287,'visdrone':8629,'aitod':28036,'exdark':7363,'voc2007':9963,'uavdt':40735}
    for name,n in expected.items():
        ds=read(base/'native'/f'{name}.json.gz');validate(ds,check_files=True)
        if len(ds['images'])!=n:raise ValueError('Native corpus incomplete: '+name)
        if any(not Path(im['file_name']).resolve().is_relative_to(root) for im in ds['images']):
            raise ValueError('Original image outside declared dataset root')
        header=read(base/'native'/f'{name}.identity.json')
        if header['payload_sha256']!=sha(base/'native'/f'{name}.json.gz'):raise ValueError('Native metadata modified')
        for p,h in header['source_sha256'].items():
            if sha(p)!=h:raise ValueError('Native annotation source modified: '+p)
        by_id={im['id']:im for im in ds['images']};bounds=0
        for a in ds['annotations']:
            im=by_id[a['image_id']];x,y,w,h=a['bbox']
            if x<0 or y<0 or x+w>im['width']+.001 or y+h>im['height']+.001:bounds+=1
        rows.append({'corpus':name,'images':n,'native_GT':len(ds['annotations']),
            'crowd_GT':sum(bool(a.get('iscrowd',0)) for a in ds['annotations']),
            'difficult_ignore_GT':sum(bool(a.get('paper1_ignore',0)) for a in ds['annotations']),
            'image_ignore_regions':sum(len(im.get('ignore_regions',[])) for im in ds['images']),
            'native_boxes_crossing_image_boundary_preserved':bounds,
            'excluded_native_nonpositive_boxes':len(ds.get('geometry_exceptions',[])),
            'unresolved_missing_images':len(ds.get('missing_raw_images',[])),
            'annotation_schema_valid':True,'source_hashes_valid':True,'all_images_under_dataset_root':True})
        checks.append({'corpus':name,'official_count_matches':True,'native_identity_and_geometry_pass':True})
        del ds
    role_counts=list(csv.DictReader((base/'ROLE_COUNTS.csv').open(encoding='utf-8-sig')))
    for name,n in expected.items():
        if sum(int(r['images']) for r in role_counts if r['corpus']==name)!=n:raise ValueError('Role partition lost native images')
    acquisitions=[]
    for p in sorted(root.rglob('*.acquisition.json')):acquisitions.append(read(p))
    report={'passed':True,'corpora':rows,'total_original_images':sum(expected.values()),
        'all_native_images_accounted_for_in_roles_including_quarantine':True,
        'pixel_dimensions_and_decode_verified_in_raw_preparation':True,
        'rebuild_manifest_sha256':sha(base/'COMPLETE.json'),'downloaded_supplements':acquisitions,
        'original_annotation_boundary_crossings_preserved_not_silently_clipped':True,
        'training_executed':False,'detector_predictions_accessed':False,'old_results_used':False,
        'independence_limit':'Native sequence/parent and byte components are operational groups; geographic independence is not proven.'}
    write_json(ROOT/'audit/NATIVE_DATA_INTEGRATION.json',report)
    write_csv(ROOT/'audit/NATIVE_DATA_COUNTS.csv',rows)
    print({'passed':True,'original_images':sum(expected.values()),'corpora':rows},flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
