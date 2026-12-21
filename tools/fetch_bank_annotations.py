"""Recover missing official annotations only; never fetch weights or training logs."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import urllib.request
import urllib.parse
import zipfile
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from paper1.io import writable
from paper1.contracts import assert_local_output


def fetch(url,dest):
    dest=writable(assert_local_output(dest,ROOT))
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if not zipfile.is_zipfile(dest):raise RuntimeError('Existing download is not a zip: '+str(dest))
        return
    tmp=dest.with_suffix('.download')
    with urllib.request.urlopen(url,timeout=40) as response,tmp.open('wb') as stream:
        total=0
        while block:=response.read(1024*1024):
            stream.write(block);total+=len(block)
            if total%(32*1024*1024)==0:print(f'{dest.name}: {total//1048576} MiB',flush=True)
    if not zipfile.is_zipfile(tmp) and 'drive.google.com' in url:
        page=tmp.read_text(encoding='utf-8')
        fields=dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"',page))
        if fields.get('id')!='1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i':raise RuntimeError('Unexpected official annotation download form')
        confirmed='https://drive.usercontent.google.com/download?'+urllib.parse.urlencode(fields)
        with urllib.request.urlopen(confirmed,timeout=40) as response,tmp.open('wb') as stream:
            import shutil
            shutil.copyfileobj(response,stream)
    if not zipfile.is_zipfile(tmp):raise RuntimeError('Server did not return annotations zip: '+str(tmp))
    tmp.replace(dest)
    with dest.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    dest.with_suffix('.provenance.json').write_text(json.dumps({'url':url,'sha256':digest,
        'origin':'official_dataset_annotation_link','weights_downloaded':False},indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True,help='New workspace-local staging directory; original dataset remains read-only')
    p.add_argument('--dataset',choices=['coco','exdark'],required=True);args=p.parse_args()
    if args.dataset=='coco':
        dest=args.output_root/'COCO/source_official/annotations_trainval2017.zip'
        # Same official bucket, valid TLS hostname; do not disable certificate checks.
        fetch('https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip',dest)
    else:
        dest=args.output_root/'ExDark/source_official/groundtruth.zip'
        fetch('https://drive.google.com/uc?export=download&id=1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i',dest)
    print('Official annotation archive ready: '+str(dest),flush=True)


if __name__=='__main__':main()
