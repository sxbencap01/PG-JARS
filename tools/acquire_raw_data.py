"""Explicit, atomic supplementation of missing native data; no training or derived labels.

The dataset directory remains read-only to the experiment pipeline. Only this
acquisition utility writes new files there, and never replaces existing files.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import time
import urllib.request
import zipfile

DATASET = Path('D:/visdronedectection/dataset').resolve()
AI_TOD_REVISION = '2390ecba02f2d6c91e065909125edbfa9d6f64d0'
AI_TOD_ANNOTATION_SHA256 = '079127d2a056c7b2510ff70ea387669154cbec1cbb081ee60d90c41f63984d56'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def destination(relative):
    p = (DATASET / relative).resolve()
    if not p.is_relative_to(DATASET): raise ValueError('Acquisition destination escapes dataset root')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def record(path, source, **extra):
    payload = {'file':str(path), 'source_url':source, 'sha256':digest(path),
               'bytes':path.stat().st_size, 'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), **extra}
    p = path.with_name(path.name + '.acquisition.json')
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=True), flush=True)
    return payload


def download(url, relative, *, source_page, expected_sha256=None):
    p = destination(relative)
    if p.exists():
        if expected_sha256 and digest(p)!=expected_sha256:raise ValueError('Existing native file differs from upstream hash')
        print('REUSE ' + str(p), flush=True)
        return p
    tmp = p.with_name(p.name + '.download')
    try:
        with urllib.request.urlopen(url, timeout=90) as src, tmp.open('wb') as out:
            if 'text/html' in src.headers.get('Content-Type',''): raise ValueError('Download returned HTML, not native data')
            expected = src.headers.get('Content-Length'); total = 0; next_log = 64 * 1024**2
            while b := src.read(1024 * 1024):
                out.write(b); total += len(b)
                if total >= next_log:
                    print(f'DOWNLOAD {p.name} {total}/{expected}', flush=True); next_log += 64 * 1024**2
            if expected is not None and total != int(expected): raise IOError('Truncated download')
        if p.suffix == '.zip':
            with zipfile.ZipFile(tmp) as z:
                bad = z.testzip()
                if bad: raise ValueError('Archive CRC failure: '+bad)
        if expected_sha256 and digest(tmp)!=expected_sha256:raise ValueError('Downloaded native file differs from upstream hash')
        os.replace(tmp,p)
        record(p,url,source_page=source_page,validation='ZIP member CRC' if p.suffix=='.zip' else 'byte length')
        return p
    except Exception:
        # Leave an explicitly named incomplete download for diagnosis; never expose it as a valid archive.
        raise


class RemoteFile(io.RawIOBase):
    """Seekable public HTTP file with strictly checked byte ranges."""
    def __init__(self,url,size): self.url=url; self.size=size; self.pos=0; self.cache={}; self.block=256*1024
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if self.pos<0:raise ValueError('Negative offset')
        return self.pos
    def read(self,n=-1):
        n=min(self.size-self.pos,n if n>=0 else self.size-self.pos); parts=[]
        while n>0:
            start=(self.pos//self.block)*self.block; end=min(self.size-1,start+self.block-1)
            if start not in self.cache:
                req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(req,timeout=90) as r:
                    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                        raise IOError('Server did not honor exact public byte range')
                    b=r.read(end-start+2)
                if len(b)!=end-start+1:raise IOError('Incomplete public range')
                self.cache[start]=b
            take=min(n,end-self.pos+1);parts.append(self.cache[start][self.pos-start:self.pos-start+take]);self.pos+=take;n-=take
        return b''.join(parts)


class PartsFile(io.RawIOBase):
    def __init__(self,parts): self.parts=parts;self.size=sum(p.size for p in parts);self.pos=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,o,w=0):self.pos=o if w==0 else self.pos+o if w==1 else self.size+o;return self.pos
    def read(self,n=-1):
        n=min(self.size-self.pos,n if n>=0 else self.size-self.pos);out=[];offset=0
        for p in self.parts:
            if n<=0:break
            if self.pos>=offset+p.size:offset+=p.size;continue
            p.seek(self.pos-offset);b=p.read(min(n,p.size-p.tell()));out.append(b);self.pos+=len(b);n-=len(b);offset+=p.size
        return b''.join(out)


def extract_selected(file, names, target, source, **extra):
    with zipfile.ZipFile(file) as z:
        lookup={Path(n).name:n for n in z.namelist() if '__MACOSX' not in n}
        for name in names:
            p=destination(Path(target)/name)
            if p.exists():continue
            matches=[n for n in lookup if n.casefold()==name.casefold()]
            if len(matches)!=1:raise ValueError('Missing or ambiguous native archive image: '+name)
            member=lookup[matches[0]];data=z.read(member)  # zipfile validates decompressed member CRC.
            tmp=p.with_name(p.name+'.download');tmp.write_bytes(data);os.replace(tmp,p)
            record(p,source,archive_member=member,archive_crc32=f'{z.getinfo(member).CRC:08x}',validation='ZIP member CRC',**extra)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',choices=['visdrone','aitod','exdark']);a=p.parse_args()
    if a.dataset=='visdrone':
        download('https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip',
                 'visdroneTask1ObjectDetectioninImages/VisDrone2019-DET-train.zip',
                 source_page='https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/VisDrone.yaml')
    elif a.dataset=='aitod':
        download(f'https://huggingface.co/datasets/jwwangchn/AI-TOD/resolve/{AI_TOD_REVISION}/annotations_v1.zip',
                 'aitod/source_official/annotations_v1.zip',source_page='https://huggingface.co/datasets/jwwangchn/AI-TOD',
                 expected_sha256=AI_TOD_ANNOTATION_SHA256)
        urls=[f'https://huggingface.co/datasets/jwwangchn/AI-TOD/resolve/{AI_TOD_REVISION}/train.zip.part{i}' for i in range(1,5)]
        sizes=[3221225472,3221225472,3221225472,163818951]
        if not destination('aitod/images/train/0000239_06450_d_0000017__160_0.png').is_file():
            extract_selected(PartsFile([RemoteFile(u,s) for u,s in zip(urls,sizes)]),
                ['0000239_06450_d_0000017__160_0.png'],'aitod/images/train',
                'https://huggingface.co/datasets/jwwangchn/AI-TOD',archive_parts=urls,
                source_page='https://github.com/jwwangchn/AI-TOD')
    else:
        url='https://drive.usercontent.google.com/download?id=1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx&export=download&confirm=t'
        extract_selected(RemoteFile(url,1492131597),['2015_05894.jpg','2015_00391.jpg'],'ExDark/ExDark',url,
                         source_page='https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/blob/master/Dataset/README.md')


if __name__=='__main__':main()
