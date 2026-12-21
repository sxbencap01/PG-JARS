"""Resumable multi-range downloader & extractor for LLVIP and DroneVehicle cross-modal datasets.

Writes strictly under `D:\\visdronedectection\\dataset\\{LLVIP,DroneVehicle}`.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import json
from pathlib import Path
import time
import zipfile
import requests

DATASET_ROOT = Path(r'D:\visdronedectection\dataset')

DOWNLOAD_SPECS = [
    {
        'name': 'DroneVehicle_val',
        'url': 'https://huggingface.co/datasets/McCheng/DroneVehicle/resolve/main/val.zip',
        'dest_dir': DATASET_ROOT / 'DroneVehicle',
        'filename': 'val.zip',
        'extract_marker': 'val',
    },
    {
        'name': 'LLVIP',
        'url': 'https://huggingface.co/datasets/UserNae3/LLVIP/resolve/main/LLVIP.zip',
        'dest_dir': DATASET_ROOT / 'LLVIP',
        'filename': 'LLVIP.zip',
        'extract_marker': 'LLVIP',
    },
    {
        'name': 'DroneVehicle_test',
        'url': 'https://huggingface.co/datasets/McCheng/DroneVehicle/resolve/main/test.zip',
        'dest_dir': DATASET_ROOT / 'DroneVehicle',
        'filename': 'test.zip',
        'extract_marker': 'test',
    },
]


def _resolve_size(url: str) -> tuple[str, int]:
    h = {'User-Agent': 'Mozilla/5.0'}
    r = requests.head(url, headers=h, allow_redirects=True, timeout=30)
    r.raise_for_status()
    size = int(r.headers['Content-Length'])
    return r.url, size


def download_resumable(url: str, dest_path: Path, *, workers: int = 8, chunk_size: int = 4 * 1024 * 1024) -> int:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    final_url, total_size = _resolve_size(url)
    if dest_path.is_file() and dest_path.stat().st_size == total_size:
        print(f'[skip] Already complete: {dest_path} ({total_size / 1e9:.2f} GB)', flush=True)
        return total_size

    part_dir = dest_path.parent / f'.parts_{dest_path.stem}'
    part_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    pos = 0
    idx = 0
    while pos < total_size:
        end = min(total_size - 1, pos + chunk_size - 1)
        ranges.append((idx, pos, end))
        pos = end + 1
        idx += 1

    print(f'[download] {dest_path.name}: {total_size / 1e9:.2f} GB across {len(ranges)} chunks ({workers} workers)', flush=True)
    t0 = time.time()
    done_bytes = 0
    for cid, a, b in ranges:
        pf = part_dir / f'{cid:05d}.part'
        if pf.is_file() and pf.stat().st_size == (b - a + 1):
            done_bytes += pf.stat().st_size

    last_log = time.time()

    def fetch_chunk(item: tuple[int, int, int]) -> int:
        nonlocal final_url
        cid, a, b = item
        expected = b - a + 1
        pf = part_dir / f'{cid:05d}.part'
        if pf.is_file() and pf.stat().st_size == expected:
            return 0
        for attempt in range(6):
            try:
                r = requests.get(
                    final_url,
                    headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={a}-{b}'},
                    timeout=60,
                )
                if r.status_code in (200, 206) and len(r.content) == expected:
                    tmp = pf.with_suffix('.tmp')
                    tmp.write_bytes(r.content)
                    tmp.replace(pf)
                    return expected
                # Refresh redirect URL on 403/410 CDN token expiry
                if r.status_code in (401, 403, 410):
                    new_url, _ = _resolve_size(url)
                    final_url = new_url
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f'Chunk {cid} ({a}-{b}) failed after retries: {exc}') from exc
            time.sleep(min(2 ** attempt, 12))
        raise RuntimeError(f'Chunk {cid} ({a}-{b}) incomplete')

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_chunk, item) for item in ranges]
        for fut in concurrent.futures.as_completed(futs):
            done_bytes += fut.result()
            now = time.time()
            if now - last_log >= 15.0:
                pct = 100.0 * done_bytes / total_size
                speed = done_bytes / 1e6 / max(now - t0, 1e-6)
                print(f'  [{dest_path.name}] {done_bytes / 1e9:.2f}/{total_size / 1e9:.2f} GB ({pct:.1f}%, {speed:.2f} MB/s)', flush=True)
                last_log = now

    print(f'[assemble] Merging {len(ranges)} chunks -> {dest_path.name}', flush=True)
    tmp_out = dest_path.with_suffix('.zip.tmp')
    with tmp_out.open('wb') as fout:
        for cid, _, _ in ranges:
            pf = part_dir / f'{cid:05d}.part'
            fout.write(pf.read_bytes())
    if tmp_out.stat().st_size != total_size:
        raise RuntimeError(f'Size mismatch after assemble: {tmp_out.stat().st_size} != {total_size}')
    tmp_out.replace(dest_path)
    for pf in part_dir.glob('*'):
        pf.unlink()
    part_dir.rmdir()
    print(f'[done] {dest_path.name} verified ({total_size / 1e9:.2f} GB)', flush=True)
    return total_size


def extract_zip(zip_path: Path, dest_dir: Path, marker_name: str):
    marker = dest_dir / marker_name
    if marker.is_dir() and any(marker.rglob('*.jpg')):
        print(f'[extract skip] {marker} already populated', flush=True)
        return
    print(f'[extract] {zip_path.name} -> {dest_dir}', flush=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(dest_dir)
    print(f'[extract done] {zip_path.name}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--only', nargs='*', default=None)
    args = ap.parse_args()
    summary = {}
    for spec in DOWNLOAD_SPECS:
        if args.only and spec['name'] not in args.only:
            continue
        zip_path = spec['dest_dir'] / spec['filename']
        sz = download_resumable(spec['url'], zip_path, workers=args.workers)
        extract_zip(zip_path, spec['dest_dir'], spec['extract_marker'])
        summary[spec['name']] = {'zip': str(zip_path), 'size': sz, 'extracted_dir': str(spec['dest_dir'] / spec['extract_marker'])}
    meta_path = DATASET_ROOT / 'CROSSMODAL_READY.json'
    meta_path.write_text(json.dumps({'completed_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'datasets': summary}, indent=2), encoding='utf-8')
    print('ALL CROSSMODAL DOWNLOADS READY:', meta_path, flush=True)


if __name__ == '__main__':
    main()
