"""Atomic artifacts, immutable run contracts and content-addressed caches."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
import re
import uuid
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def writable(path):
    from .contracts import assert_not_readonly
    cfg = ROOT/'configs/paths.json'
    roots = read(cfg).get('read_only_roots', []) if cfg.exists() else []
    return assert_not_readonly(path, roots)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    if isinstance(x, Path): return str(x)
    return x

def identity(x):
    return hashlib.sha256(json.dumps(clean(x), sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def read(path):
    p = Path(path)
    with (gzip.open(p, 'rt', encoding='utf-8-sig') if p.suffix == '.gz' else p.open(encoding='utf-8-sig')) as f: return json.load(f)

def write_json(path, value):
    p = writable(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with (gzip.open(tmp, 'wt', encoding='utf-8') if p.suffix == '.gz' else tmp.open('w', encoding='utf-8')) as f:
            json.dump(clean(value), f, ensure_ascii=False, allow_nan=False, indent=None if p.suffix == '.gz' else 2)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)

def write_csv(path, rows, fields=None):
    p = writable(path); p.parent.mkdir(parents=True, exist_ok=True); rows = list(rows)
    columns = fields or list(dict.fromkeys(k for row in rows for k in row))
    if not columns: columns = ['status']
    tmp = p.with_name(p.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction='raise'); w.writeheader()
            for row in rows: w.writerow(clean(row))
        os.replace(tmp, p)
    finally: tmp.unlink(missing_ok=True)

def save_npz(path, **arrays):
    p = writable(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('wb') as f: np.savez_compressed(f, **arrays)
        os.replace(tmp, p)
    finally: tmp.unlink(missing_ok=True)

def versions():
    result = {}
    for name in ['numpy','scipy','pandas','cvxpy','clarabel','scs','osqp','pycocotools','torch','torchvision','ultralytics','scikit-learn','matplotlib','pillow','pymupdf']:
        try: result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name] = 'not-installed'
    return result

def code_manifest():
    files=list((ROOT/'src').rglob('*.py'))+list((ROOT/'tools').rglob('*.py'))
    files+=list((ROOT/'configs').glob('*.json'))+list(ROOT.glob('*.ps1'))+[ROOT/'run_paper1.py', ROOT/'pyproject.toml']
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}

def run_path(run_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', run_id): raise ValueError('Unsafe run-id')
    return ROOT/'runs'/run_id

@contextmanager
def run_lock(run):
    run = Path(run); run.mkdir(parents=True, exist_ok=True); path = run/'RUNNING.lock'
    try: fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: raise RuntimeError(f'Run is locked: {path}. Verify no process is active before removing a stale lock.') from None
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try: yield
    finally: path.unlink(missing_ok=True)

def freeze_run(run, config):
    """First creation is immutable. Re-entering a stage only verifies identity."""
    run = Path(run); run.mkdir(parents=True, exist_ok=True)
    contract = {'config': config, 'code': code_manifest(), 'dependencies': versions()}
    contract_sha = identity(contract)
    path = run/'protocol.json'
    if path.exists():
        old = read(path)
        if old['contract_sha'] != contract_sha: raise RuntimeError('Protocol/code/runtime changed. Use a new run-id; existing protocol is never rewritten.')
        return old
    frozen = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'contract_sha': contract_sha, 'contract': contract}
    # Caller owns run_lock; atomic write avoids a half-written protocol.
    write_json(path, frozen)
    return frozen

def checked_cache(path, expected):
    """A filename is never sufficient evidence for cache reuse."""
    path = Path(path); meta = path.with_suffix('.meta.json')
    if not path.exists() and not meta.exists(): return None
    if not path.exists() or not meta.exists(): raise RuntimeError(f'Incomplete cache pair: {path}')
    record = read(meta)
    if record['identity_sha'] != identity(expected) or record['payload_sha'] != sha(path): raise RuntimeError(f'Cache identity/checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as z: return {k: z[k] for k in z.files}

def cache_write(path, expected, arrays):
    path = Path(path)
    if path.exists() or path.with_suffix('.meta.json').exists():
        checked_cache(path, expected); return
    save_npz(path, **arrays)
    write_json(path.with_suffix('.meta.json'), {'identity_sha': identity(expected), 'identity': expected, 'payload_sha': sha(path)})
