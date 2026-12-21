"""Compact health snapshot of the smoke runs (reduced from-scratch pilot + pretrained frozen evaluation).

Usage: python tools/monitor_smoke.py   (read-only; never touches training or evaluation state)
"""
from pathlib import Path
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def tail(path, n=3):
    try:
        return path.read_text(encoding='utf-8', errors='ignore').splitlines()[-n:]
    except OSError:
        return []


def main():
    print('=== ' + time.strftime('%Y-%m-%dT%H:%M:%S') + ' ===')
    q = ROOT / 'training_runs/smoke_pilot_v141/QUEUE_STATUS.json'
    if q.exists():
        s = json.loads(q.read_text(encoding='utf-8'))
        age = int(time.time() - s.get('updated_unix', 0)) if s.get('updated_unix') else None
        print(f"TRAIN status={s.get('status')} jobs={s.get('jobs_completed')}/{s.get('jobs_total')} current={s.get('current_job')} "
              f"heartbeat_age_s={age} gpu_util={s.get('GPU_utilization_percent')}% gpu_mem={s.get('GPU_memory_used_MiB')}MiB")
        if s.get('progress'):
            print('  progress:', json.dumps(s['progress'], ensure_ascii=False)[:400])
        if s.get('failed'):
            print('  FAILED:', json.dumps(s['failed'], ensure_ascii=False)[:400])
        if age is not None and age > 120 and s.get('status') in {'pilot_training', 'training'}:
            print('  WARNING: heartbeat stale (>120 s)')
        if s.get('summary_csv'):
            print('  summary:', s['summary_csv'])
    else:
        print('TRAIN: no QUEUE_STATUS.json')
    for log in sorted((ROOT / 'training_runs/smoke_pilot_v141/logs').glob('*.log')):
        print(f'  log {log.name}:')
        for line in tail(log):
            print('    ' + line[:200])
    for name in ('pretrained.log',):
        p = ROOT / 'logs_smoke' / name
        if p.exists():
            print(f'PRETRAINED {name} (mtime age {int(time.time() - p.stat().st_mtime)} s):')
            for line in tail(p, 4):
                print('    ' + line[:200])
    try:
        print('GPU:', subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,temperature.gpu',
                                               '--format=csv,noheader'], text=True, timeout=8).strip())
    except Exception as exc:
        print('GPU monitor error:', exc)


if __name__ == '__main__':
    main()
