"""Stage 6 Runner: Same-Source Zero-Shift Do-No-Harm Negative Control (COCO val2017 -> COCO val2017, 12 models)."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS_PATH = ROOT / 'logs_smoke' / 'STAGE6_STATUS.json'

STAGES = [
    'prepare', 'integrity', 'designs', 'preflight',
    'infer-source', 'freeze-tasks', 'infer-cal', 'fit',
    'infer-eval', 'evaluate', 'oracle', 'semantics',
    'figures', 'report',
]


def _write_status(state: dict):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = STATUS_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(STATUS_PATH)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/paper1_stage6_coco_control_12m.json')
    ap.add_argument('--run-id', default=None)
    args = ap.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    run_id = args.run_id or f'stage6_coco_control_12m_{ts}'
    log_dir = ROOT / 'logs_smoke' / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'stage6.log'

    state = {
        'run_id': run_id,
        'pid': os.getpid(),
        'config': args.config,
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'running',
        'log_path': str(log_path.relative_to(ROOT).as_posix()),
        'current_step': 'init',
        'completed_steps': [],
    }
    _write_status(state)

    for st in STAGES:
        state['current_step'] = f'stage6:{st}'
        state['current_step_started_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
        _write_status(state)
        t0 = time.time()
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(f'\n==================== stage6:{st} START {time.strftime("%Y-%m-%d %H:%M:%S")} ====================\n')
            stream.flush()
            rc = subprocess.call(
                [sys.executable, '-u', str(ROOT / 'run_paper1.py'), st,
                 '--config', args.config, '--run-id', run_id],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            elapsed = time.time() - t0
            stream.write(f'==================== stage6:{st} END rc={rc} elapsed={elapsed:.1f}s ====================\n')
            stream.flush()
        state['completed_steps'].append({
            'step': f'stage6:{st}', 'rc': rc, 'elapsed_sec': round(elapsed, 1),
            'finished_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        })
        _write_status(state)
        if rc != 0:
            state['status'] = f'failed_at_stage6:{st} (rc={rc})'
            _write_status(state)
            return rc

    state['status'] = 'STAGE6_COMPLETE'
    state['current_step'] = 'done'
    _write_status(state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
