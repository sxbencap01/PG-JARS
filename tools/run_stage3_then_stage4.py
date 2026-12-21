"""Run Stage 3 (True Unseen Architecture Blind Test) followed automatically by Stage 4 (COCO -> VisDrone Stress Test)."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS_PATH = ROOT / 'logs_smoke' / 'STAGES_3_4_STATUS.json'


def _write_status(state: dict):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = STATUS_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(STATUS_PATH)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage2-run', default='runs/stage2_multidomain_12m_20261203_221600')
    args = ap.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    stage3_id = f'stage3_blind_test_{ts}'
    stage4_id = f'stage4_coco_visdrone_12m_{ts}'
    log_dir = ROOT / 'logs_smoke' / f'stages_3_4_{ts}'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'stages_3_4.log'

    state = {
        'pid': os.getpid(),
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'running',
        'log_path': str(log_path.relative_to(ROOT).as_posix()),
        'stage2_run': args.stage2_run,
        'stage3_run_id': stage3_id,
        'stage4_run_id': stage4_id,
        'current_step': 'stage3:blind_test',
        'completed_steps': [],
    }
    _write_status(state)

    py = sys.executable
    steps = [
        ('stage3:blind_test', [py, '-u', str(ROOT / 'tools/run_stage3_blind_test.py'),
                               '--stage2-run', args.stage2_run, '--run-id', stage3_id, '--budgets', '64,256']),
        ('stage4:coco_visdrone', [py, '-u', str(ROOT / 'tools/run_stage4_coco_visdrone.py'),
                                  '--config', 'configs/paper1_stage4_coco_visdrone_12m.json', '--run-id', stage4_id]),
    ]
    for name, cmd in steps:
        state['current_step'] = name
        state['current_step_started_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
        _write_status(state)
        t0 = time.time()
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(f'\n==================== {name} START {time.strftime("%Y-%m-%d %H:%M:%S")} ====================\n')
            stream.flush()
            rc = subprocess.call(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            elapsed = time.time() - t0
            stream.write(f'==================== {name} END rc={rc} elapsed={elapsed:.1f}s ====================\n')
            stream.flush()
        state['completed_steps'].append({'step': name, 'rc': rc, 'elapsed_sec': round(elapsed, 1),
                                         'finished_at': time.strftime('%Y-%m-%d %H:%M:%S')})
        _write_status(state)
        if rc != 0:
            state['status'] = f'failed_at_{name} (rc={rc})'
            _write_status(state)
            return rc

    state['status'] = 'ALL_STAGES_3_4_COMPLETE'
    state['current_step'] = 'done'
    _write_status(state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
