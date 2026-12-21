"""Master automated runner for Stage 5 (18-model heterogeneous bank & BDD/VisDrone boundary relaxation) -> Stage 6 (coco_control negative control)."""
from __future__ import annotations
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS_PATH = ROOT / 'logs_smoke' / 'STAGES_5_6_STATUS.json'


def _write_status(state: dict):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = STATUS_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(STATUS_PATH)


def main():
    ts = time.strftime('%Y%m%d_%H%M%S')
    s5_id = f'stage5_extensibility_{ts}'
    s6_id = f'stage6_coco_control_12m_{ts}'
    log_dir = ROOT / 'logs_smoke' / f'stages_5_6_{ts}'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'stages_5_6.log'

    state = {
        'pid': os.getpid(),
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'running',
        'log_path': str(log_path.relative_to(ROOT).as_posix()),
        'stage5_run_id': s5_id,
        'stage6_run_id': s6_id,
        'current_step': 'stage5:extensibility',
        'completed_steps': [],
    }
    _write_status(state)

    py = sys.executable
    steps = [
        ('stage5:extensibility', [py, '-u', str(ROOT / 'tools/run_stage5_extensibility.py'), '--run-id', s5_id]),
        ('stage6:coco_control', [py, '-u', str(ROOT / 'tools/run_stage6_coco_control.py'),
                                 '--config', 'configs/paper1_stage6_coco_control_12m.json', '--run-id', s6_id]),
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

    state['status'] = 'ALL_STAGES_5_6_COMPLETE'
    state['current_step'] = 'done'
    _write_status(state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
