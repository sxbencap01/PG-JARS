"""Master automated orchestrator for Stages 1 -> 2 -> 3.

Runs sequentially in fresh timestamped run directories with live JSON status updates for automated monitoring:
  Stage 1: CPU diagnostics (joint_boot ablation, 12-model parameter sensitivity) + clean aerial_uavdt re-run
  Stage 2: Formal 3-domain (coco_exdark, coco_voc2007, coco_bdd) 12-model main experiment + calibration gate
  Stage 3: Register truly unseen pretrained families + strict frozen-weight blind generalization test
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS_PATH = ROOT / 'logs_smoke' / 'STAGES_1_3_STATUS.json'

STAGE2_STAGES = [
    'prepare', 'integrity', 'designs', 'preflight',
    'infer-source', 'freeze-tasks', 'infer-cal', 'fit',
    'infer-eval', 'evaluate', 'oracle', 'semantics',
    'calibration', 'figures', 'report',
]


def _write_status(state: dict):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = STATUS_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(STATUS_PATH)


def _run_cmd(cmd: list[str], log_path: Path, state: dict, step_name: str) -> int:
    state['current_step'] = step_name
    state['current_step_started_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    _write_status(state)
    t0 = time.time()
    with log_path.open('a', encoding='utf-8') as stream:
        stream.write(f'\n==================== {step_name} START {time.strftime("%Y-%m-%d %H:%M:%S")} ====================\n')
        stream.flush()
        rc = subprocess.call(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        elapsed = time.time() - t0
        stream.write(f'==================== {step_name} END rc={rc} elapsed={elapsed:.1f}s ====================\n')
        stream.flush()
    state['completed_steps'].append({'step': step_name, 'rc': rc, 'elapsed_sec': round(elapsed, 1),
                                     'finished_at': time.strftime('%Y-%m-%d %H:%M:%S')})
    _write_status(state)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ts', default=None)
    ap.add_argument('--skip-stage1', action='store_true')
    ap.add_argument('--skip-stage2', action='store_true')
    ap.add_argument('--stage2-run-id', default=None)
    args = ap.parse_args()

    ts = args.ts or time.strftime('%Y%m%d_%H%M%S')
    master_id = f'stages_1_3_{ts}'
    log_dir = ROOT / 'logs_smoke' / master_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'master.log'

    stage1_id = f'stage1_diagnostics_{ts}'
    stage2_id = args.stage2_run_id or f'stage2_multidomain_12m_{ts}'
    stage3_id = f'stage3_blind_test_{ts}'

    state = {
        'master_id': master_id,
        'pid': os.getpid(),
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'running',
        'log_path': str(log_path.relative_to(ROOT).as_posix()),
        'stage1_run_id': stage1_id,
        'stage2_run_id': stage2_id,
        'stage3_run_id': stage3_id,
        'current_step': 'init',
        'completed_steps': [],
    }
    _write_status(state)

    py = sys.executable

    # ------------------------------------------------------------ STAGE 1
    if not args.skip_stage1:
        rc = _run_cmd([py, '-u', str(ROOT / 'tools/run_stage1_diagnostics.py'), '--run-id', stage1_id],
                      log_path, state, 'stage1_diagnostics_and_aerial')
        if rc != 0:
            state['status'] = f'failed_at_stage1 (rc={rc})'
            _write_status(state)
            return rc

    # ------------------------------------------------------------ STAGE 2
    if not args.skip_stage2:
        cfg2 = 'configs/paper1_stage2_multidomain_12m.json'
        for st in STAGE2_STAGES:
            rc = _run_cmd([py, '-u', str(ROOT / 'run_paper1.py'), st, '--config', cfg2, '--run-id', stage2_id],
                          log_path, state, f'stage2:{st}')
            if rc != 0:
                state['status'] = f'failed_at_stage2:{st} (rc={rc})'
                _write_status(state)
                return rc

    # ------------------------------------------------------------ STAGE 3
    if not (ROOT / 'configs/models_unseen_stage3.json').is_file():
        rc = _run_cmd([py, '-u', str(ROOT / 'tools/register_unseen_families.py')],
                      log_path, state, 'stage3:register_unseen_families')
        if rc != 0:
            state['status'] = f'failed_at_stage3:register (rc={rc})'
            _write_status(state)
            return rc

    rc = _run_cmd([py, '-u', str(ROOT / 'tools/run_stage3_blind_test.py'),
                   '--stage2-run', f'runs/{stage2_id}', '--run-id', stage3_id, '--budgets', '64,256'],
                  log_path, state, 'stage3:blind_test')
    if rc != 0:
        state['status'] = f'failed_at_stage3:blind_test (rc={rc})'
        _write_status(state)
        return rc

    state['status'] = 'ALL_STAGES_1_3_COMPLETE'
    state['current_step'] = 'done'
    _write_status(state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
