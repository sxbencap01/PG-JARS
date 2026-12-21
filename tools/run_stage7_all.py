"""Master Stage 7 Orchestrator (Fast-Wins-First, Audit-Fixed):
  7A (optional, skip if already completed): Multi-metric, N_src scaling, VOC sensitivity
  7Fixes+7B: Exact shared-GT re-matched noisy Cal (random + systematic dense/small omission) + ExDark AP_small diag
             + Fixed 7B Adaptive Shrinkage (exact G/(G+c0), max_ceiling=1.0, + 50/50 group-disjoint Split-Cal cross-fit)
             + Priority 1 Real VisDrone Controlled N x S Joint-Coupling & Negative Control
  7C:        Local BDD100K Day->Night & Clear->Adverse Weather 12-model benchmarks with Priority 2 Pre-Eval Blind Lock
  7D:        Cross-Task Instance Segmentation (8 Mask R-CNN models, exact Mask AP)
  7E:        COCO From-Scratch 12-Model Bank Training (3 Ultralytics archs x 50ep) + ExDark/VOC2007 Eval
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
STATUS_PATH = ROOT / 'logs_smoke' / 'STAGE7_STATUS.json'
PAPER1_PRE_EVAL_STAGES = ['prepare', 'integrity', 'designs', 'preflight', 'infer-source', 'freeze-tasks', 'infer-cal', 'fit']
PAPER1_POST_LOCK_STAGES = ['infer-eval', 'evaluate', 'oracle', 'semantics', 'figures', 'report']


def _write_status(state: dict):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = STATUS_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(STATUS_PATH)


def _run(cmd: list[str], log_path: Path, state: dict, step_name: str) -> int:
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
    ap.add_argument('--skip-7ab', action='store_true', help='Skip legacy run_stage7a_7b_cpu.py (when 7A-1/3/4 already completed)')
    ap.add_argument('--only-7e', action='store_true', help='Resume directly at Stage 7E (when 7A-7D already completed)')
    args = ap.parse_args()

    ts = args.ts or time.strftime('%Y%m%d_%H%M%S')
    log_dir = ROOT / 'logs_smoke' / f'stage7_{ts}'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'stage7_master.log'

    id_7ab = f'stage7ab_cpu_ext_{ts}'
    id_7fix = f'stage7_fixes_and_mechanisms_{ts}'
    id_7c = f'stage7c_bdd_shifts_12m_{ts}'
    id_7d = f'stage7d_instance_seg_{ts}'
    id_7e = f'stage7e_coco_from_scratch_eval_{ts}'

    state = {
        'pid': os.getpid(),
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'running',
        'log_path': str(log_path.relative_to(ROOT).as_posix()),
        'stage7ab_run_id': id_7ab if not (args.skip_7ab or args.only_7e) else 'completed_20261206_081930',
        'stage7_fixes_run_id': id_7fix if not args.only_7e else 'completed_20261206_100200',
        'stage7c_run_id': id_7c if not args.only_7e else 'completed_20261206_100200',
        'stage7d_run_id': id_7d if not args.only_7e else 'completed_20261206_100200',
        'stage7e_eval_run_id': id_7e,
        'stage7e_train_run': 'training_runs/stage7e_coco_from_scratch_s17',
        'current_step': 'init',
        'completed_steps': [],
    }
    _write_status(state)
    py = sys.executable

    if not args.only_7e:
        if not args.skip_7ab:
            rc = _run([py, '-u', str(ROOT / 'tools/run_stage7a_7b_cpu.py'), '--run-id', id_7ab],
                      log_path, state, 'stage7ab:cpu_ext_and_adaptive')
            if rc != 0:
                state['status'] = f'failed_at_stage7ab (rc={rc})'; _write_status(state); return rc

        # 7Fixes + 7B Fixed + Priority 1 Aerial Controlled Joint-Coupling (CPU, zero GPU)
        rc = _run([py, '-u', str(ROOT / 'tools/run_stage7_fixes_and_mechanisms.py'), '--run-id', id_7fix],
                  log_path, state, 'stage7_fixes:exact_noise_7b_aerial_coupling')
        if rc != 0:
            state['status'] = f'failed_at_stage7_fixes (rc={rc})'; _write_status(state); return rc

        # 7C (BDD Day->Night & Clear->Adverse, 12m, with Priority 2 Pre-Eval Blind Lock)
        cfg7c = 'configs/paper1_stage7c_bdd_shifts_12m.json'
        for st in PAPER1_PRE_EVAL_STAGES:
            rc = _run([py, '-u', str(ROOT / 'run_paper1.py'), st, '--config', cfg7c, '--run-id', id_7c],
                      log_path, state, f'stage7c:{st}')
            if rc != 0:
                state['status'] = f'failed_at_stage7c:{st} (rc={rc})'; _write_status(state); return rc

        # Priority 2: Lock ALL estimator predictions & metadata BEFORE infer-eval touches Eval labels!
        rc = _run([py, '-u', str(ROOT / 'tools/run_stage7c_blind_lock.py'), 'lock', '--run-dir', f'runs/{id_7c}'],
                  log_path, state, 'stage7c:blind_lock')
        if rc != 0:
            state['status'] = f'failed_at_stage7c:blind_lock (rc={rc})'; _write_status(state); return rc

        for st in PAPER1_POST_LOCK_STAGES:
            rc = _run([py, '-u', str(ROOT / 'run_paper1.py'), st, '--config', cfg7c, '--run-id', id_7c],
                      log_path, state, f'stage7c:{st}')
            if rc != 0:
                state['status'] = f'failed_at_stage7c:{st} (rc={rc})'; _write_status(state); return rc

        rc = _run([py, '-u', str(ROOT / 'tools/run_stage7c_blind_lock.py'), 'reveal', '--run-dir', f'runs/{id_7c}'],
                  log_path, state, 'stage7c:blind_reveal')
        if rc != 0:
            state['status'] = f'failed_at_stage7c:blind_reveal (rc={rc})'; _write_status(state); return rc

        # 7D (Instance Segmentation Mask AP, 8 Mask R-CNN models, ~1.5h)
        rc = _run([py, '-u', str(ROOT / 'tools/run_stage7d_instance_seg.py'), '--run-id', id_7d, '--reps', '20'],
                  log_path, state, 'stage7d:instance_segmentation')
        if rc != 0:
            state['status'] = f'failed_at_stage7d (rc={rc})'; _write_status(state); return rc

    # 7E (COCO From-Scratch 12-Model Training + ExDark/VOC2007 Eval, ~1.5 days)
    rc = _run([py, '-u', str(ROOT / 'tools/run_stage7e_coco_from_scratch.py'), '--eval-run-id', id_7e],
              log_path, state, 'stage7e:coco_from_scratch_train_and_eval')
    if rc != 0:
        state['status'] = f'failed_at_stage7e (rc={rc})'; _write_status(state); return rc

    state['status'] = 'STAGE7_ALL_COMPLETE'
    state['current_step'] = 'done'
    _write_status(state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
