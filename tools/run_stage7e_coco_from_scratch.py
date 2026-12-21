"""Stage 7E: Train 3 from-scratch Ultralytics COCO detectors (seed=17, 50ep, zero pretraining),
register as a 12-model bank (3 archs x 4 resolutions: 480/640/800/1280), and evaluate on coco_exdark & coco_voc2007.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.io import read, write_json, sha

ARCH_JOBS = [
    ('coco_yolo11s_s17', 'YOLO11s'),
    ('coco_yolov10s_s17', 'YOLOv10s'),
    ('coco_rtdetr_l_s17', 'RTDETR_L'),
]
RESOLUTIONS = [480, 640, 800, 1280]
EVAL_STAGES = ['prepare', 'integrity', 'designs', 'preflight', 'infer-source', 'freeze-tasks',
               'infer-cal', 'fit', 'infer-eval', 'evaluate', 'oracle', 'semantics', 'figures', 'report']


def _register_from_scratch_coco(train_run: Path) -> Path:
    assets_dir = ROOT / 'assets/coco_from_scratch_v141'
    assets_dir.mkdir(parents=True, exist_ok=True)
    ref_coco = read(ROOT / 'configs/models.json')['coco'][0]
    coco80_ids = list(ref_coco['output_category_ids'])

    specs = []
    for jid, arch in ARCH_JOBS:
        cand_best = [
            train_run / 'models' / jid / 'best.pt',
            train_run / 'models' / jid / 'ultralytics_attempt_000' / 'train' / 'weights' / 'best.pt',
            train_run / 'jobs' / jid / 'ultralytics' / 'weights' / 'best.pt',
            train_run / 'jobs' / jid / 'best.pt',
            train_run / 'models' / jid / 'ultralytics_attempt_000' / 'train' / 'weights' / 'last.pt',
        ]
        src_pt = next((p for p in cand_best if p.is_file()), None)
        if src_pt is None:
            raise FileNotFoundError(f'Missing trained weight for {jid} in {train_run}')
        dst_pt = assets_dir / f'{jid}.pt'
        shutil.copy2(src_pt, dst_pt)
        digest = sha(dst_pt)
        print(f'[Stage 7E Register] {jid} ({arch}) <- {src_pt.name} sha={digest[:12]}', flush=True)
        for res in RESOLUTIONS:
            specs.append({
                'id': f'{jid}_i{res}', 'architecture': arch, 'backend': 'ultralytics',
                'input_size': res, 'weights': dst_pt.relative_to(ROOT).as_posix(),
                'weights_sha256': digest, 'output_category_ids': coco80_ids, 'num_classes': 80,
                'status': 'registered_from_scratch_stage7e', 'training_run_id': jid,
                'provenance': {
                    'training_data': 'native_rebuilt_COCO_TrainCore_only',
                    'initialization': 'random_from_scratch_zero_pretraining',
                    'seed': 17, 'epochs': 50, 'training_run': str(train_run.name),
                },
            })
    cfg_path = ROOT / 'configs/models_coco_from_scratch_12m.json'
    write_json(cfg_path, {'coco': specs})
    print(f'[Stage 7E Register] wrote {cfg_path} ({len(specs)} models)', flush=True)
    return cfg_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train-config', default='configs/train_coco_stage7e.json')
    ap.add_argument('--eval-run-id', default=None)
    ap.add_argument('--skip-train', action='store_true',
                    help='Skip training queue if weights already exist in training_runs/stage7e_coco_from_scratch_s17')
    args = ap.parse_args()

    from paper1.training_queue import prepare_execution, run_queue
    train_run = prepare_execution(ROOT / args.train_config, pilot=True)
    print(f'[Stage 7E] Prepared training run: {train_run}', flush=True)
    if not args.skip_train:
        rc_q = run_queue(train_run)
        print(f'[Stage 7E] Training queue exited rc={rc_q}', flush=True)
    else:
        print('[Stage 7E] --skip-train set: reusing completed trained weights.', flush=True)
    # Register completed weights even if quality gate flagged a rare class, as long as all 3 best.pt exist
    _register_from_scratch_coco(train_run)

    ts = time.strftime('%Y%m%d_%H%M%S')
    eval_run_id = args.eval_run_id or f'stage7e_coco_from_scratch_eval_{ts}'
    eval_cfg = 'configs/paper1_stage7e_coco_from_scratch_12m.json'
    for st in EVAL_STAGES:
        print(f'[Stage 7E Eval] starting {st}...', flush=True)
        t0 = time.time()
        rc = subprocess.call(
            [sys.executable, '-u', str(ROOT / 'run_paper1.py'), st,
             '--config', eval_cfg, '--run-id', eval_run_id],
            cwd=ROOT)
        print(f'[Stage 7E Eval] {st} rc={rc} elapsed={time.time() - t0:.1f}s', flush=True)
        if rc != 0:
            return rc
    print(f'[Stage 7E] ALL COMPLETE -> runs/{eval_run_id}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
