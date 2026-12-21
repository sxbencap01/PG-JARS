"""Sequential driver for the zero-training pretrained-library smoke validation.

Each invocation creates a fresh timestamped run directory (`runs/pretrained_smoke_YYYYMMDD_HHMMSS`) unless
`--run-id` is explicitly supplied for resuming. Logs are written inside `logs_smoke/<run_id>/pretrained.log`.
"""
from pathlib import Path
import argparse
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STAGES = ['prepare', 'integrity', 'designs', 'preflight', 'infer-source', 'freeze-tasks', 'infer-cal', 'fit',
          'infer-eval', 'evaluate', 'oracle', 'semantics', 'figures', 'report']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/paper1_pretrained.json')
    p.add_argument('--run-id', default=None)
    args = p.parse_args()
    run_id = args.run_id or ('pretrained_smoke_' + time.strftime('%Y%m%d_%H%M%S'))
    log_dir = ROOT / 'logs_smoke' / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / 'pretrained.log'
    (ROOT / 'logs_smoke' / 'LATEST_PRETRAINED_RUN.txt').write_text(run_id, encoding='utf-8')
    with log.open('a', encoding='utf-8') as stream:
        stream.write(f'##### RUN_ID {run_id} config={args.config}\n')
        stream.flush()
        for stage in STAGES:
            stream.write(f'\n##### STAGE {stage} start {time.strftime("%H:%M:%S")}\n')
            stream.flush()
            started = time.time()
            rc = subprocess.call([sys.executable, '-u', str(ROOT / 'run_paper1.py'), stage,
                                  '--config', args.config, '--run-id', run_id],
                                 cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            stream.write(f'##### STAGE {stage} rc={rc} elapsed={time.time() - started:.0f}s\n')
            stream.flush()
            if rc != 0:
                stream.write(f'##### STOPPED at {stage}\n')
                return rc
        stream.write('##### ALL STAGES COMPLETE\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
