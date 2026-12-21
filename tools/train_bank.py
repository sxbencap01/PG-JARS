"""Background training & TrainDev pilot CLI (isolated from TargetEval)."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','prepare-pilot','queue','worker','status','pause','resume','stop'])
    p.add_argument('--run',type=Path,default=ROOT/'training_runs/raw_bank_training_v141')
    p.add_argument('--job')
    p.add_argument('--config',type=Path,default=None,help='alternative execution runtime (e.g. configs/train_smoke.json)')
    p.add_argument('--stop-after-updates',type=int)
    p.add_argument('--batch-limit',type=int)
    p.add_argument('--epochs',type=int)
    args=p.parse_args()
    from paper1.io import read,write_json
    if args.stage=='prepare':
        from paper1.training_queue import prepare_execution
        print(prepare_execution(args.config,pilot=False));return 0
    if args.stage=='prepare-pilot':
        from paper1.training_queue import prepare_execution
        print(prepare_execution(args.config,pilot=True));return 0
    if args.stage in {'pause','resume','stop'}:
        write_json(args.run/'CONTROL.json',{'action':'run' if args.stage=='resume' else args.stage})
        print('Control updated; resume additionally requires a running supervisor or START_TRAINING.ps1.');return 0
    if args.stage=='status':
        print(json.dumps(read(args.run/'QUEUE_STATUS.json'),ensure_ascii=False,indent=2));return 0
    if args.stage=='queue':
        from paper1.training_queue import run_queue
        return run_queue(args.run)
    if not args.job:raise ValueError('Provide a frozen training job')
    from paper1.training import run_job
    return run_job(args.run,args.job,stop_after_updates=args.stop_after_updates,batch_limit=args.batch_limit,epochs_override=args.epochs)


if __name__=='__main__':raise SystemExit(main())
