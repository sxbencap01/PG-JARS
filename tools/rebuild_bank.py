"""Raw bank audit/prepare/plan/verify/register entry point. No training is executed here."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from paper1.bank_rebuild import settings,audit_legacy,prepare,plan,audit_prepared,register_completed_bank


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['audit','prepare','plan','verify','register'])
    p.add_argument('--receipts',type=Path)
    p.add_argument('--registry',type=Path,default=ROOT/'configs/models.json')
    p.add_argument('--config',type=Path,default=ROOT/'configs/bank_rebuild.json')
    args=p.parse_args();c=settings(args.config)
    if args.stage=='audit':
        print(audit_legacy(args.registry,ROOT/'audit/bank_rebuild'))
    elif args.stage=='prepare':print(prepare(c))
    elif args.stage=='plan':
        m=plan(c);print({'banks':{k:len(v) for k,v in m.items()},'training_executed':False})
    elif args.stage=='register':
        if args.receipts is None:raise ValueError('Provide actual future training receipts; no fabricated receipts are generated')
        register_completed_bank(args.receipts,c)
    else:
        print({**audit_prepared(c),'raw_data_verified':True,'training_executed':False,'weights_ready':False})
    return 0


if __name__=='__main__':raise SystemExit(main())
