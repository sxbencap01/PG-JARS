"""Small real-metadata solver smoke check. No image inference, AP or training."""
from pathlib import Path
import argparse
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from paper1.cli import configuration
from paper1.features import build,take
from paper1.preflight import fit_preflight
from paper1.io import read,identity,write_json,write_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-audit',type=Path,default=ROOT/'audit/fixed_bank_refactor_metadata')
    parser.add_argument('--output',type=Path,default=ROOT/'audit/fixed_bank_solver_smoke')
    args=parser.parse_args();conf=configuration(ROOT/'configs/paper1.json');rows=[];inputs={}
    # Four full-budget fits, not all preflight designs, CV folds or formal cases.
    for name in ['coco_exdark','coco_voc2007']:
        data={r:read(args.metadata_audit/'datasets'/name/(r+'.json.gz')) for r in ['Source','Cal']}
        inputs[name]={r:identity(ds) for r,ds in data.items()}
        panel=conf['cases'][name]['panel']
        source=build(data['Source'],conf['feature_schema'],panel,conf['feature_mode'])
        pool=build(data['Cal'],conf['feature_schema'],panel,conf['feature_mode'])
        ix=np.sort(np.random.default_rng(conf['seed']).permutation(len(pool['ids']))[:256])
        record={'sampling':'image','budget':256,'rep':0,'seed':conf['seed']}
        for rn in ['S','R_sensitivity']:
            print(f'CHECK {name} {rn} B256 rep0 (Source/Cal metadata only)',flush=True)
            rows.extend(fit_preflight(args.output,conf,name,source,take(pool,ix),record,rn,conf['regimes'][rn]))
    write_csv(args.output/'SOLVER_SMOKE.csv',rows)
    write_json(args.output/'SCOPE.json',{'scope':'four_real_metadata_fits_only',
        'training_executed':False,'image_inference_executed':False,'Eval_accessed':False,
        'formal_preflight_complete':False,'AP_utility_conclusion':None,'configuration_sha':identity(conf),'inputs':inputs})
    bad=[r for r in rows if not r['fit_succeeded']]
    print(f'Completed {len(rows)} fit/dose checks; {len(bad)} unsuccessful. No AP or selection utility evaluated.',flush=True)
    return int(bool(bad))


if __name__=='__main__':raise SystemExit(main())
