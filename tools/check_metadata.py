"""CPU-only metadata/image audit, separate from frozen scientific runs."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from paper1.cli import configuration
from paper1.datasets import prepare
from paper1.integrity import audit_images
from paper1.io import read,write_json,write_csv,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='metadata_preflight_final')
    args=parser.parse_args()
    if not args.output.replace('_','').isalnum():raise ValueError('Use a simple audit directory name')
    out=ROOT/'audit'/args.output;conf=configuration(ROOT/'configs/paper1.json')
    statuses=prepare(out,conf)
    print('METADATA PREPARED; checking actual dimensions, byte SHA and role overlap',flush=True)
    manifests=audit_images(out,conf['paths'])
    summaries=[]
    import csv
    for status in statuses:
        name=status['case']
        with (out/'tables'/name/'ROLE_SUPPORT.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        for role in ['Source','Cal','Eval']:
            z=[r for r in rows if r['role']==role]
            summaries.append({'case':name,'role':role,'images':int(z[0]['images']),'groups':int(z[0]['groups']),
                'positive_GT_total':sum(int(r['positive_GT']) for r in z),'min_class_positive_GT':min(int(r['positive_GT']) for r in z),
                'min_class_positive_groups':min(int(r['positive_groups']) for r in z),'support_pass':all(r['support_pass']=='True' for r in z)})
    write_csv(out/'tables/ROLE_SUMMARY.csv',summaries)
    report={'mode':'metadata_and_byte_audit_only_no_AP_or_GPU','cases':statuses,'image_identity':manifests,
        'role_summary':summaries,'integrity_scope':read(out/'integrity/SCOPE.json'),
        'scientific_full_run_executed':False,'audit_directory':str(out)}
    if conf.get('raw_bank',{}).get('enabled'):
        report['raw_rebuild_manifest_sha256']=sha(ROOT/conf['raw_bank']['output']/'COMPLETE.json')
        report['historical_material_used']=False
        dest=ROOT/'audit/RAW_BANK_METADATA_RESULT.json'
    else:
        report.update(confirmed_near_duplicates_sha256=sha(ROOT/'inputs/annotations/confirmed_near_duplicates.json'),
                      group_aliases_sha256=sha(ROOT/'inputs/annotations/group_aliases.json'))
        dest=ROOT/'audit/METADATA_PREFLIGHT_RESULT.json'
    write_json(dest,report)
    print('METADATA / BYTE AUDIT PASSED; perceptual candidates still require review',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
