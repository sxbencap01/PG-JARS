"""Read-only implementation/asset audit for V14.1 clean protocol; never launches scientific inference."""
from pathlib import Path
import ast
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    checks=[]
    def check(name,passed,detail=None):checks.append({'check':name,'pass':bool(passed),'detail':detail})
    for p in sorted((ROOT/'src').rglob('*.py')):
        tree=ast.parse(p.read_text(encoding='utf-8'));check('syntax '+p.name,True)
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.module:
                check('no old import '+p.name+':'+node.module,node.module.split('.')[0] not in {'v13','e9_suite','paper1_validation_suite'})
            if isinstance(node,ast.Import):
                for alias in node.names:check('no old import '+p.name+':'+alias.name,alias.name.split('.')[0] not in {'v13','e9_suite','paper1_validation_suite'})
    registry=json.loads((ROOT/'configs/models.json').read_text(encoding='utf-8'))
    bank_cfg=json.loads((ROOT/'configs/bank_rebuild.json').read_text(encoding='utf-8'))
    expected_runs=len(bank_cfg['architectures'])*len(bank_cfg['training_seeds'])
    expected_cfgs=expected_runs*len(bank_cfg['inference_resolutions'])
    check('three native-data banks',set(registry)=={'coco','aerial','aitod'})
    check('multi-paradigm multi-res configs',{k:len(v) for k,v in registry.items()}=={k:expected_cfgs for k in ['coco','aerial','aitod']})
    unique={m['weights']:m for models in registry.values() for m in models}
    check('unique planned checkpoints',len(unique)==expected_runs*3,f'{len(unique)} vs {expected_runs*3}')
    for path,m in unique.items():
        digest=m['weights_sha256'];p=ROOT/path
        check('explicit status '+path,m.get('status') in {'pending_training','trained_registered'})
        check('weight readiness recorded '+path,(digest is None and m['status']=='pending_training' and not p.exists()) or (bool(digest) and p.is_file() and sha(p)==digest))
        check('random initialization '+path,m['provenance']['initialization']=='random_from_scratch')
        check('weight path independent '+path,not Path(path).is_absolute() and '..' not in Path(path).parts)
    paths=json.loads((ROOT/'configs/paths.json').read_text(encoding='utf-8'))
    fw=ROOT/paths['feature_weights']
    check('independent feature extractor ready',fw.is_file() and sha(fw)==paths['feature_weights_sha256'])
    protocol=json.loads((ROOT/'configs/paper1.json').read_text(encoding='utf-8'))
    check('feature baselines enabled with declared extractor',protocol.get('feature_baselines') is True)
    check('external bdd stays disabled',protocol.get('external_bdd') is False)
    for name in ['paths.json','models.json','paper1.json']:
        txt=(ROOT/'configs'/name).read_text(encoding='utf-8');check('no old runtime path '+name,not any('/'+old+'/' in txt.replace('\\','/') for old in ['V12','V11','V11.1','V11.2']))
    for filename in ['run_paper1.py','RUN_ALL.ps1','SETUP.ps1','START_TRAINING.ps1','README.md','docs/实验逻辑与证据边界.md','docs/表格与指标指南.md','docs/理论框架与误差界.md']:
        check('entry/documentation '+filename,(ROOT/filename).is_file())
    check('fixed bank only',protocol.get('training_enabled') is False)
    check('nondegenerate primary contrast',protocol['primary_case']!='coco_bdd' and protocol['primary_comparison']==['Controlled_J','Controlled_M'])
    check('declared main mean test',protocol['statistics']['primary_test'] in {'paired_t','empirical_bernstein','hoeffding'})
    for module in ['designs','preflight','fitting','inference_phases','permissions','grouping','weights','bank_rebuild','raw_sources','raw_preparation','theory','training','training_data','training_queue']:
        check('core module '+module,(ROOT/'src/paper1'/f'{module}.py').exists())
    manifests={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for folder in ['src','configs','tests','tools','docs'] for p in sorted((ROOT/folder).rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    report={'passed':all(x['pass'] for x in checks),'check_count':len(checks),'checks':checks,'code_and_contract_sha256':manifests,
            'scientific_run_status':'not_inferred_by_static_audit',
            'trained_bank_ready':all(m.get('status')=='trained_registered' for m in unique.values()),
            'purpose':'local implementation audit for V14.1 clean protocol'}
    (ROOT/'audit').mkdir(exist_ok=True);(ROOT/'audit/DELIVERY_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':report['passed'],'checks':len(checks),'failures':[x for x in checks if not x['pass']]},ensure_ascii=False))
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
