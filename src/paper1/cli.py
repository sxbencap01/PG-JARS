"""Explicit fixed-bank stages. No training or background experiment is launched."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
from .io import ROOT,read,write_json,write_csv,sha,identity,run_path,run_lock,freeze_run,versions


def configuration(path):
    conf=read(path);conf['paths']=read(ROOT/'configs/paths.json');conf['models']=read(ROOT/conf.get('models_file','configs/models.json'))
    if conf.get('raw_bank',{}).get('enabled'):
        if conf.get('feature_baselines'):
            fw=conf['paths'].get('feature_weights');fsha=conf['paths'].get('feature_weights_sha256')
            if not fw or not fsha:
                raise ValueError('Native bank feature_baselines requires explicit independent feature_weights and feature_weights_sha256')
        conf['paths']={k:v for k,v in conf['paths'].items() if k not in {'exdark_metadata'}}
        manifest=ROOT/conf['raw_bank']['output']/'COMPLETE.json'
        conf['input_metadata_sha256']={'native_rebuild_manifest':sha(manifest) if manifest.exists() else 'pending_raw_preparation',
                                       'native_rebuild_protocol':sha(ROOT/'configs/bank_rebuild.json')}
    else:conf['input_metadata_sha256']={p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'inputs').rglob('*')) if p.is_file()}
    if conf.get('training_enabled',False):raise ValueError('This runner permits fixed-bank evaluation only, never training')
    if conf['primary_budget'] not in conf['budgets'] or any(not isinstance(x,int) or x<=0 for x in conf['budgets']):raise ValueError('Invalid calibration budgets')
    if conf['design_replicates']<2 or conf['external_design_replicates']<2:raise ValueError('At least two independent Cal designs are required')
    if conf['inference']['max_det']<1 or not 0<=conf['inference']['score_floor']<1:raise ValueError('Invalid inference configuration')
    for regime in conf['regimes'].values():
        if not 0<=regime['clip'][0]<=1<=regime['clip'][1] or not 0<regime['ess_ratio_min']<=1:raise ValueError('Invalid matching constraints')
        if regime.get('zero_weight_rule','uniform') not in {'uniform','background_only','all_images'}:raise ValueError('Unknown zero-weight rule')
    if conf['primary_case'] not in conf['cases'] or conf['primary_regime'] not in conf['regimes']:raise ValueError('Primary case/regime missing')
    if not 0<=float(conf.get('cal_source_blend_alpha',.5))<=1:raise ValueError('Invalid fixed blend alpha')
    stats=conf.get('statistics',{})
    if stats.get('primary_test','paired_t') not in {'paired_t','empirical_bernstein','hoeffding'}:raise ValueError('Unsupported confirmatory mean test')
    if stats.get('success_rule','all_primary_endpoints')!='all_primary_endpoints':raise ValueError('Only the declared all-primary-endpoints success rule is supported')
    if stats.get('sensitivity_tests_are_confirmatory',False):raise ValueError('Sensitivity tests cannot be alternative confirmatory discoveries')
    if not set(stats.get('primary_endpoints',['Gap','Regret']))<=set(['Score','Gap','Regret']):raise ValueError('Unknown primary endpoint')
    endpoints=stats.get('primary_endpoints',['Gap'])
    if not endpoints or len(endpoints)!=len(set(endpoints)):raise ValueError('Primary endpoints must be nonempty and unique')
    if any(not isinstance(v,(int,float)) or not 0<=v<=200 for v in stats.get('minimum_practical_improvement_AP',{}).values()):
        raise ValueError('Invalid practical effect margin in AP points')
    if conf['inference'].get('precision','float32')!='float32':raise ValueError('V14.1 evaluation uses declared FP32 inference')
    if conf.get('primary_sampling','image')!='image':raise ValueError('V14.1 primary estimand is image-budget Cal sampling; group sampling is a named sensitivity')
    if conf.get('theory',{}).get('deployable_routing',False):raise ValueError('Target-dependent theory diagnostics cannot route deployment')
    if not set(conf.get('detector_evaluation_baselines',{}).get('methods',[]))<={'PCR','BoS'}:
        raise ValueError('Unknown detection AutoEval baseline')
    from .contracts import assert_local_output
    assert_local_output(ROOT/conf['paths'].get('prediction_cache_root','cache/v141_raw_predictions'),ROOT)
    for models in conf['models'].values():
        for spec in models:assert_local_output(ROOT/spec['weights'],ROOT)
    return conf

def doctor(conf):
    from .integrity import static_independence
    checks=[];seen=set()
    for bank,models in conf['models'].items():
        for m in models:
            if m['weights_sha256'] in seen:continue
            seen.add(m['weights_sha256'] or m['id']);p=ROOT/m['weights'];checks.append({'kind':'local_detector_weight','name':m['id'],'pass':bool(m['weights_sha256']) and p.is_file() and sha(p)==m['weights_sha256'],'status':m.get('status','legacy')})
    for module in ['numpy','scipy','cvxpy','clarabel','pycocotools','torch','torchvision','ultralytics','matplotlib','sklearn']:
        checks.append({'kind':'dependency','name':module,'pass':importlib.util.find_spec(module) is not None})
    independent=static_independence();checks.append({'kind':'source_independence','name':'no_runtime_imports_from_old_versions','pass':independent['pass']})
    paths=conf['paths'];checks.append({'kind':'dataset_directory','name':paths['dataset_root'],'pass':Path(paths['dataset_root']).is_dir()})
    if conf.get('external_bdd'):
        for name in ['bdd_labels','bdd_image_dir']:checks.append({'kind':'BDD_path','name':paths[name],'pass':(Path(paths['dataset_root'])/paths[name]).exists()})
    if conf.get('external_exdark'):
        keys=['exdark_raw_labels','exdark_dir'] if conf.get('raw_bank',{}).get('enabled') else ['exdark_metadata','exdark_dir']
        for name in keys:checks.append({'kind':'ExDark_path','name':paths[name],'pass':(Path(paths['dataset_root'])/paths[name]).exists()})
    if conf.get('external_voc2007'):
        checks.append({'kind':'VOC2007_path','name':paths['voc2007_dir'],'pass':(Path(paths['dataset_root'])/paths['voc2007_dir']).exists()})
    try:
        import torch
        device={'cuda_available':torch.cuda.is_available(),'torch_version':torch.__version__,'cuda_runtime':torch.version.cuda}
    except (ImportError,OSError) as e:
        device={'runtime_error':str(e)};checks.append({'kind':'runtime_import','name':'torch','pass':False})
    result={'passed':all(x['pass'] for x in checks),'checks':checks,'runtime':versions(),'device':device,'source_check':independent,
            'scope':'file and dependency checks; data completeness and role support are checked by prepare; no scientific result implied'}
    write_json(ROOT/'audit/DOCTOR.json',result);return result


STAGES=['prepare','integrity','designs','preflight','infer-source','freeze-tasks','infer-cal','fit',
        'infer-eval','evaluate','oracle','historical','semantics','calibration','figures','report']


def _outputs(run,config,name):
    cases=list(config['cases'])
    if name=='prepare':roots=['datasets','training','PREPARED.json','BANK_LOCK.json','ROLE_PERMISSIONS.json','ACCESS_LEDGER.json','tables/BANK_PROVENANCE.csv','tables/TRAIN_TARGET_OVERLAP.csv','tables/validation/AI_TOD_NATIVE_GEOMETRY_EXCEPTIONS.csv']+[f'tables/{n}/ROLE_SUPPORT.csv' for n in cases]
    elif name=='integrity':roots=['integrity','tables/ROLE_OVERLAP.csv','tables/WITHIN_ROLE_DUPLICATES.csv','tables/NEAR_DUPLICATE_REVIEW.csv','tables/TRAIN_IMAGE_OVERLAP.csv']
    elif name=='designs':roots=['designs']
    elif name=='preflight':roots=['preflight','tables/FEASIBILITY_PREFLIGHT.csv','tables/FEASIBILITY_CASE_SUMMARY.csv']
    elif name.startswith('infer-'):
        role={'infer-source':'Source','infer-cal':'Cal','infer-eval':'Eval'}[name]
        roots=['cache/PACK_'+role.upper()+'_INDEX.json']+[f'cache/matched/{n}/{role}' for n in cases]
        if role in {'Source','Cal'}:roots += [f'cache/detector_diagnostics/{n}/{role}' for n in cases]+[f'diagnostics/detector_baselines/{n}/{role}' for n in cases]
        if role in {'Source','Cal'}:roots += [f'embeddings/{n}/{role}.npz' for n in cases]+[f'embeddings/{n}/{role}.meta.json' for n in cases]
    elif name=='freeze-tasks':roots=['tasks']
    elif name=='fit':roots=['proxies']
    elif name=='evaluate':roots=[f'tables/{n}' for n in cases]
    elif name=='oracle':roots=['tables/oracle','diagnostics/oracle']
    elif name=='historical':roots=['tables/historical']
    elif name=='semantics':roots=['tables/validation']
    elif name in {'calibration','calibration-pilot'}:
        prefix='CALIBRATION_FULL' if name=='calibration' else 'CALIBRATION_PILOT'
        roots=[f'tables/statistics/{prefix}.csv',f'tables/statistics/{prefix}_SCOPE.json']
    elif name=='figures':roots=['figures']
    elif name=='report':roots=['report']
    else:raise ValueError(name)
    outputs={}
    for root in roots:
        p=run/root
        for f in ([p] if p.is_file() else p.rglob('*') if p.exists() else []):
            if f.is_file():outputs[f.relative_to(run).as_posix()]=sha(f)
    return outputs


def _stage(run,conf,name,func):
    receipt=run/'receipts'/(name+'.json')
    if receipt.exists():
        old=read(receipt)
        if old['protocol_sha']!=read(run/'protocol.json')['contract_sha']:raise RuntimeError('Stage protocol changed')
        if old['output_sha256'] and all((run/p).is_file() and sha(run/p)==digest for p,digest in old['output_sha256'].items()):
            print('VERIFIED COMPLETED STAGE '+name,flush=True);return
        raise RuntimeError('Completed stage outputs changed: '+name)
    func();outputs=_outputs(run,conf,name)
    if not outputs:raise RuntimeError('Stage produced no auditable outputs: '+name)
    write_json(receipt,{'stage':name,'protocol_sha':read(run/'protocol.json')['contract_sha'],'output_sha256':outputs})


def main(argv=None):
    aliases={'experiments':'evaluate'}
    parser=argparse.ArgumentParser(description='V14.1 fixed-bank evaluation; training is not supported')
    parser.add_argument('stage',choices=['doctor','plan','all','infer','experiments','historical-figures','calibration-pilot',*STAGES])
    parser.add_argument('--config',type=Path,default=ROOT/'configs/paper1.json')
    parser.add_argument('--run-id',default='paper1_v141_clean')
    args=parser.parse_args(argv);conf=configuration(args.config)
    if args.stage=='doctor':
        result=doctor(conf);print(json.dumps(result,ensure_ascii=False,indent=2));return 0 if result['passed'] else 2
    if args.stage=='plan':
        print(json.dumps({'run':str(run_path(args.run_id)),'case_roles':{n:c.get('study_role') for n,c in conf['cases'].items()},
            'budgets':conf['budgets'],'feature_mode':conf['feature_mode'],'regimes':conf['regimes'],
            'primary_case':conf['primary_case'],'primary_comparison':conf['primary_comparison'],'statistics':conf.get('statistics'),
            'manual_execution_order':[s for s in STAGES if s!='historical' or not conf.get('raw_bank',{}).get('enabled')],
            'bank_status':'pending_training' if any(m.get('status')=='pending_training' for ms in conf['models'].values() for m in ms) else 'registered',
            'training_enabled':False,'execution_started':False,
            'cost_warning':'Full preflight, CV, inference, bootstrap and calibration require substantial resources; this command only prints a plan.'},ensure_ascii=False,indent=2));return 0
    if conf.get('raw_bank',{}).get('enabled') and args.stage in {'historical','historical-figures'}:
        raise ValueError('Historical material is disabled in the native-data bank protocol')
    if args.stage=='historical-figures':
        from .historical import render_saved_evidence
        render_saved_evidence();return 0
    if args.stage in {'all','infer','infer-source','infer-cal','infer-eval','fit','evaluate','experiments','oracle'}:
        from .bank_rebuild import require_ready_registry
        require_ready_registry(conf['models'])
    run=run_path(args.run_id)
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','8');os.environ.setdefault('MKL_NUM_THREADS','8');os.environ['PYTHONDONTWRITEBYTECODE']='1'
    with run_lock(run):
        freeze_run(run,conf)
        from .datasets import prepare
        from .integrity import audit_images
        from .designs import generate_designs
        from .preflight import run_preflight
        from .inference_phases import infer_role,freeze_tasks
        from .fitting import fit_all_cases
        from .experiments import run_all_cases
        from .historical import replay
        from .oracle import run_oracle
        from .validation import audit_semantics,microcases
        from .calibration import run_calibration
        from .figures import build_figures
        from .reporting import build_report
        commands={'prepare':lambda:prepare(run,conf),'integrity':lambda:audit_images(run,conf['paths']),
            'designs':lambda:generate_designs(run,conf),'preflight':lambda:run_preflight(run,conf),
            'infer-source':lambda:infer_role(run,conf,'Source'),'freeze-tasks':lambda:freeze_tasks(run,conf),
            'infer-cal':lambda:infer_role(run,conf,'Cal'),'fit':lambda:fit_all_cases(run,conf),
            'infer-eval':lambda:infer_role(run,conf,'Eval'),'evaluate':lambda:run_all_cases(run,conf),
            'historical':lambda:replay(run,conf),'oracle':lambda:run_oracle(run,conf),
            'semantics':lambda:audit_semantics(run,conf),'calibration-pilot':lambda:run_calibration(run,conf,True),
            'calibration':lambda:run_calibration(run,conf,False),'figures':lambda:build_figures(run,conf),
            'report':lambda:build_report(run,conf)}
        prerequisites={'integrity':'PREPARED.json','designs':'integrity/IMAGE_MANIFEST.json','preflight':'designs',
            'infer-source':'preflight/COMPLETE.json','freeze-tasks':'cache/PACK_SOURCE_INDEX.json',
            'infer-cal':'tasks','fit':'cache/PACK_CAL_INDEX.json','infer-eval':'proxies/FROZEN_PROXIES.json',
            'evaluate':'cache/PACK_EVAL_INDEX.json','oracle':'cache/PACK_EVAL_INDEX.json',
            'historical':'PREPARED.json','semantics':'cache/PACK_EVAL_INDEX.json','figures':'proxies/FROZEN_PROXIES.json'}
        stages=[s for s in STAGES if s!='historical' or not conf.get('raw_bank',{}).get('enabled')]
        selected=stages if args.stage=='all' else ['infer-source','freeze-tasks','infer-cal','fit','infer-eval'] if args.stage=='infer' else [aliases.get(args.stage,args.stage)]
        if args.stage=='all':write_csv(run/'tables/validation/PREFLIGHT_MICROCASES.csv',microcases())
        for stage in selected:
            dep=prerequisites.get(stage)
            if dep and not (run/dep).exists():raise RuntimeError('Missing stage prerequisite: '+dep)
            _stage(run,conf,stage,commands[stage])
        if args.stage=='all':write_json(run/'COMPLETE.json',{'complete':True,'protocol_sha':read(run/'protocol.json')['contract_sha'],
            'training_enabled':False,'scientific_claim':'execution completion is not evidence of effect, coverage or publication acceptance'})
    return 0


if __name__=='__main__':raise SystemExit(main())
