"""Role meanings and fixed-bank invariants; this package never trains detectors."""
from pathlib import Path
from .io import ROOT, read, write_json, write_csv, identity

ROLE_NAMES = {'Source': 'ProxySource', 'Cal': 'TargetCalPool', 'Eval': 'TargetEval'}
ROLE_ACCESS = {
    'TrainCore': ['fresh_detector_training_only'],
    'TrainDev': ['checkpoint_selection', 'development_quality_gate'],
    'ProxySource': ['metadata_fit', 'proxy_scoring', 'source_task_definition'],
    'TargetCalPool': ['metadata_fit', 'proxy_scoring', 'policy_selection'],
    'TargetEval': ['final_evaluation', 'explicit_oracle_diagnostics'],
}


def bank_identity(config):
    return identity(config['models'])


def write_bank_provenance(run, config):
    rows = []
    seen = set()
    for bank, models in config['models'].items():
        for spec in models:
            key = (bank, spec['id'])
            if key in seen:
                raise ValueError('Duplicate model identity')
            seen.add(key)
            declared = spec.get('provenance', {})
            rows.append({'bank': bank, 'model': spec['id'], 'architecture': spec['architecture'],
                         'weights_sha256': spec['weights_sha256'], 'input_size': spec['input_size'],
                         'training_data': declared.get('training_data', 'unknown_not_verified'),
                         'training_group_manifest': declared.get('training_group_manifest', 'unknown_not_verified'),
                         'initialization': declared.get('initialization', 'unknown_not_verified'),
                         'seed': declared.get('seed'), 'checkpoint': declared.get('checkpoint', spec['id']),
                         'training_recipe': declared.get('training_recipe', 'historical_fixed_asset_not_retrained'),
                         'label_protocol': declared.get('label_protocol', 'unknown_not_verified'),
                         'overlap_status': declared.get('overlap_status', 'upstream_training_content_not_fully_verified'),
                         'fixed_across_proxy_methods': True})
    write_csv(Path(run)/'tables/BANK_PROVENANCE.csv', rows)
    write_json(Path(run)/'BANK_LOCK.json', {'bank_sha': bank_identity(config), 'models': config['models'],
               'training_enabled': False, 'study': 'fixed_detector_bank_evaluation_and_selection'})
    write_json(Path(run)/'ROLE_PERMISSIONS.json', {'legacy_to_explicit': ROLE_NAMES,
               'roles': ROLE_ACCESS, 'Eval_allowed_in_fit': False, 'training_enabled': False})
    write_json(Path(run)/'ACCESS_LEDGER.json',{'case_history':{n:{'metadata_preflight_access':'recorded_in_prior_review','prior_Eval_AP_access':'unknown_requires_explicit_record'} for n in config['cases']},'independent_confirmation_not_inferred_from_stage_order':True})


def verify_bank(run, config):
    path = Path(run)/'BANK_LOCK.json'
    if not path.exists() or read(path)['bank_sha'] != bank_identity(config):
        raise RuntimeError('Fixed bank lock missing or changed')
    if config.get('training_enabled', False):
        raise ValueError('Training is outside the fixed-bank experiment')


def audit_declared_training_groups(run, config, core_vd_groups, ai_core_groups):
    """Known local training groups checked; public/upstream unknown stays unknown."""
    rows = []
    for name, case in config['cases'].items():
        # Public COCO bank: local train2017 membership is not inferred from val IDs.
        known = core_vd_groups if case['bank'] in {'aerial', 'visdrone32'} else ai_core_groups if case['bank']=='aitod' else None
        for role in ['Source', 'Cal', 'Eval']:
            ds = read(Path(run)/'datasets'/name/(role+'.json.gz'))
            groups = {str(im['group_id']) for im in ds['images']}
            overlap = len(groups & set(known)) if known is not None else None
            rows.append({'case': name, 'role': ROLE_NAMES[role], 'known_training_shared_groups': overlap,
                         'status': 'known_local_group_overlap' if overlap else 'known_local_groups_disjoint' if known is not None else 'training_groups_unknown',
                         'scope': 'operational_groups_only; upstream_pretraining_and_unconfirmed_content_unknown'})
    write_csv(Path(run)/'tables/TRAIN_TARGET_OVERLAP.csv', rows)
    if any(r['known_training_shared_groups'] for r in rows):
        raise RuntimeError('Known training group overlaps evaluation roles; rebuild split/bank')
