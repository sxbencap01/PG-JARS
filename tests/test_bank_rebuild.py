"""New-bank v2 lineage regressions (6 architectures, 4 resolutions, ignore-aware retention)."""
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from paper1.io import ROOT,read,write_json,identity
import paper1.bank_rebuild as bank


def test_new_registry_counts_runs_not_resolutions():
    models=read(ROOT/'configs/models.json')
    cfg=bank.settings()
    assert set(models)=={'coco','aerial','aitod'}
    expected_runs=len(cfg['architectures'])*len(cfg['training_seeds'])
    expected_cfgs=expected_runs*len(cfg['inference_resolutions'])
    for specs in models.values():
        assert len(specs)==expected_cfgs
        assert {s['architecture'] for s in specs}==set(cfg['architectures'])
        assert {s['input_size'] for s in specs}==set(cfg['inference_resolutions'])
        assert len({s['weights'] for s in specs})==expected_runs
        assert len({s['training_run_id'] for s in specs})==expected_runs
        assert {s['provenance']['seed'] for s in specs}==set(cfg['training_seeds'])
        assert all(s['weights_sha256'] is None and s['status']=='pending_training' for s in specs)
        assert all(s['provenance']['initialization']=='random_from_scratch' for s in specs)


def test_torchvision_from_scratch_uses_groupnorm():
    import torch.nn as nn
    for arch in ['FasterRCNN','FCOS','RetinaNet']:
        spec={'architecture':arch,'num_classes':11,'input_size':640,'seed':17,'norm_layer':'GroupNorm'}
        model=bank.construct_untrained_model(spec,for_training=False)
        bns=[m for m in model.modules() if isinstance(m,nn.BatchNorm2d)]
        gns=[m for m in model.modules() if isinstance(m,nn.GroupNorm)]
        assert len(bns)==0 and len(gns)>0


def test_pending_registry_and_inference_refuse_inherited_fallback(tmp_path):
    from paper1.cli import main
    from paper1.inference import load_model
    models=read(ROOT/'configs/models.json')
    with pytest.raises(RuntimeError,match='pending training'):bank.require_ready_registry(models)
    with pytest.raises(RuntimeError,match='inherited weights'):load_model(models['coco'][0],'cpu',{})
    with pytest.raises(RuntimeError,match='pending training'):main(['infer-source','--run-id','pending_bank_must_not_execute'])
    assert not (ROOT/'runs/pending_bank_must_not_execute').exists()


def test_global_components_quarantine_conflicting_native_pools():
    train={'id':1,'native_split':'train2017','group_id':'same_bytes'}
    val={'id':2,'native_split':'val2017','group_id':'same_bytes'}
    result=bank.assign_roles({'coco':{'images':[train,val]}},17,bank.settings()['role_weights'])
    assert result['same_bytes']=='Quarantine'
    shared={'group_id':'shared_video','native_split':'train'}
    result=bank.assign_roles({'aitod':{'images':[shared]},'visdrone':{'images':[shared]}},17,bank.settings()['role_weights'])
    assert result['shared_video'] in {'TrainCore','TrainDev','Source'}


def test_native_content_and_visual_grouping_without_old_aliases(tmp_path):
    a=np.random.default_rng(17).integers(0,255,(32,32,3),dtype=np.uint8)
    p=tmp_path/'a.png';q=tmp_path/'b.png';Image.fromarray(a).save(p);Image.fromarray(a).save(q)
    def image(i,file):return {'id':i,'file_name':str(file),'width':32,'height':32,'group_id':'unverified_'+str(i)}
    ds={'exdark':{'images':[image(1,p),image(2,q)]}}
    rows,_=bank.link_components(ds,workers=1)
    assert rows[0]['sha256']==rows[1]['sha256']
    assert ds['exdark']['images'][0]['group_id']==ds['exdark']['images'][1]['group_id']
    assert all(im['content_sha256'] for im in ds['exdark']['images'])


def test_new_case_preparation_preserves_groups_and_never_opens_historical(tmp_path,monkeypatch):
    import paper1.raw_preparation as raw
    from paper1.cli import configuration
    conf=configuration(ROOT/'configs/paper1.json')
    conf['cases']={'coco_control':{**conf['cases']['coco_control'],'panel':[1],
        'source_map':{'1':1},'target_map':{'1':1},'target_prediction_map':{'1':1}}}
    conf['raw_bank']['role_image_limits']={'coco_control':{'Source':2}}
    conf['models']={'coco':[conf['models']['coco'][0]]}
    for pos,role in enumerate(bank.ROLES):
        ims=[];anns=[]
        for j in range(4):
            file=tmp_path/f'{role}_{j}.png';Image.new('RGB',(16,16),(pos*30+j,0,0)).save(file)
            iid=pos*10+j+1
            ims.append({'id':iid,'file_name':str(file),'width':16,'height':16,'group_id':f'{role}_g{j//2}','content_sha256':f'{role}_{j}'})
            anns.append({'id':iid,'image_id':iid,'category_id':1,'bbox':[0,0,4,4],'iscrowd':0})
        write_json(tmp_path/'native/roles/coco'/(role+'.json.gz'),{'images':ims,'annotations':anns,'categories':[{'id':1,'name':'x'}]})
    write_json(tmp_path/'native/COMPLETE.json',{'synthetic':True})
    monkeypatch.setattr(raw,'ROOT',tmp_path)
    monkeypatch.setattr(raw,'settings',lambda:{'output':'native','banks':{'coco':'coco'}})
    monkeypatch.setattr(raw,'verify_prepared',lambda *a:None)
    original=raw.read
    def guarded(path):
        assert 'inputs' not in Path(path).parts and 'archive' not in Path(path).parts
        return original(path)
    monkeypatch.setattr(raw,'read',guarded)
    raw.prepare_cases(tmp_path/'evaluation',conf)
    src=read(tmp_path/'evaluation/datasets/coco_control/Source.json.gz')
    # Group-preserving subsampling keeps complete 2-image group intact
    assert len(src['images'])==2 and len({im['group_id'] for im in src['images']})==1
    prepared=read(tmp_path/'evaluation/PREPARED.json')
    assert prepared['cases'][0]['historical_training_material_used'] is False


def test_preparation_detects_changed_role_artifact(tmp_path,monkeypatch):
    c=bank.settings();c['output']='native';monkeypatch.setattr(bank,'ROOT',tmp_path)
    write_json(tmp_path/'native/role.json',{'role':'Source'})
    from paper1.io import sha
    write_json(tmp_path/'native/COMPLETE.json',{'config_sha':identity(c),'outputs_sha256':{'role.json':sha(tmp_path/'native/role.json')}})
    bank.verify_prepared(c)
    write_json(tmp_path/'native/role.json',{'role':'Eval'})
    with pytest.raises(RuntimeError,match='artifact changed'):bank.verify_prepared(c)


def test_registration_rejects_missing_real_training_receipts(tmp_path,monkeypatch):
    c=bank.settings();c['output']='native';monkeypatch.setattr(bank,'ROOT',tmp_path)
    monkeypatch.setattr(bank,'verify_prepared',lambda *a:None)
    # Write to tmp_path so real configs/models.json is untouched
    write_json(tmp_path/'configs/models.json',{})
    bank.plan(c)
    with pytest.raises(FileNotFoundError):bank.register_completed_bank(tmp_path/'no_training_has_run',c)
