"""Scientific and operational regressions; fixtures only, no detector training."""
import json
from pathlib import Path
import numpy as np
import pytest
from paper1.io import ROOT,read,write_json,write_csv


def test_zero_prediction_is_valid_but_zero_GT_is_unevaluable():
    from paper1.evaluation import match
    from paper1.metrics import weighted_ap
    ds={'images':[{'id':1,'width':32,'height':32}], 'categories':[{'id':1,'name':'x'}],
        'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[0,0,5,5],'area':25,'iscrowd':0}]}
    pack=match(ds,[])
    assert weighted_ap(pack,[1.])['evaluable'] and weighted_ap(pack,[1.])['ap']==0
    assert not weighted_ap(pack,[0.])['evaluable']


def test_primary_statistical_significance_does_not_imply_practical_success():
    from paper1.statistics import primary_decision
    row={'metric':'Gap','point_difference':-.08,'finite_Eval_paired_t_p_two_sided':1e-8,'finite_Eval_paired_t_upper':-.07}
    result,_=primary_decision([row],{'primary_endpoints':['Gap'],'minimum_practical_improvement_AP':{'Gap':.1}},'independent_confirmation_verified')
    assert result['statistical_improvement'] and not result['practical_improvement_supported']
    assert not result['scientific_success']
    row.update(point_difference=-.3,finite_Eval_paired_t_upper=-.2)
    result,_=primary_decision([row],{'primary_endpoints':['Gap'],'minimum_practical_improvement_AP':{'Gap':.1}})
    assert result['practical_improvement_supported'] and not result['scientific_success']


def test_no_observed_regret_signal_does_not_force_a_test_switch():
    from paper1.statistics import endpoint_observability,paired_t_interval
    assert endpoint_observability(np.zeros(20),np.zeros(20))['status']=='no_observed_contrast'
    assert paired_t_interval(np.zeros(20))['p_two_sided']==1
    assert np.isnan(paired_t_interval(np.ones(20))['p_two_sided'])


def test_low_group_correction_is_a_recorded_baseline_fallback():
    from paper1.strategies import cal_residual_shrinkage
    proxy={'a':30.,'b':20.};direct={'a':5.,'b':50.}
    a,b,meta=cal_residual_shrinkage({},direct,proxy,np.arange(2),['g1','g2'],[1],17)
    assert a==proxy and b==proxy and meta['status']=='too_few_cal_groups'
    assert meta['fallback']=='Controlled_J' and not meta['correction_evaluable']


def test_common_score_shift_cannot_change_gap_or_selection():
    from paper1.metrics import bank_utility
    task=[{'id':'bank','candidates':['a','b']}];target={'a':10.,'b':9.}
    x,_=bank_utility({'a':5.,'b':6.},target,task)
    y,_=bank_utility({'a':25.,'b':26.},target,task)
    assert x['Gap']==y['Gap'] and x['Regret']==y['Regret']


def test_fcos_decoder_keeps_small_box_area_and_gradients():
    import torch
    from paper1.training_safety import Float32LinearCoder
    from torchvision.ops import generalized_box_iou_loss
    rel=torch.full((1,4),.01,dtype=torch.bfloat16,requires_grad=True)
    boxes=Float32LinearCoder().decode(rel,torch.tensor([[508.,508.,516.,516.]]))
    assert boxes.dtype==torch.float32 and (boxes[:,2:]>boxes[:,:2]).all()
    generalized_box_iou_loss(boxes,torch.tensor([[506.,506.,518.,518.]]),reduction='sum').backward()
    assert rel.grad.abs().sum()>0


def test_zero_AP_model_cannot_pass_quality_gate():
    from paper1.training_safety import quality_check,job_runtime
    result=quality_check({'mAP50_95':0.,'predictions':0,'per_class_AP':{'1':0.}})
    assert not result['passed'] and 'no_valid_detections' in result['reasons']
    runtime=read(ROOT/'configs/train_bank.json')
    assert job_runtime(runtime,{'architecture':'FCOS'})['precision']=='float32'
    assert max(job_runtime(runtime,{'architecture':'FasterRCNN'})['physical_batch_candidates'])<=2


def test_new_execution_and_readonly_boundaries(tmp_path):
    from paper1.contracts import assert_new_execution,assert_not_readonly
    with pytest.raises(ValueError):assert_new_execution(ROOT.parent/'V14/training_runs/old',ROOT)
    with pytest.raises(PermissionError):assert_not_readonly(tmp_path/'data/x',[tmp_path/'data'])
    config=read(ROOT/'configs/train_bank.json');assert not config['training_authorized']
    assert all(m['weights_sha256'] is None for ms in read(ROOT/'configs/models.json').values() for m in ms)


def test_retry_exhaustion_is_failure_not_registration(tmp_path,monkeypatch):
    import paper1.training_queue as queue
    run=tmp_path/'training_runs/test';run.mkdir(parents=True)
    write_json(run/'CONTROL.json',{'action':'run'})
    write_json(run/'models/job/progress.json',{'physical_batch':4})
    execution={'runtime':{'minimum_free_disk_GB':0,'maximum_job_restarts':0,'cpu_threads':1,
                          'auto_register_completed_bank':False},'job_order':['job']}
    class FailedWorker:
        pid=123456;returncode=42
        def __init__(self,*args,**kwargs):pass
        def poll(self):return self.returncode
    monkeypatch.setattr(queue,'ROOT',tmp_path);monkeypatch.setattr(queue,'verify_execution',lambda p:execution)
    monkeypatch.setattr(queue.subprocess,'Popen',FailedWorker);monkeypatch.setattr(queue,'gpu_status',lambda:{})
    assert queue.run_queue(run)==1
    assert read(run/'QUEUE_STATUS.json')['status']=='retry_limit_exceeded'


def test_detection_baseline_features_require_actual_predictions():
    from paper1.detector_baselines import bos_score,pcr_scores
    box=np.array([[0,0,10,10]],float)
    assert bos_score((box,[1]),(box,[1]))==1
    assert bos_score((box,[1]),(box,[2]))==0
    assert np.isnan(bos_score((np.empty((0,4)),[]),(np.empty((0,4)),[])))
    values=pcr_scores(np.r_[box,box],np.array([.9,.4]),np.array([1,1]))
    assert np.isfinite(values).all() and values[1]>0


def test_detection_meta_regression_retains_partial_image_coverage():
    from paper1.evaluation import match
    from paper1.detector_baselines import fit_predict
    n=20
    ds={'images':[{'id':i,'width':32,'height':32} for i in range(n)],'categories':[{'id':1,'name':'x'}],
        'annotations':[{'id':i,'image_id':i,'category_id':1,'bbox':[0,0,5,5],'area':25,'iscrowd':0} for i in range(n)]}
    preds=[{'image_id':i,'category_id':1,'bbox':[0,0,5,5],'score':.9} for i in range(n)]
    pack=match(ds,preds);features=np.linspace(.2,.9,n)[:,None];features[::4]=np.nan
    value,meta=fit_predict(features,features,pack,[str(i) for i in range(n)],[1],np.arange(n),draws=12)
    assert np.isfinite(value) and meta['Cal_diagnostic_image_coverage']==.75
    assert meta['missingness_coverage_is_regression_covariate']


def test_source_near_tie_tasks_never_use_Eval():
    from paper1.tasks import build_source_only_competitive_tasks
    specs=[{'id':x,'arch':x,'size':640} for x in ['a','b','c']]
    scores={'a':10.,'b':10.5,'c':30.}
    tasks=build_source_only_competitive_tasks(specs,scores,scores,scores)
    near=[t for t in tasks if t['type']=='source_defined_near_tie']
    assert len(near)==1 and near[0]['candidates']==['a','b'] and near[0]['Eval_used_to_define_task'] is False


def test_group_limit_never_splits_a_single_sequence():
    from paper1.raw_preparation import _subsample_by_groups
    data={'images':[{'id':i,'group_id':'one_sequence'} for i in range(10)],'annotations':[],'categories':[]}
    assert len(_subsample_by_groups(data,3,17,'test')['images'])==10


def test_preflight_failure_blocks_inference(tmp_path):
    from paper1.preflight import verify_preflight
    from paper1.io import identity
    config={'cases':{},'preflight':{'require_primary_intervention':True}}
    write_json(tmp_path/'preflight/COMPLETE.json',{'configuration_sha':identity(config),'primary_intervention_gate':{'passed':False}})
    with pytest.raises(RuntimeError,match='Primary intervention'):verify_preflight(tmp_path,config)


def test_persistent_zero_output_is_not_ordinary_convergence():
    from paper1.training_safety import development_health
    history=[{'epoch':ep,'TrainDev_mAP50_95':0.,'predictions':0} for ep in [1,5,10,15,20]]
    assert development_health(history[:3])['passed']
    assert not development_health(history)['passed']
    history[-1]['TrainDev_mAP50_95']=.2;history[-1]['predictions']=10
    assert development_health(history)['passed']


def test_confirmed_scene_relation_is_merged_before_splitting(tmp_path):
    from PIL import Image
    from paper1.bank_rebuild import link_components
    images=[]
    for name,color in [('a.png',20),('b.png',230)]:
        file=tmp_path/name;Image.new('RGB',(32,32),(color,color,color)).save(file)
        images.append({'id':len(images)+1,'file_name':str(file),'width':32,'height':32,'group_id':name})
    _,relations=link_components({'exdark':{'images':images}},workers=1,
        relations=[{'dataset':'exdark','left':'a.png','right':'b.png'}])
    assert images[0]['group_id']==images[1]['group_id']
    assert relations[0]['action']=='declared_same_scene_grouped_before_role_split'


def test_report_includes_classic_baseline_even_when_it_is_better(tmp_path):
    from paper1.reporting import build_report
    write_csv(tmp_path/'tables/case/MAIN_SUMMARY.csv',[
        {'budget':256,'regime':'R','method':'Controlled_J','Gap_mean':2,'Regret_mean':1},
        {'budget':256,'regime':'R','method':'IPF_Marginal','Gap_mean':1,'Regret_mean':0}])
    out=build_report(tmp_path,{'cases':{'case':{}}})
    text=(out/'RESULTS_AND_DISCUSSION.md').read_text(encoding='utf-8')
    assert 'IPF_Marginal' in text and 'Controlled_J' in text
    assert read(out/'REPORT_MANIFEST.json')['all_available_baselines_included']


def test_native_readonly_cache_never_materializes_a_missing_image(tmp_path):
    import io,zipfile
    from paper1.raw_sources import _member_image
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w') as z:z.writestr('images/a.png',b'not-used')
    memory.seek(0);destination=tmp_path/'readonly_missing'
    with zipfile.ZipFile(memory) as z:
        with pytest.raises(FileNotFoundError,match='Read-only'):_member_image(z,'images/a.png',destination,read_only=True)
    assert not destination.exists()


def test_inference_OOM_retry_commits_each_image_only_once(tmp_path,monkeypatch):
    import torch
    import paper1.inference as inference
    from paper1.io import sha
    weight=tmp_path/'fake_weight';weight.write_bytes(b'synthetic-unit-fixture')
    monkeypatch.setattr(inference,'ROOT',tmp_path)
    monkeypatch.setattr(inference,'load_model',lambda *a:object())
    calls=[]
    def predict(model,paths,spec,config,device):
        calls.append(len(paths))
        if len(paths)>1:raise torch.cuda.OutOfMemoryError('synthetic OOM before batch commit')
        return [(np.array([[0.,0.,5.,5.]],np.float32),np.array([.9]),np.array([1]))]
    monkeypatch.setattr(inference,'_predict_batch',predict)
    spec={'id':'unit','architecture':'FCOS','input_size':640,'weights':str(weight),'weights_sha256':sha(weight),'num_classes':2}
    data={'images':[{'id':i,'file_name':f'unit_{i}.png'} for i in range(1,4)]}
    config={'device':'cpu','batch':4,'score_floor':.001,'nms_iou':.5,'max_det':100,'precision':'float32'}
    raw,_=inference.infer_raw(tmp_path,data,spec,{'dataset_root':str(tmp_path),'prediction_cache_root':str(tmp_path/'cache')},config,'unit_content','unit/Source')
    assert raw['image_ids'].tolist()==[1,2,3] and raw['offsets'].tolist()==[0,1,2,3]
    assert raw['actual_batch_sizes'].tolist()==[1,1,1] and calls[:2]==[3,2]


def test_failed_ultralytics_resume_preserves_previous_attempt(tmp_path,monkeypatch):
    import sys,types
    import paper1.training as training
    run=tmp_path/'training_runs/unit';folder=run/'models/job';project=folder/'old_attempt'
    last=project/'train/weights/last.pt';last.parent.mkdir(parents=True);last.write_bytes(b'unit-checkpoint')
    sentinel=project/'keep_this';sentinel.write_text('preserve',encoding='utf-8')
    write_json(folder/'ULTRALYTICS_ACTIVE.json',{'project':str(project)})
    class FakeDetector:
        def __init__(self,*args,**kwargs):pass
        def add_callback(self,*args):pass
        def train(self,**kwargs):
            assert kwargs['resume'] is True
            raise RuntimeError('synthetic failed resume')
    monkeypatch.setitem(sys.modules,'ultralytics',types.SimpleNamespace(YOLO=FakeDetector,RTDETR=FakeDetector))
    monkeypatch.setattr(training,'ROOT',tmp_path)
    monkeypatch.setattr(training,'export_ultralytics_dataset',lambda *a,**kw:tmp_path/'unused.yaml')
    runtime={'precision':'float32','device':'cpu','ultralytics_batch_yolo':1,'ultralytics_workers':0}
    job={'id':'job','corpus':'unit','architecture':'YOLO11s','recipe':{'epochs':2,'effective_batch_images':1},
         'training_data':'unused','development_data':'unused','category_ids':[1]}
    with pytest.raises(RuntimeError,match='synthetic failed resume'):
        training._run_ultralytics_job(run,{'runtime':runtime,'execution_sha256':'unit'},job)
    assert sentinel.read_text(encoding='utf-8')=='preserve' and last.read_bytes()==b'unit-checkpoint'


def test_detector_baselines_fit_role_paired_inference_and_report(tmp_path,monkeypatch):
    """Bug #1 & Bug #6: fit_role is Source, PCR/BoS enter paired Holm contrasts and report tables."""
    import pandas as pd
    from paper1 import experiments,detector_baselines
    from paper1.cli import configuration
    from paper1.io import cache_write
    from paper1.permissions import write_bank_provenance
    from paper1.designs import generate_designs
    from paper1.preflight import run_preflight
    from paper1.reporting import build_report
    raw_conf=read(ROOT/'configs/paper1.json')
    assert raw_conf['detector_evaluation_baselines']['fit_role']=='Source'

    conf=configuration(ROOT/'configs/paper1.json')
    conf.update(budgets=[4],primary_budget=4,design_replicates=3,bootstrap_draws=12,workers=1,
        feature_baselines=False,group_cal_cv=False,numerical_check_reps=1,primary_regime='S',
        primary_case='tiny_det',regimes={'S':conf['regimes']['S']})
    conf['preflight']['require_primary_intervention']=False
    conf['detector_evaluation_baselines'].update(enabled=True,meta_fit_min_groups=6,meta_fit_draws=16)
    conf['cases']={'tiny_det':{'bank':'tiny_det','panel':[1],'source_map':{'1':1},'target_map':{'1':1},'target_prediction_map':{'1':1}}}
    conf['models']={'tiny_det':[
        {'id':'fr0','architecture':'FasterRCNN','input_size':640,'weights_sha256':'test-only','weights':'never_loaded','output_category_ids':[1]},
        {'id':'fr1','architecture':'FasterRCNN','input_size':640,'weights_sha256':'test-only','weights':'never_loaded','output_category_ids':[1]},
        {'id':'y0','architecture':'YOLO11n','input_size':640,'weights_sha256':'test-only','weights':'never_loaded','output_category_ids':[1]}]}
    n_imgs=12
    for role in ['Source','Cal','Eval']:
        ds={'images':[{'id':i+1,'width':100,'height':100,'group_id':f'{role}_{i}','ignore_regions':[]} for i in range(n_imgs)],
            'categories':[{'id':1,'name':'toy'}],
            'annotations':[{'id':i+1,'image_id':i+1,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0} for i in range(n_imgs)]}
        write_json(tmp_path/'datasets/tiny_det'/(role+'.json.gz'),ds)
    write_json(tmp_path/'integrity/IMAGE_MANIFEST.json',{'tiny_det':{r:'test-only' for r in ['Source','Cal','Eval']}})
    for mid,offset in [('fr0',0.0),('fr1',0.15)]:
        for role in ['Source','Cal']:
            dest=detector_baselines.diagnostic_path(tmp_path,'tiny_det',role,mid)
            feats=np.column_stack([np.linspace(.2+offset,.8+offset,n_imgs),np.linspace(.3,.9,n_imgs),np.linspace(.4+offset,.95,n_imgs)])
            cache_write(dest,{'fixture':True},{'image_ids':np.arange(1,n_imgs+1),'features':feats})

    def infer_stub(run,ds,spec,paths,config,content,tag):
        n=len(ds['images']);j={'fr0':0,'fr1':1,'y0':2}[spec['id']]
        boxes=np.tile([0,0,10,10],(n,1)).astype(float)
        boxes[np.arange(n)%(j+2)==0,0]=50
        raw={'image_ids':np.arange(1,n+1),'offsets':np.arange(n+1),'bbox':boxes,'score':np.linspace(.99,.5,n),'category':np.ones(n,int)}
        p=run/'fake_raw'/tag/(spec['id']+'.npz');cache_write(p,{'test_fixture':True,'tag':tag,'model':spec['id']},raw);return raw,p
    import paper1.inference_phases as phases,paper1.integrity as integrity
    monkeypatch.setattr(phases,'infer_raw',infer_stub)
    monkeypatch.setattr(detector_baselines,'collect',lambda *a,**kw:{'status':'verified_cached'})
    monkeypatch.setattr(integrity,'verify_image_manifest',lambda *a:None)
    write_bank_provenance(tmp_path,conf);generate_designs(tmp_path,conf);run_preflight(tmp_path,conf)
    experiments.infer_cases(tmp_path,conf);experiments.run_case(tmp_path,conf,'tiny_det')

    summary_path=tmp_path/'tables/tiny_det/DETECTOR_BASELINE_SUMMARY.csv'
    paired_path=tmp_path/'tables/tiny_det/DETECTOR_BASELINE_PAIRED_INFERENCE.csv'
    assert summary_path.is_file() and paired_path.is_file()
    summary=pd.read_csv(summary_path);paired=pd.read_csv(paired_path)
    assert {'Controlled_J','Controlled_M','PCR','BoS'}<=set(summary.method)
    assert summary.loc[summary.method=='PCR','Gap_mean'].notna().all()
    assert summary.loc[summary.method=='BoS','Gap_mean'].notna().all()
    assert {'Controlled_J - PCR','Controlled_J - BoS','Controlled_M - PCR','Controlled_M - BoS','PCR - BoS','Controlled_J - Controlled_M'}<=set(paired.contrast)
    assert 'Holm_detector_baseline_p' in paired.columns
    assert (paired.family_role=='secondary_detector_baseline_contrast').all()

    report_dir=build_report(tmp_path,conf)
    report_md=(report_dir/'RESULTS_AND_DISCUSSION.md').read_text(encoding='utf-8')
    assert '### Detection AutoEval Baselines (Shared Torchvision Subset)' in report_md
    assert '#### Paired Contrasts on Shared Torchvision Subset (Secondary Holm Family)' in report_md
    assert 'PCR' in report_md and 'BoS' in report_md
    manifest=read(report_dir/'REPORT_MANIFEST.json')
    assert str(Path('tables/tiny_det/DETECTOR_BASELINE_SUMMARY.csv')) in manifest['input_sha256']
    assert str(Path('tables/tiny_det/DETECTOR_BASELINE_PAIRED_INFERENCE.csv')) in manifest['input_sha256']


def test_calibration_verification_artifact_unlocks_decision_without_mutating_config(tmp_path):
    """Bug #2: executable signed artifact unlocks test_calibration_verified while unsigned drafts stay blocked."""
    from paper1.statistics import summarize_calibration_verification,primary_decision
    from paper1.calibration import run_calibration
    from paper1.cli import configuration
    cal_csv=tmp_path/'CALIBRATION_FULL.csv'
    write_csv(cal_csv,[
        {'procedure':'Gap_paired_t_finite','score_regime':'separated','coverage':.95,'true_point_null_rejection_rate':.05},
        {'procedure':'Gap_paired_t_finite','score_regime':'overlap','coverage':.93,'true_point_null_rejection_rate':.07},
        {'procedure':'Gap_paired_t_finite','score_regime':'finite_source_reweight','coverage':.94,'true_point_null_rejection_rate':.06},
    ])
    draft=summarize_calibration_verification(cal_csv)
    assert draft['all_rows_within_tolerance'] is True and draft['verified'] is False and draft['status']=='awaiting_signoff'
    signed=summarize_calibration_verification(cal_csv,signed_off_by='independent_auditor')
    assert signed['all_rows_within_tolerance'] is True and signed['verified'] is True and signed['status']=='verified'

    bad_csv=tmp_path/'CALIBRATION_BAD.csv'
    write_csv(bad_csv,[{'procedure':'Gap_paired_t_finite','score_regime':'overlap','coverage':.80,'true_point_null_rejection_rate':.20}])
    bad=summarize_calibration_verification(bad_csv,signed_off_by='independent_auditor')
    assert bad['all_rows_within_tolerance'] is False and bad['verified'] is False and bad['status']=='coverage_below_tolerance'

    stats_cfg={'primary_endpoints':['Gap'],'minimum_practical_improvement_AP':{'Gap':.1},'approximate_inference_calibration_verified':False}
    row={'metric':'Gap','point_difference':-.3,'finite_Eval_paired_t_p_two_sided':1e-6,'finite_Eval_paired_t_upper':-.2}
    res_draft,_=primary_decision([row],stats_cfg,'independent_confirmation_verified',calibration_verification=draft)
    assert res_draft['test_calibration_verified'] is False and res_draft['scientific_success'] is False
    res_signed,_=primary_decision([row],stats_cfg,'independent_confirmation_verified',calibration_verification=signed)
    assert res_signed['test_calibration_verified'] is True
    assert res_signed['calibration_verification_source']=='artifact'
    assert res_signed['scientific_success'] is True
    assert stats_cfg['approximate_inference_calibration_verified'] is False  # Frozen protocol config untouched

    conf=configuration(ROOT/'configs/paper1.json')
    conf['calibration'].update(pilot_outer=2,pilot_bootstrap=8,groups=[16],target_mixes=[.7],Cal_designs=3,score_modes=['separated'])
    run_calibration(tmp_path,conf,pilot=True)
    pilot_draft=read(tmp_path/'tables/statistics/CALIBRATION_PILOT_VERIFICATION_DRAFT.json')
    assert pilot_draft['verified'] is False and pilot_draft['signed_off_by'] is None


def test_quality_gate_separates_zero_gt_unsupported_class_from_nonfinite_supported_ap():
    """Bug #3: distinguish unsupported zero-GT classes from broken NaN AP on supported classes."""
    from paper1.training_safety import quality_check
    from paper1.training import _score_traindev_predictions
    zero_gt_metrics={'mAP50_95':25.0,'predictions':10,'per_class_AP':{'1':25.0,'2':float('nan')},'per_class_gt':{'1':10,'2':0}}
    strict=quality_check(zero_gt_metrics)
    assert not strict['passed'] and 'missing_fixed_class_support_or_nonfinite_AP' in strict['reasons']
    assert 'nonfinite_supported_class_AP' not in strict['reasons'] and strict['unsupported_classes']==['2']

    relaxed=quality_check(zero_gt_metrics,{'maximum_unsupported_class_fraction':.5})
    assert relaxed['passed'] and relaxed['unsupported_classes']==['2']

    broken_supported={'mAP50_95':25.0,'predictions':10,'per_class_AP':{'1':25.0,'2':float('nan')},'per_class_gt':{'1':10,'2':5}}
    fail_broken=quality_check(broken_supported,{'maximum_unsupported_class_fraction':.5})
    assert not fail_broken['passed'] and 'nonfinite_supported_class_AP' in fail_broken['reasons']

    ds={'images':[{'id':1,'width':32,'height':32}],'categories':[{'id':1,'name':'a'},{'id':2,'name':'b'}],
        'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[0,0,5,5],'area':25,'iscrowd':0}]}
    scored=_score_traindev_predictions(ds,[{'image_id':1,'category_id':1,'bbox':[0,0,5,5],'score':.9}],[1,2],640,'FasterRCNN')
    assert scored['per_class_gt']=={'1':1,'2':0}


def test_p01_vram_config_oom_retry_clears_stale_batch_and_free_vram_guard(tmp_path,monkeypatch):
    """P0-1: gpu_memory_fraction=0.85, OOM retry clears stale progress batch, select_resources enforces free-VRAM cap."""
    import sqlite3,torch
    import paper1.training_queue as queue
    import paper1.training as training
    tb_cfg=read(ROOT/'configs/train_bank.json')
    assert tb_cfg['gpu_memory_fraction']==pytest.approx(0.85)
    assert tb_cfg['training_authorized'] is False

    # 1) OOM retry in training_queue: attempt 0 fails at batch 4 -> attempt 1 gets --batch-limit 2 with stale batch cleared -> attempt 2 gets --batch-limit 1 and succeeds.
    run=tmp_path/'training_runs/p01_retry';run.mkdir(parents=True)
    write_json(run/'CONTROL.json',{'action':'run'})
    execution={'runtime':{'minimum_free_disk_GB':0,'maximum_job_restarts':2,'cpu_threads':1,
                          'auto_register_completed_bank':False,'physical_batch_candidates':[4,2,1]},'job_order':['job']}
    seen_limits=[];stale_cleared=[]
    class FakeWorker:
        pid=222222
        def __init__(self,cmd,*args,**kwargs):
            limit=int(cmd[cmd.index('--batch-limit')+1]) if '--batch-limit' in cmd else None
            seen_limits.append(limit)
            prog_path=run/'models/job/progress.json'
            if len(seen_limits)==1:
                write_json(prog_path,{'physical_batch':4,'error':'oom_at_4'})
                self.returncode=42
            elif len(seen_limits)==2:
                cur=read(prog_path) if prog_path.exists() else {}
                stale_cleared.append('physical_batch' not in cur and 'error' not in cur)
                # Simulate OOM during resource probe before writing physical_batch
                self.returncode=42
            else:
                write_json(run/'receipts/job.json',{'training_completed':True,'physical_batch':limit})
                self.returncode=0
        def poll(self):return self.returncode
    monkeypatch.setattr(queue,'ROOT',tmp_path);monkeypatch.setattr(queue,'verify_execution',lambda p:execution)
    monkeypatch.setattr(queue.subprocess,'Popen',FakeWorker);monkeypatch.setattr(queue,'gpu_status',lambda:{})
    assert queue.run_queue(run)==0
    assert seen_limits==[None,2,1] and stale_cleared==[True]

    # 2) Free-VRAM margin check in select_resources rejects batch=2 when peak_reserved > min(free, total*frac)*0.92.
    idx_db=tmp_path/'train_idx.sqlite'
    with sqlite3.connect(idx_db) as con:
        con.execute('CREATE TABLE images (idx INT, gt_count INT, width INT, height INT)')
        con.executemany('INSERT INTO images VALUES (?,?,?,?)',[(0,5,100,100),(1,3,120,80)])
    class DummyDS:
        index=idx_db
        def __getitem__(self,key):
            return torch.zeros(3,8,8),{'boxes':torch.tensor([[0.,0.,4.,4.]]),'labels':torch.tensor([1])}
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p=torch.nn.Parameter(torch.tensor(1.0))
        def forward(self,images,targets):
            return {'loss':self.p*len(images)}
    monkeypatch.setattr(training,'construct_untrained_model',lambda job,for_training=True:DummyModel())
    monkeypatch.setattr(training,'transfer',lambda batch,device:batch)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda:None)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    # 10 GB free / 16 GB total, frac=0.85 -> vram_cap = min(10, 13.6)*0.92 = 9.2 GB
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda dev=None:(int(10*2**30),int(16*2**30)))
    peaks=iter([int(9.6*2**30),int(4.0*2**30)])  # batch=2 exceeds 9.2 GB, batch=1 fits
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:next(peaks))
    res=training.select_resources({'recipe':{'effective_batch_images':4}},DummyDS(),
        {'device':'cpu','precision':'float32','gpu_memory_fraction':0.85,'physical_batch_candidates':[2,1],'max_data_workers':0})
    assert res['physical_batch']==1
    assert res['probe_measurements'][0]['status']=='exceeds_free_vram_margin'
    assert res['probe_measurements'][1]['status']=='fit'
