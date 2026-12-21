"""Scientific-contract regressions. All inference is synthetic; no training."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
from paper1.io import ROOT, read, write_json, cache_write, identity
from paper1.cli import configuration
from paper1.features import build
from paper1.weights import box_normalize, image_bounds
from paper1.strategies import fit_candidates, kmm_weights
from paper1.optimization import reference
from paper1.designs import generate_designs, load_designs, get_design
from paper1.permissions import write_bank_provenance
from paper1.preflight import run_preflight, necessary_bounds


@pytest.fixture
def toy_run(tmp_path, monkeypatch):
    conf=configuration(ROOT/'configs/paper1.json')
    conf['preflight']['require_primary_intervention']=False
    conf.update(budgets=[4,8],primary_budget=8,primary_regime='S',primary_case='tiny',
                design_replicates=2,external_design_replicates=2,bootstrap_draws=12,workers=1,
                numerical_check_reps=1,independent_solver_check_reps=0,feature_baselines=True,
                group_cal_cv=True,regimes={'S':conf['regimes']['S']})
    conf['cases']={'tiny':{'bank':'tiny','panel':[1],'source_map':{'1':1},'target_map':{'1':1},'target_prediction_map':{'1':1}}}
    # Synthetic feature checks use mocked embeddings, outside the raw-data protocol.
    conf['raw_bank']={'enabled':False}
    conf['paths'].update(feature_weights='synthetic_not_loaded',feature_weights_sha256='synthetic_embedding_identity')
    conf['models']={'tiny':[{'id':f'm{j}','architecture':'YOLO11n','input_size':640,
                            'weights_sha256':f'never_loaded_{j}','weights':'never_loaded','output_category_ids':[1]} for j in range(3)]}
    for role in ['Source','Cal','Eval']:
        ds={'paper1_role':{'Source':'ProxySource','Cal':'TargetCalPool','Eval':'TargetEval'}[role],
            'images':[{'id':i+1,'width':100,'height':100,'group_id':role+str(i//2),'ignore_regions':[]} for i in range(16)],
            'categories':[{'id':1,'name':'toy'}],
            'annotations':[{'id':i+1,'image_id':i+1,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0} for i in range(12)]}
        write_json(tmp_path/'datasets/tiny'/(role+'.json.gz'),ds)
    write_json(tmp_path/'integrity/IMAGE_MANIFEST.json',{'tiny':{r:'synthetic_content_only' for r in ['Source','Cal','Eval']}})
    import paper1.inference_phases as phases
    import paper1.integrity as integrity
    def stub(run,ds,spec,paths,config,content,tag):
        if tag.endswith('/Eval'):
            assert (run/'proxies/FROZEN_PROXIES.json').exists()
        n=len(ds['images']);j=int(spec['id'][1:]);boxes=np.tile([0,0,10,10],(n,1)).astype(float)
        boxes[np.arange(n)%(j+2)==0,0]=50
        raw={'image_ids':np.arange(1,n+1),'offsets':np.arange(n+1),'bbox':boxes,'score':np.linspace(.99,.1,n),'category':np.ones(n,int)}
        p=run/'fake_raw'/tag/(spec['id']+'.npz');cache_write(p,{'synthetic':True,'tag':tag,'model':spec['id']},raw)
        return raw,p
    monkeypatch.setattr(phases,'infer_raw',stub)
    monkeypatch.setattr(phases,'frozen_embeddings',lambda run,ds,*a:np.eye(4)[np.arange(len(ds['images']))%4])
    monkeypatch.setattr(integrity,'verify_image_manifest',lambda *a:None)
    write_bank_provenance(tmp_path,conf);generate_designs(tmp_path,conf);run_preflight(tmp_path,conf)
    return tmp_path,conf


def test_zero_normalization_preserves_zero_and_rejects_missing_support():
    assert np.allclose(box_normalize([0.,1.,3.],[0.,5.]),[0.,.75,2.25])
    assert np.array_equal(box_normalize([1.,0.,0.,0.,0.],[0.,5.]),[5.,0.,0.,0.,0.])
    with pytest.raises(ValueError,match='support'):
        box_normalize([0.,0.,1.],[0.,2.])
    with pytest.raises(ValueError):box_normalize([0.,0.],[0.,5.])


def test_background_only_floor_does_not_drop_positive_floor():
    f={'ids':np.arange(3),'gt':np.array([0.,1.,2.])}
    lo,hi=image_bounds(f,{'clip':[.2,5.],'zero_weight_rule':'background_only'})
    assert lo.tolist()==[0.,.2,.2] and hi.tolist()==[5.,5.,5.]


def test_empty_Cal_GT_retains_explicit_fallback_semantics():
    c=configuration(ROOT/'configs/paper1.json');c['preflight']['require_primary_intervention']=False
    ds={'images':[{'id':i,'width':100,'height':100,'group_id':str(i)} for i in range(4)],'annotations':[]}
    f=build(ds,c['feature_schema'],[1],c['feature_mode'])
    candidates,cap,_=fit_candidates(f,f,c['regimes']['S'],include_ess_ablation=True)
    assert cap['status']=='cal_no_eligible_GT'
    assert candidates['Unweighted']['fit_succeeded'] and candidates['Unweighted']['fallback']=='none'
    for name,entry in candidates.items():
        assert entry['deployed_policy']=='Unweighted'
        if name!='Unweighted':
            assert not entry['fit_succeeded'] and entry['fitted_weight_sha'] is None


def test_unmatched_joint_support_falls_back_without_background_inflation():
    c=configuration(ROOT/'configs/paper1.json');c['preflight']['require_primary_intervention']=False
    def data(width):
        return {'images':[{'id':i,'width':width,'height':100,'group_id':str(i)} for i in range(4)],
                'annotations':[{'image_id':i,'category_id':1,'bbox':[0,0,10,10]} for i in range(3)]}
    source=build(data(640),c['feature_schema'],[1],'coarse_RNS')
    cal=build(data(1280),c['feature_schema'],[1],'coarse_RNS')
    cand,_,_=fit_candidates(source,cal,c['regimes']['S'])
    entry=cand['JointIW']
    assert entry['fallback']=='Unweighted' and 'unsupported_target_mass' in entry['message']
    assert np.array_equal(entry['weights'],np.ones(4)) and not entry['fitted_weights_available']


def test_voc_inclusive_single_pixel_and_shift(tmp_path):
    from paper1.datasets import native_voc2007
    base=tmp_path/'VOC';(base/'Annotations').mkdir(parents=True);(base/'JPEGImages').mkdir()
    (base/'JPEGImages/one.jpg').write_bytes(b'only_adapter_identity_no_decode')
    xml='''<annotation><filename>one.jpg</filename><size><width>20</width><height>20</height></size>
    <object><name>person</name><difficult>0</difficult><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
    <object><name>car</name><difficult>1</difficult><bndbox><xmin>5</xmin><ymin>6</ymin><xmax>5</xmax><ymax>6</ymax></bndbox></object></annotation>'''
    (base/'Annotations/one.xml').write_text(xml)
    ds=native_voc2007({'dataset_root':str(tmp_path),'voc2007_dir':'VOC'})
    assert ds['annotations'][0]['bbox']==[0,0,10,10]
    assert ds['annotations'][1]['bbox']==[4,5,1,1]
    assert ds['annotations'][1]['paper1_ignore']==1 and ds['annotations'][1]['iscrowd']==0


def test_descriptive_partition_preserves_native_boundary():
    from paper1.evaluation import match
    ds={'images':[{'id':1,'width':100,'height':100}], 'categories':[{'id':1,'name':'x'}],
        'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[0,0,32,32],'area':1024,'iscrowd':0}]}
    p=match(ds,[])
    assert p['native_small__c1_gt'].sum()==p['native_medium__c1_gt'].sum()==1
    assert p['stratum_small__c1_gt'].sum()==0 and p['stratum_medium__c1_gt'].sum()==1


def test_confirmed_relations_merge_transitively_before_split():
    from paper1.grouping import apply_confirmed_groups
    from paper1.datasets import group_split
    ds={'images':[{'id':i,'file_name':name,'group_id':'g'+str(i)} for i,name in enumerate(['a.jpg','b.jpg','c.jpg','d.jpg'],1)],'annotations':[]}
    rel={'pairs':[{'dataset':'x','left':a,'right':b,'confirmed':True,'evidence':'test_review'} for a,b in [('a.jpg','b.jpg'),('b.jpg','c.jpg')]]}
    ds=apply_confirmed_groups(ds,'x',rel)
    assert len({i['group_id'] for i in ds['images'][:3]})==1
    roles=group_split(ds,1,1,17)
    assert {i['group_id'] for i in roles['Cal']['images']}.isdisjoint({i['group_id'] for i in roles['Eval']['images']})


def test_hl_small_n_and_ties_do_not_claim_exact_finite_CI():
    from paper1.statistics import wilcoxon_hodges_lehmann
    result=wilcoxon_hodges_lehmann([1.,2.])
    assert np.isnan(result['lower']) and result['p_two_sided']==.5
    assert result['CI_status']=='insufficient_n_for_finite_95CI'
    result=wilcoxon_hodges_lehmann([0.]*18+[1.,1.])
    assert np.isnan(result['lower']) and result['CI_status']=='ties_or_zeros_exact_CI_unavailable'


def test_bdd_necessary_bound_without_gpu():
    source={'ids':np.arange(2500),'gt':np.r_[np.ones(339),np.zeros(2161)],
            'blocks':{'GT_joint':np.tile([1.,0.],(2500,1))}}
    cal={'ids':np.arange(256),'gt':np.ones(256),'blocks':{'GT_joint':np.tile([0.,1.],(256,1))}}
    c=configuration(ROOT/'configs/paper1.json');c['preflight']['require_primary_intervention']=False;r=c['regimes']['R_sensitivity']
    b=necessary_bounds(source,cal,r)
    assert b['clip_min_zero_share']==pytest.approx(.322)
    assert b['zero_band_necessary_failure'] and b['unsupported_target_joint_mass']==1.


def test_designs_nested_shared_immutable_and_CV_group_isolation(toy_run):
    run,c=toy_run;payload=load_designs(run,'tiny')
    for rep in [0,1]:
        small=get_design(run,'tiny',4,rep);large=get_design(run,'tiny',8,rep)
        assert set(small['image_ids'])<=set(large['image_ids'])
        groups=[im['group_id'] for im in read(run/'datasets/tiny/Cal.json.gz')['images']]
        if large['cv_fold_indices']:
            a,b=large['cv_fold_indices'];selected=large['indices']
            assert {groups[selected[i]] for i in a}.isdisjoint({groups[selected[i]] for i in b})
    before=identity(payload);generate_designs(run,c)
    assert identity(load_designs(run,'tiny'))==before
    modified=deepcopy(c);modified['seed']+=1
    with pytest.raises(RuntimeError):generate_designs(run,modified)


def test_fit_cannot_read_Eval_and_evaluate_cannot_fit(toy_run,monkeypatch):
    run,c=toy_run
    import paper1.inference_phases as phases
    import paper1.fitting as fitting
    phases.infer_role(run,c,'Source');phases.freeze_tasks(run,c);phases.infer_role(run,c,'Cal')
    original=fitting.read
    def guarded(path):
        if Path(path).name=='Eval.json.gz' or ('matched' in Path(path).parts and 'Eval' in Path(path).parts):
            raise AssertionError('Eval leaked into fit')
        return original(path)
    monkeypatch.setattr(fitting,'read',guarded)
    fitting.fit_all_cases(run,c);fitting.verify_frozen_proxies(run,c)
    phases.infer_role(run,c,'Eval')
    import paper1.artifacts as artifacts
    def forbidden(*a,**kw):raise AssertionError('Evaluation attempted refitting')
    monkeypatch.setattr(artifacts,'_fit_cached',forbidden)
    import paper1.optimization as optimization
    monkeypatch.setattr(optimization,'solve',forbidden)
    from paper1.experiments import run_case
    run_case(run,c,'tiny')
    assert (run/'tables/tiny/PRIMARY_FAMILY.csv').exists()
    assert (run/'tables/tiny/SELECTION_RISK_SUMMARY.csv').exists()
    import pandas as pd
    ledger=pd.read_csv(run/'tables/tiny/SELECTOR_LEDGER.csv')
    assert (ledger.groupby(['budget','rep']).cal_sha.nunique()==1).all()
    family=pd.read_csv(run/'tables/tiny/PRIMARY_FAMILY.csv')
    assert set(family.primary_test)=={'paired_t'} and 'Holm_primary_p' in family
    assert 'Holm_Wilcoxon_p' not in family


def test_frozen_artifact_and_bank_mutation_rejected(toy_run):
    run,c=toy_run
    from paper1.inference_phases import infer_cases
    from paper1.fitting import verify_frozen_proxies
    infer_cases(run,c)
    changed=deepcopy(c);changed['models']['tiny'][0]['weights_sha256']='changed'
    with pytest.raises(RuntimeError,match='bank'):verify_frozen_proxies(run,changed)
    record=get_design(run,'tiny',8,0)
    p=run/'proxies/tiny/image/B8/r000/S/proxy.json';d=read(p);d['proxy_scores']['Unweighted']['m0']+=1;write_json(p,d)
    with pytest.raises(RuntimeError,match='artifact'):verify_frozen_proxies(run,c)


def test_cli_disallows_training_and_plan_does_not_execute(tmp_path):
    c=read(ROOT/'configs/paper1.json');c['training_enabled']=True;p=tmp_path/'bad.json';write_json(p,c)
    with pytest.raises(ValueError,match='training'):configuration(p)
    from paper1.cli import main
    with pytest.raises(SystemExit):main(['train'])
    assert main(['plan','--run-id','not_created_by_plan'])==0
    assert not (ROOT/'runs/not_created_by_plan').exists()


def test_source_stage_receipt_does_not_bind_mutable_combined_index(tmp_path):
    from paper1.cli import _stage
    write_json(tmp_path/'protocol.json',{'contract_sha':'synthetic'})
    calls=[]
    def write():
        calls.append(1);write_json(tmp_path/'cache/PACK_SOURCE_INDEX.json',{'source':'immutable'})
    c={'cases':{}}
    _stage(tmp_path,c,'infer-source',write)
    write_json(tmp_path/'cache/PACK_INDEX.json',{'Cal':'new_phase'})
    _stage(tmp_path,c,'infer-source',write)
    assert len(calls)==1


def test_production_fitter_simulation_small_pilot_only(tmp_path):
    from paper1.calibration import run_calibration
    c=configuration(ROOT/'configs/paper1.json');c['preflight']['require_primary_intervention']=False
    c['calibration'].update(pilot_outer=2,pilot_bootstrap=8,groups=[4],target_mixes=[.7],
                            Cal_designs=6,budget=4,score_modes=['pipeline_metadata_reweight'])
    run_calibration(tmp_path,c,pilot=True)
    import pandas as pd
    d=pd.read_csv(tmp_path/'tables/statistics/CALIBRATION_PILOT.csv')
    assert set(d.score_regime)=={'pipeline_metadata_reweight'}
    assert d.simulation_only.all() and not d.general_coverage_claim.any()


def test_known_training_content_overlap_is_rejected(tmp_path):
    from paper1.integrity import audit_training_content
    from paper1.io import sha
    im=tmp_path/'train.png';im.write_bytes(b'same_known_training_image')
    write_json(tmp_path/'training/KNOWN_IMAGES.json',{'banks':{'tiny':[{'file':str(im),'group_id':'train'}]}})
    write_json(tmp_path/'PREPARED.json',{'cases':[{'case':'test','bank':'tiny'}]})
    for role in ['Source','Cal','Eval']:
        write_json(tmp_path/'integrity/test'/(role+'.json'),[{'sha256':sha(im) if role=='Eval' else role}])
    with pytest.raises(RuntimeError,match='Training/evaluation'):audit_training_content(tmp_path)


def test_auxiliary_stratum_identity_is_not_claimed_to_equal_global_AP():
    from paper1.evaluation import match
    from paper1.decomposition import stratum_score_diagnostics
    ds={'images':[{'id':1,'width':200,'height':200}], 'categories':[{'id':1,'name':'x'}],
        'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0},
                       {'id':2,'image_id':1,'category_id':1,'bbox':[0,0,100,100],'area':10000,'iscrowd':0}]}
    pred=[{'image_id':1,'category_id':1,'bbox':b,'score':s} for b,s in
          [([0,0,10,10],.9),([150,150,10,10],.8),([0,0,100,100],.7)]]
    pack=match(ds,pred);_,rows,_=stratum_score_diagnostics('test',{'m':pack},{'m':pack},[1],[{'id':'m','architecture':'YOLO11n'}])
    row=rows[0]
    assert row['stratum_weighted_Source_AP']==pytest.approx(100.)
    assert row['Source_COCO_all_AP']==pytest.approx(83.49834983498349)
    assert row['metric_scope']=='GT_weighted_stratum_AP_not_COCO_all_AP'


def test_corrected_annotations_rematch_shared_predictions_in_new_run(tmp_path):
    from paper1.inference_phases import matching_cache
    from paper1.metrics import weighted_ap
    from paper1.io import sha
    raw={'image_ids':np.array([1]),'offsets':np.array([0,1]),'bbox':np.array([[0,0,10,10]],float),
         'score':np.array([.9]),'category':np.array([1])}
    rp=tmp_path/'shared/predictions.npz';cache_write(rp,{'synthetic':True},raw);before=sha(rp)
    ds={'images':[{'id':1,'width':20,'height':20}], 'categories':[{'id':1,'name':'x'}],
        'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[1,1,9,9],'area':81,'iscrowd':0}]}
    spec={'id':'m','architecture':'YOLO11n','input_size':640};settings={'max_det':100,'score_floor':.001,'ignore_mode':'none'}
    _,old=matching_cache(tmp_path/'old',ds,raw,rp,spec,{1:1},[1],'case/Source',settings)
    fixed=deepcopy(ds);fixed['annotations'][0].update(bbox=[0,0,10,10],area=100)
    with pytest.raises(RuntimeError,match='identity'):
        matching_cache(tmp_path/'old',fixed,raw,rp,spec,{1:1},[1],'case/Source',settings)
    _,new=matching_cache(tmp_path/'new',fixed,raw,rp,spec,{1:1},[1],'case/Source',settings)
    assert weighted_ap(old,[1])['ap']<weighted_ap(new,[1])['ap']==pytest.approx(100.)
    assert sha(rp)==before


def test_raw_cache_reused_across_runs_and_semantic_changes(tmp_path,monkeypatch):
    import torch
    from PIL import Image
    import paper1.inference as inf
    from paper1.io import sha
    image=tmp_path/'image.png';Image.new('RGB',(20,20)).save(image)
    weight=tmp_path/'dummy_weight.bin';weight.write_bytes(b'stub_no_training')
    spec={'id':'m','architecture':'FasterRCNN','input_size':20,'weights':str(weight),'weights_sha256':sha(weight),'output_category_ids':[1],'num_classes':2}
    ds={'images':[{'id':1,'file_name':str(image),'width':20,'height':20}]};loads=[]
    def load(*args):
        loads.append(1)
        return lambda tensors:[{'boxes':torch.tensor([[0.,0.,10.,10.]]),'scores':torch.tensor([.9]),'labels':torch.tensor([1])} for _ in tensors]
    monkeypatch.setattr(inf,'load_model',load)
    conf={**read(ROOT/'configs/paper1.json')['inference'],'device':'cpu','batch':1}
    paths={'dataset_root':str(tmp_path),'prediction_cache_root':str(tmp_path/'shared')}
    _,a=inf.infer_raw(tmp_path/'run1',ds,spec,paths,conf,sha(image),'Source')
    _,b=inf.infer_raw(tmp_path/'run2',ds,{**spec,'provenance':{'new_audit_note':True}},paths,{**conf,'ignore_mode':'none'},sha(image),'Cal')
    assert a==b and len(loads)==1
    inf.infer_raw(tmp_path/'run3',ds,spec,paths,{**conf,'max_det':conf['max_det']+1},sha(image),'Eval')
    assert len(loads)==2
