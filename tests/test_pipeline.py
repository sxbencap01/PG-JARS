"""Small synthetic integration test, isolated from actual paper datasets/results."""
from pathlib import Path
import numpy as np
from paper1.io import write_json,save_npz,read,cache_write
from paper1 import experiments
from paper1.cli import configuration
from paper1.io import ROOT
from paper1.calibration import ap_from_rate,exact_design_truth

def test_minimal_end_to_end_without_gpu(tmp_path,monkeypatch):
    conf=configuration(ROOT/'configs/paper1.json');conf.update(budgets=[4],primary_budget=4,design_replicates=2,bootstrap_draws=12,workers=2,
        feature_baselines=False,group_cal_cv=False,numerical_check_reps=1,primary_regime='S',primary_case='tiny',regimes={'S':conf['regimes']['S']})
    conf['preflight']['require_primary_intervention']=False
    conf['cases']={'tiny':{'bank':'tiny','panel':[1],'source_map':{'1':1},'target_map':{'1':1},'target_prediction_map':{'1':1}}}
    conf['models']={'tiny':[{'id':'m'+str(j),'architecture':'YOLO11n','input_size':640,'weights_sha256':'test-only','weights':'never_loaded','output_category_ids':[1]} for j in range(3)]}
    for role in ['Source','Cal','Eval']:
        ds={'images':[{'id':i+1,'width':100,'height':100,'group_id':role+str(i),'ignore_regions':[]} for i in range(8)],
            'categories':[{'id':1,'name':'toy'}],
            'annotations':[{'id':i+1,'image_id':i+1,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0} for i in range(8)]}
        write_json(tmp_path/'datasets/tiny'/(role+'.json.gz'),ds)
    write_json(tmp_path/'integrity/IMAGE_MANIFEST.json',{'tiny':{r:'test-only' for r in ['Source','Cal','Eval']}})
    def infer_stub(run,ds,spec,paths,config,content,tag):
        n=len(ds['images']);j=int(spec['id'][1:]);boxes=np.tile([0,0,10,10],(n,1)).astype(float)
        boxes[np.arange(n)%(j+2)==0,0]=50
        raw={'image_ids':np.arange(1,n+1),'offsets':np.arange(n+1),'bbox':boxes,'score':np.linspace(.99,.5,n),'category':np.ones(n,int)}
        p=run/'fake_raw'/tag/(spec['id']+'.npz');cache_write(p,{'test_fixture':True,'tag':tag,'model':spec['id']},raw);return raw,p
    import paper1.inference_phases as phases
    monkeypatch.setattr(phases,'infer_raw',infer_stub)
    from paper1.permissions import write_bank_provenance
    from paper1.designs import generate_designs
    from paper1.preflight import run_preflight
    write_bank_provenance(tmp_path,conf);generate_designs(tmp_path,conf);run_preflight(tmp_path,conf)
    import paper1.integrity
    monkeypatch.setattr(paper1.integrity,'verify_image_manifest',lambda *args:None)
    experiments.infer_cases(tmp_path,conf);experiments.run_case(tmp_path,conf,'tiny')
    assert (tmp_path/'tables/tiny/UTILITY_BY_DESIGN.csv').exists()
    assert (tmp_path/'tables/tiny/DOSE_CORRESPONDENCE.csv').exists()
    assert (tmp_path/'tables/tiny/PAIRED_INFERENCE.csv').exists()
    assert (tmp_path/'tables/tiny/STRATUM_DIAGNOSTIC_SUMMARY.csv').exists()
    assert read(tmp_path/'tables/tiny/COMPLETE.json')['completed']
    import pandas as pd
    d=pd.read_csv(tmp_path/'tables/tiny/UTILITY_BY_DESIGN.csv');assert d.evaluable.all() and d.Gap.notna().all()
    pi=pd.read_csv(tmp_path/'tables/tiny/PAIRED_INFERENCE.csv')
    assert {'finite_Eval_EmpiricalBernstein_lower','finite_Eval_paired_t_p_two_sided','finite_Eval_Wilcoxon_HL_pseudomedian','finite_Eval_sign_flip_p'}<=set(pi.columns)
    # Resuming reuses fitted weights and predicts the identical finite-bank AP.
    before=d.copy();experiments.run_case(tmp_path,conf,'tiny');after=pd.read_csv(tmp_path/'tables/tiny/UTILITY_BY_DESIGN.csv')
    pd.testing.assert_frame_equal(before,after)
    from paper1.oracle import run_oracle
    run_oracle(tmp_path,conf)
    assert (tmp_path/'tables/oracle/ORACLE_POLICY_RESIDUALS.csv').exists()
    from paper1.validation import audit_semantics
    conf['semantics_full_cases']=['tiny'];audit_semantics(tmp_path,conf)
    assert (tmp_path/'tables/validation/FULL_EVAL_RANK_SENSITIVITY.csv').exists()
    # Render and audit real code on an explicitly synthetic, temporary fixture.
    from paper1.io import write_csv
    write_csv(tmp_path/'tables/tiny/ROLE_SUPPORT.csv',[{'role':r,'class':1,'images':8,'groups':8,'positive_GT':8,'positive_groups':8,'support_pass':True,'strict_gate_pass':True} for r in ['Source','Cal','Eval']])
    from paper1.calibration import run_calibration
    conf['calibration'].update(pilot_outer=2,pilot_bootstrap=12,groups=[16],target_mixes=[.7],Cal_designs=3,score_modes=['separated','overlap','finite_source_reweight'])
    run_calibration(tmp_path,conf,pilot=True)
    simulation=pd.read_csv(tmp_path/'tables/statistics/CALIBRATION_PILOT.csv')
    assert 'finite_source_reweight' in set(simulation.score_regime)
    assert (simulation.coverage_binomial_95_lo<=simulation.coverage).all()
    assert (simulation.coverage<=simulation.coverage_binomial_95_hi).all()
    assert np.allclose(simulation.true_point_null_rejection_rate,1-simulation.coverage)
    from paper1.figures import build_figures
    result=build_figures(tmp_path,conf)
    assert len(result)>=7
    assert read(tmp_path/'figures/EXPORT_QA.json')['automated_pass']

def test_known_truth_ap_matches_coco_grid():
    assert ap_from_rate(np.array([0,.5,1])).tolist()==[0,51/101*100,100]
    p=np.array([[10,20,30],[20,30,40],[30,40,50],[40,50,60],[50,60,70]],float)
    truth=exact_design_truth(p,np.array([20,30,40]),4,.5)
    assert np.isfinite(truth).all()

def test_overlapping_score_group_accumulation_matches_native():
    from paper1.calibration import clustered_overlap_ap,population_ap
    from paper1.evaluation import match
    from paper1.metrics import weighted_ap
    data={'images':[{'id':i,'width':100,'height':100,'ignore_regions':[]} for i in [1,2,3]],'categories':[{'id':1,'name':'toy'}],
          'annotations':[{'id':i,'image_id':i,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0} for i in [1,2,3]]}
    pred=[{'image_id':i,'category_id':1,'bbox':[0,0,10,10],'score':.6} for i in [1,2]]
    pred += [{'image_id':i,'category_id':1,'bbox':[50,50,10,10],'score':.3 if i<3 else .7} for i in [1,2,3]]
    pack=match(data,pred);mult=np.array([[1,1],[2,0],[0,2]])
    computed=clustered_overlap_ap(np.array([2,0]),np.array([2,1]),np.array([.6,.9]),np.array([.3,.7]),mult)
    expected=np.array([weighted_ap(pack,[a,a,b])['ap'] for a,b in mult])
    assert np.allclose(computed,expected,atol=1e-8)
    assert population_ap(np.array([.6]),'overlap')[0]<population_ap(np.array([.6]),'separated')[0]
