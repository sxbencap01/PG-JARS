import numpy as np, pytest
from pathlib import Path
from paper1.innovations import (selection_confidence_sets,budget_benefit_curves,load_uavdt_attributes,
    attribute_category,AttributeBalancer)

def _rows(noise,reps=30,seed=0):
    rng=np.random.default_rng(seed);target={'a':30.,'b':28.,'c':20.};rows=[]
    for r in range(reps):
        for m,t in target.items():
            rows.append({'case':'x','budget':64,'regime':'R','rep':r,'method':'M','model':m,'proxy_AP':t+rng.normal(0,noise),'target_AP':t})
    return rows

def test_confidence_set_small_when_proxy_precise_and_grows_with_noise():
    lo=[r for r in selection_confidence_sets(_rows(0.01)) if r['set_type']=='empirical_selection_frequency' and r['alpha']==0.1][0]
    hi=[r for r in selection_confidence_sets(_rows(5.0)) if r['set_type']=='empirical_selection_frequency' and r['alpha']==0.1][0]
    assert lo['mean_set_size']==1 and lo['coverage']==1.0
    assert hi['mean_set_size']>=lo['mean_set_size']
    assert 'no_cross_domain_coverage_guarantee' in lo['scope']

def test_tolerance_set_coverage_monotone():
    rows=[r for r in selection_confidence_sets(_rows(2.0)) if r['set_type']=='empirical_proxy_tolerance']
    cov=[r['coverage'] for r in sorted(rows,key=lambda r:r['tolerance_AP'])]
    assert cov==sorted(cov)

def test_budget_curve_recovers_power_law():
    rows=[{'case':'x','regime':'R','method':'M','budget':B,'rep':rep,'Gap':4.0*B**-0.5} for B in (64,128,256,512) for rep in range(5)]
    r=budget_benefit_curves(rows,'Gap',0.5,n_boot=50)[0]
    assert r['decay_exponent']==pytest.approx(0.5,abs=1e-6)
    assert r['required_budget']==pytest.approx((4.0/0.5)**2,rel=1e-6) and r['extrapolated']
    assert r['bootstrap_scheme']=='paired_rep_cluster_across_budgets'

def test_budget_curve_no_decay_gives_no_budget():
    rows=[{'case':'x','regime':'R','method':'M','budget':B,'rep':rep,'Gap':2.0} for B in (64,128,256) for rep in range(3)]
    assert np.isnan(budget_benefit_curves(rows,'Gap',0.1,n_boot=30)[0]['required_budget'])

def test_sequence_balanced_subsampling_covers_all_sequences():
    from paper1.raw_preparation import _subsample_by_groups
    images=[{'id':g*1000+f,'file_name':f'M{g:04d}_img{f:06d}.jpg','group_id':f'seq_{g}','width':100,'height':100}
            for g in range(11) for f in range(400)]
    ds={'images':images,'annotations':[],'categories':[]}
    sub=_subsample_by_groups(ds,500,20261201,'aerial_uavdt:Cal')
    groups={im['group_id'] for im in sub['images']}
    assert len(groups)==11 and 490<=len(sub['images'])<=505

def test_primary_decision_rejects_mismatched_calibration_protocol_sha():
    from paper1.statistics import primary_decision
    rows=[{'metric':'Gap','point_difference':-0.5,'finite_Eval_paired_t_p_two_sided':0.001,'finite_Eval_paired_t_upper':-0.2}]
    stats={'primary_endpoints':['Gap'],'primary_test':'paired_t','alpha':0.05,'minimum_practical_improvement_AP':{'Gap':0.1},'calibration_required_for_approximate_inference':True}
    cal_ver={'verified':True,'all_rows_within_tolerance':True,'signed_off_by':'reviewer','procedure':'Gap_paired_t_finite','primary_test':'paired_t','protocol_sha':'old_sha'}
    dec,_=primary_decision(rows,stats,'independent_confirmation_verified',calibration_verification=cal_ver,expected_protocol_sha='new_sha')
    assert not dec['test_calibration_verified'] and not dec['scientific_success']
    assert 'protocol_sha_mismatch' in dec['calibration_artifact_mismatch_reasons']

def test_attribute_loader_and_balance(tmp_path):
    d=tmp_path/'UAVDT/source_official_motd/M_attr/train';d.mkdir(parents=True)
    (d/'M0101_attr.txt').write_text('1,0,0,0,1,0,1,1,0,0');(d/'M0201 _attr.txt').write_text('0,1,0,0,0,1,0,0,1,1')
    cats=attribute_category(load_uavdt_attributes(tmp_path))
    assert cats['M0101']['view']=='front_view+side_view' and cats['M0201']['weather']=='night'
    src=[{'id':1,'file_name':'M0101_img000001.jpg'},{'id':2,'file_name':'M0201_img000001.jpg'}]
    ref=[{'id':9,'file_name':'M0201_img000009.jpg'}]
    bal=AttributeBalancer(src,cats)
    unw={r['attribute']:r['TV'] for r in bal.rows(None,ref)};w={r['attribute']:r['TV'] for r in bal.rows(np.array([0.,1.]),ref)}
    assert unw['weather']==pytest.approx(.5) and w['weather']==pytest.approx(0.)

def test_malformed_attribute_file_rejected(tmp_path):
    d=tmp_path/'UAVDT/source_official_motd/M_attr/train';d.mkdir(parents=True);(d/'M0101_attr.txt').write_text('1,0')
    with pytest.raises(ValueError):load_uavdt_attributes(tmp_path)
