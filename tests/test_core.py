from copy import deepcopy
import numpy as np
import pytest
from paper1.evaluation import match,subset_pack,ignored_fraction
from paper1.metrics import weighted_ap,bank_utility,select_policy,proxy_losses,group_ess
from paper1.io import write_json,read,freeze_run,checked_cache,cache_write,sha
from paper1.optimization import solve,reference,capacity
from paper1.strategies import box_normalize
from paper1.statistics import group_multiplicities,paired_summary,holm
from paper1.validation import microcases
from paper1.datasets import role_audit,project,group_split

def dataset(n=4,cats=(1,)):
    return {'images':[{'id':i+1,'width':100,'height':100,'group_id':f'g{i//2}','ignore_regions':[]} for i in range(n)],
            'categories':[{'id':c,'name':str(c)} for c in cats],
            'annotations':[{'id':i+1,'image_id':i+1,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0} for i in range(n)]}

def test_microcases():assert len(microcases())==14

def test_weighted_ap_duplicates_and_missing_fixed_class():
    d=dataset(2,(1,2));p=[{'image_id':1,'category_id':1,'bbox':[0,0,10,10],'score':.9}]
    pack=match(d,p);assert not weighted_ap(pack,[1,1])['evaluable']
    assert weighted_ap(pack,[1,0],panel=[1])['ap']==pytest.approx(100)
    assert weighted_ap(pack,[0,1],panel=[1])['ap']==0
    assert weighted_ap(pack,[2,0],panel=[1])['ap']==pytest.approx(100)
    assert not weighted_ap(pack,[0,0],panel=[1])['evaluable']

def test_subset_pack_preserves_scores():
    d=dataset();p=[{'image_id':i,'category_id':1,'bbox':[0,0,10,10],'score':1-i/10} for i in range(1,5)]
    full=match(d,p);sub=subset_pack(full,[2,4]);assert sub['image_ids'].tolist()==[2,4]
    assert weighted_ap(full,[0,1,0,1])['ap']==pytest.approx(weighted_ap(sub,[1,1])['ap'])

def test_input_bins_are_half_open_native_bins_remain_official():
    d=dataset(1);d['annotations'][0].update(bbox=[0,0,8,8],area=64)
    p=match(d,[],input_size=100)
    assert p['input_0_8__c1_gt'].sum()==0
    assert p['input_8_16__c1_gt'].sum()==1
    assert p['native_small__c1_gt'].sum()==1

def test_crowd_is_not_class_independent_ignore():
    d=dataset(1,(1,2));d['annotations'][0]['iscrowd']=1
    p=match(d,[{'image_id':1,'category_id':2,'bbox':[0,0,10,10],'score':.9}])
    assert p['all__c2_fp'][0].sum()==1
    assert ignored_fraction([0,0,10,10],[[0,0,5,10],[0,0,5,10]])==.5

def test_project_retains_crowd_and_separates_unmapped():
    d=dataset(1,(1,2));d['annotations'][0]['iscrowd']=1
    result=project(d,{1:5},[5]);assert result['annotations'][0]['iscrowd']==1
    assert result['images'][0]['ignore_regions']==[]

def test_comparison_and_ties():
    task=[{'id':'t','candidates':['a','b']}]
    u,_=bank_utility({'a':35,'b':37},{'a':40,'b':42},task);assert u['Score']==5 and u['Gap']==0 and u['Regret']==0
    u,_=bank_utility({'a':37,'b':35},{'a':40,'b':42},task);assert u['Gap']==4 and u['Regret']==2
    u,_=bank_utility({'a':1,'b':1},{'a':40,'b':42},task);assert u['NonTieFlip']==0 and u['ProxyTieRate']==1 and u['NonTieSignError']==1
    u,_=bank_utility({'a':1+1e-12,'b':1},{'a':40,'b':42},task);assert u['NonTieFlip']==0 and u['ProxyTieRate']==1
    chosen,audit=select_policy({'a':1,'b':1},['b','a']);assert chosen=='b' and audit['tie_count']==2
    losses=proxy_losses({'a':{'Gap':2,'Regret':0},'b':{'Gap':0,'Regret':3}},'a');assert losses['ExcessGap']==2 and losses['ProxyRegret']==0

def test_ess_uses_group_mass():
    s=group_ess([1,1,1,1],['a','a','a','b']);assert s['image_ESS']==4 and s['group_ESS']==pytest.approx(1.6)

def test_protocol_is_immutable(tmp_path):
    a=freeze_run(tmp_path,{'B':256});before=(tmp_path/'protocol.json').read_bytes();b=freeze_run(tmp_path,{'B':256})
    assert a==b and before==(tmp_path/'protocol.json').read_bytes()
    with pytest.raises(RuntimeError):freeze_run(tmp_path,{'B':128})

def test_cache_checks_content_and_identity(tmp_path):
    p=tmp_path/'test.npz';cache_write(p,{'weights':'a'},{'x':np.arange(4)})
    assert checked_cache(p,{'weights':'a'})['x'].tolist()==list(range(4))
    with pytest.raises(RuntimeError):checked_cache(p,{'weights':'b'})
    p.write_bytes(b'corrupt')
    with pytest.raises(RuntimeError):checked_cache(p,{'weights':'a'})

def test_exact_gt_denominator():
    B=np.array([[1.,0.],[0.,3.]])
    f={'ids':np.array([1,2]),'gt':np.array([1.,3.]),'groups':np.array(['a','b']),
       'blocks':{'image_N':np.eye(2),'GT_N':B,'GT_S':B,'GT_class':B,'GT_joint':B}}
    q={k:np.array([.1,.9]) for k in f['blocks']};q['image_N']=np.array([.25,.75])
    reg={'clip':[.1,2.],'ess_ratio_min':.5,'gt_mean_relative_band':0.,'zero_share_absolute_band':.01,'marginal_tv':{k:0. for k in ['image_N','GT_N','GT_S','GT_class']}}
    s=solve(f,q,reg,2.5,0.,0.)
    assert s['status']=='feasible_verified';assert np.allclose(s['weights'],[.5,1.5],atol=1e-5)
    assert s['diagnostics']['tvs']['GT_S']<1e-6

def test_true_infeasible_not_silently_relaxed():
    B=np.ones((2,1));f={'ids':np.array([1,2]),'gt':np.ones(2),'groups':np.array(['a','b']),
        'blocks':{k:B for k in ['image_N','GT_N','GT_S','GT_class','GT_joint']}}
    q={k:np.array([1.]) for k in f['blocks']};r={'clip':[.2,5.],'ess_ratio_min':.5,'gt_mean_relative_band':.01,'zero_share_absolute_band':.01,'marginal_tv':{'GT_S':.01}}
    s=solve(f,q,r,3.,0.);assert s['weights'] is None and s['status']=='solver_reported_infeasible'

def test_box_normalization_preserves_clip_and_sum():
    w=box_normalize([1e-20,1e8,3,5],[.2,5]);assert w.min()>=.2-1e-12 and w.max()<=5+1e-12 and abs(w.sum()-4)<1e-9

def test_group_draws_keep_members_together():
    w=group_multiplicities(['a','a','b'],30,7);assert np.array_equal(w[:,0],w[:,1])

def test_estimands_are_explicit_and_no_tail_pvalue():
    a=np.array([0.,2.,4.]);b=np.zeros(3);A=np.repeat(a[:,None],100,axis=1)
    s=paired_summary(a,b,A,np.zeros_like(A),'Regret',17)
    assert s['fixed_Cal_mean_target_boot_CI']==[2.,2.]
    assert s['Cal_design_mean_joint_boot_CI'][1]>s['Cal_design_mean_joint_boot_CI'][0]
    assert 'raw_tail' not in s and s['finite_Eval_Hoeffding']['p_two_sided_bound']<=1
    assert np.allclose(holm([.01,.04]),[.02,.04])

def test_group_leakage_is_rejected():
    d=dataset(2)
    with pytest.raises(ValueError):role_audit({'Cal':d,'Eval':d},[1])

def test_operational_group_split_is_intact():
    d=dataset(10);r=group_split(d,3,3,17)
    assert {x['group_id'] for x in r['Cal']['images']}.isdisjoint({x['group_id'] for x in r['Eval']['images']})

def test_pipeline_source_is_independent():
    from paper1.integrity import static_independence
    assert static_independence()['pass']

def test_native_aitod_geometry_does_not_assume_800():
    import io,json,zipfile
    from pathlib import Path
    from paper1.io import ROOT
    root=Path(read(ROOT/'configs/paths.json')['dataset_root'])
    direct=root/'aitod/source_official/annotations_v1.zip'
    archives=list((root/'aitod').rglob('AI-TOD.zip'))
    if direct.is_file():
        with zipfile.ZipFile(direct) as z:
            parts=[json.loads(z.read(f'annotations/aitod_{split}_v1.json')) for split in ['train','val','test']]
    elif archives and zipfile.is_zipfile(archives[0]):
        with zipfile.ZipFile(archives[0]) as outer:
            with zipfile.ZipFile(io.BytesIO(outer.read('AI-TOD/annotations.zip'))) as z:
                parts=[json.loads(z.read(f'annotations/aitod_{split}_v1.json')) for split in ['train','val','test']]
    else:pytest.skip('Official AI-TOD v1 annotations unavailable')
    data={'images':[im for p in parts for im in p['images']], 'annotations':[a for p in parts for a in p['annotations']]}
    image=next(im for im in data['images'] if im['file_name'].endswith('12286.png'))
    assert image['width']==800 and image['height']==801
    bbox=next(a['bbox'] for a in data['annotations'] if a['image_id']==image['id'])
    assert bbox==[355.,338.,18.,10.]
    assert any(im['height']==797 for im in data['images'])


def test_architecture_input_geometry_and_aliases():
    from paper1.evaluation import input_resize_factors
    from paper1.raw_sources import aitod_parent
    im={'width':200,'height':100}
    assert input_resize_factors(im,100,'YOLO11n')==(.5,.5)
    assert input_resize_factors(im,100,'RTDETR_L')==(.5,1.)
    assert input_resize_factors(im,100,'FasterRCNN')==(.835,.83)
    assert aitod_parent('9999955_00000_d_0000352__0_0.png')==aitod_parent('9999955_00000_d_0000353__600_0.png')


def test_identical_images_cannot_be_independent_clusters(tmp_path):
    from PIL import Image
    from paper1.integrity import audit_images
    image=tmp_path/'same.png';Image.fromarray(np.zeros((100,100,3),np.uint8)).save(image)
    data=dataset(2)
    for i,im in enumerate(data['images']):im.update(file_name=str(image),group_id=f'different_{i}')
    write_json(tmp_path/'datasets/toy/Source.json.gz',data)
    with pytest.raises(RuntimeError,match='Identical images assigned to distinct sampling clusters'):
        audit_images(tmp_path,{'dataset_root':str(tmp_path)})

def test_nontie_nan_does_not_poison_meantask():
    tasks=[{'id':'tie_pair','candidates':['a','b']},{'id':'clear_pair','candidates':['a','c']}]
    # Target tie between a and b (diff=0.05 <= 0.10), clear gap between a and c (diff=5.0)
    u,_=bank_utility({'a':40,'b':41,'c':30},{'a':40.00,'b':40.05,'c':35.00},tasks,tie_margin=0.10)
    assert u['evaluable'] and u['nontie_evaluable_tasks']==1
    assert np.isfinite(u['NonTieFlip']) and u['NonTieFlip']==0.0

def test_high_power_finite_eval_inference():
    from paper1.statistics import empirical_bernstein_interval,paired_t_interval,wilcoxon_hodges_lehmann,sign_flip_permutation_p
    rng=np.random.default_rng(42)
    samples=rng.normal(-1.5,0.4,size=50)
    eb=empirical_bernstein_interval(samples,200.)
    pt=paired_t_interval(samples)
    whl=wilcoxon_hodges_lehmann(samples)
    sfp=sign_flip_permutation_p(samples,seed=7,max_draws=2000)
    assert eb['lower']<eb['upper'] and eb['sample_sd']>0
    assert pt['upper']<0 and pt['p_two_sided']<1e-6
    assert whl['upper']<0 and whl['p_two_sided']<1e-6 and whl['lower']<=whl['pseudomedian']<=whl['upper']
    assert sfp<0.01
    # Zero effect yields p=1
    assert paired_t_interval(np.zeros(20))['p_two_sided']==1.0
    assert sign_flip_permutation_p(np.zeros(10))==1.0

def test_fast_kmm_exact_and_nystrom():
    from paper1.strategies import kmm_weights
    rng=np.random.default_rng(123)
    for n in [80,1400]:
        X=rng.normal(0,1,(n,16));X/=np.linalg.norm(X,axis=1,keepdims=True)
        Y=rng.normal(0.3,1,(60,16));Y/=np.linalg.norm(Y,axis=1,keepdims=True)
        w,status=kmm_weights(X,Y,[0.2,5.0],seed=17)
        assert w is not None and 'feasible' in status
        assert abs(w.sum()/n-1)<1e-6 and w.min()>=0.2-1e-6 and w.max()<=5.0+1e-6

def test_stratum_and_oracle_shift_decomposition():
    from paper1.decomposition import stratum_score_diagnostics,oracle_residual_decomposition
    # Construct two synthetic datasets with different small/large shares
    ds_s={'images':[{'id':i+1,'width':200,'height':200,'ignore_regions':[]} for i in range(4)],
          'categories':[{'id':1,'name':'c1'}],
          'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0},
                         {'id':2,'image_id':2,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0},
                         {'id':3,'image_id':3,'category_id':1,'bbox':[0,0,120,120],'area':14400,'iscrowd':0},
                         {'id':4,'image_id':4,'category_id':1,'bbox':[0,0,120,120],'area':14400,'iscrowd':0}]}
    ds_t={'images':[{'id':i+1,'width':200,'height':200,'ignore_regions':[]} for i in range(4)],
          'categories':[{'id':1,'name':'c1'}],
          'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0},
                         {'id':2,'image_id':2,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0},
                         {'id':3,'image_id':3,'category_id':1,'bbox':[0,0,10,10],'area':100,'iscrowd':0},
                         {'id':4,'image_id':4,'category_id':1,'bbox':[0,0,120,120],'area':14400,'iscrowd':0}]}
    p_m1_s=match(ds_s,[{'image_id':3,'category_id':1,'bbox':[0,0,120,120],'score':.9},{'image_id':4,'category_id':1,'bbox':[0,0,120,120],'score':.9}])
    p_m2_s=match(ds_s,[{'image_id':1,'category_id':1,'bbox':[0,0,10,10],'score':.9},{'image_id':3,'category_id':1,'bbox':[0,0,120,120],'score':.9}])
    p_m1_t=match(ds_t,[{'image_id':4,'category_id':1,'bbox':[0,0,120,120],'score':.9}])
    p_m2_t=match(ds_t,[{'image_id':1,'category_id':1,'bbox':[0,0,10,10],'score':.9}])
    specs=[{'id':'m1','architecture':'YOLO11n'},{'id':'m2','architecture':'RTDETR_L'}]
    s_rows,m_rows,sum_rows=stratum_score_diagnostics('toy',{'m1':p_m1_s,'m2':p_m2_s},{'m1':p_m1_t,'m2':p_m2_t},[1],specs)
    assert len(m_rows)==2 and all(r['identity_residual']<1e-10 for r in m_rows)
    assert len(sum_rows)==1 and sum_rows[0]['n_architectures']==2
    od=oracle_residual_decomposition('toy','Natural',{'m1':50.,'m2':40.},{'m1':45.,'m2':42.},{'m1':43.,'m2':41.},{'m1':38.,'m2':44.},[{'id':'t','candidates':['m1','m2']}],specs)
    assert od['oracle_identity_max_err']<1e-10

def test_new_sota_input_resize_geometry():
    from paper1.evaluation import input_resize_factors
    im={'width':200,'height':100}
    for arch in ['YOLOv9c','YOLOv10m','YOLO12s']:
        assert input_resize_factors(im,100,arch)==(.5,.5)
    for arch in ['FCOS','RetinaNet']:
        assert input_resize_factors(im,100,arch)==(.835,.83)
