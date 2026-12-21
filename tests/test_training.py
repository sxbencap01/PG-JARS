"""Training contracts: ignore-aware pixel masking, Ultralytics export, schedules, and TrainDev isolation."""
import contextlib
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from paper1.io import ROOT,read,write_json,sha
from paper1.training_data import build_index,export_ultralytics_dataset,mask_ignore_pixels,DetectionDataset,EpochSampler
from paper1.training import learning_rate


def metadata(tmp_path,role='TrainCore'):
    file=tmp_path/f'{role}_pixels.png'
    arr=np.full((48,48,3),220,dtype=np.uint8)
    Image.fromarray(arr).save(file)
    ds={'raw_rebuild_role':role,
        'images':[{'id':1,'file_name':str(file),'width':48,'height':48,'content_sha256':sha(file),'ignore_regions':[[20,20,20,20]]}],
        'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[-1,2,12,10],'iscrowd':0},
                       {'id':2,'image_id':1,'category_id':1,'bbox':[25,25,10,10],'iscrowd':1}],
        'categories':[{'id':1,'name':'x'}]}
    path=tmp_path/(role+'.json.gz');write_json(path,ds);return path,ds


def test_ignore_masking_preserves_valid_boxes():
    rgb=np.full((40,40,3),200,dtype=np.uint8)
    masked=mask_ignore_pixels(rgb,ignore_boxes=[[10,10,30,30]],valid_boxes=[[15,15,25,25]],fill_value=114)
    assert int(masked[12,12,0])==114
    assert int(masked[20,20,0])==200
    assert int(masked[2,2,0])==200


def test_training_dataset_ignore_aware_and_deterministic(tmp_path):
    p,ds=metadata(tmp_path);index=tmp_path/'index.sqlite';record=build_index(p,index,'TrainCore',2)
    assert record['clipped_boxes']==1 and record['ignore_boxes_recorded']==2
    data=DetectionDataset(index,seed=17,training=True)
    a,ta=data[(3,0)];b,tb=data[(3,0)]
    import torch
    assert torch.equal(a,b) and torch.equal(ta['boxes'],tb['boxes'])
    assert ta['boxes'].shape==(1,4) and ta['labels'].tolist()==[1]
    assert data.__getstate__()['connection'] is None
    assert build_index(p,index,'TrainCore',2)==record


def test_training_rejects_target_roles(tmp_path):
    p,ds=metadata(tmp_path,'Eval')
    with pytest.raises(ValueError,match='cannot open'):build_index(p,tmp_path/'bad.sqlite','Eval',2)
    with pytest.raises(ValueError,match='role mismatch'):build_index(p,tmp_path/'bad.sqlite','TrainCore',2)


def test_ultralytics_export_only_accepts_train_and_dev(tmp_path):
    pt,_=metadata(tmp_path,'TrainCore');pd,_=metadata(tmp_path,'TrainDev')
    yaml_path=export_ultralytics_dataset(pt,pd,tmp_path/'yolo_ds',[1])
    assert yaml_path.exists() and (tmp_path/'yolo_ds/labels/train/img_00000001.txt').exists()
    pe,_=metadata(tmp_path,'Eval')
    with pytest.raises(ValueError,match='only TrainCore and TrainDev'):
        export_ultralytics_dataset(pt,pe,tmp_path/'bad_yolo',[1])
    # A downstream training-view repair must never alter the protected source.
    original=Path(read(pd)['images'][0]['file_name']);original_sha=sha(original)
    derived=tmp_path/'yolo_ds/images/val/img_00000001.png'
    Image.new('RGB',(48,48),(0,0,0)).save(derived)
    assert sha(original)==original_sha
    with pytest.raises(RuntimeError,match='content changed'):
        export_ultralytics_dataset(pt,pd,tmp_path/'yolo_ds',[1])


def test_sampler_resume_has_exact_epoch_coverage():
    sampler=EpochSampler(37,17);sampler.epoch=4;order=list(sampler)
    assert len(order)==37 and len(set(order))==37
    sampler.cursor=16
    assert list(sampler)==order[16:]
    sampler.epoch=5;sampler.cursor=0
    assert list(sampler)!=order and {i for _,i in sampler}==set(range(37))


def test_training_schedule_warmup_then_cosine():
    recipe={'warmup_updates':100,'warmup_start_factor':0.05,'torchvision_learning_rate':0.0002}
    assert learning_rate(0,1000,recipe)==pytest.approx(0.00001)
    assert learning_rate(100,1000,recipe)==pytest.approx(0.0002)
    assert learning_rate(1000,1000,recipe)==pytest.approx(0.0)


def test_dev_loss_preserves_batchnorm_and_does_not_backpropagate(monkeypatch):
    import torch
    import paper1.training as training
    class Toy(torch.nn.Module):
        def __init__(self):super().__init__();self.bn=torch.nn.BatchNorm1d(3)
        def forward(self,images,targets):return {'loss':self.bn(torch.stack(images)).square().mean()}
    model=Toy().train();before=model.bn.running_mean.clone()
    monkeypatch.setattr(torch.random,'fork_rng',lambda **kw:contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda,'manual_seed_all',lambda *a:None)
    runtime={'device':'cpu','precision':'float32','progress_seconds':20}
    loader=[([torch.ones(3)*10,torch.ones(3)*20],[{},{}])]
    value,_=training.development_loss(model,loader,runtime,17)
    assert np.isfinite(value) and torch.equal(before,model.bn.running_mean)
    assert model.bn.training and all(p.grad is None for p in model.parameters())
