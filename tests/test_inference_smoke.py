"""Local CPU forward test across Torchvision-GN and Ultralytics architectures; no target outputs inspected."""
import numpy as np
import pytest
from PIL import Image
from paper1.io import ROOT,read,sha
from paper1.inference import infer_raw
from paper1.bank_rebuild import construct_untrained_model


@pytest.mark.parametrize('arch',['FasterRCNN','FCOS','RetinaNet'])
def test_each_torchvision_gn_architecture_cpu_forward(tmp_path,arch):
    image=tmp_path/'synthetic.png';Image.fromarray(np.full((96,128,3),127,np.uint8)).save(image)
    spec={'id':f'test_{arch}','architecture':arch,'input_size':320,'num_classes':11,'output_category_ids':list(range(1,11)),
          'seed':17,'norm_layer':'GroupNorm','provenance':{'norm_layer':'GroupNorm'}}
    import torch
    model=construct_untrained_model(spec,for_training=False)
    checkpoint=tmp_path/f'{arch}_gn.pth'
    torch.save({'model_state_dict':model.state_dict()},checkpoint);del model
    spec.update(weights=str(checkpoint),weights_sha256=sha(checkpoint),status='synthetic_untrained_test')
    data={'images':[{'id':1,'file_name':str(image),'width':128,'height':96,'group_id':'synthetic'}]}
    config={**read(ROOT/'configs/paper1.json')['inference'],'device':'cpu','batch':1,'max_det':10}
    raw,path=infer_raw(tmp_path,data,spec,{'dataset_root':str(tmp_path)},config,sha(image),'synthetic_test')
    assert raw['image_ids'].tolist()==[1] and len(raw['offsets'])==2
    assert raw['bbox'].shape==(len(raw['score']),4) and len(raw['score'])<=10
    again,p2=infer_raw(tmp_path,data,spec,{'dataset_root':str(tmp_path)},config,sha(image),'another_tag')
    assert p2==path and np.array_equal(again['score'],raw['score'])


def test_frcnn_input_geometry_matches_installed_transform():
    import torch
    from torchvision.models.detection.transform import GeneralizedRCNNTransform
    from paper1.evaluation import input_resize_factors
    for w,h in [(200,100),(100,200),(800,801)]:
        transform=GeneralizedRCNNTransform(100,167,[0,0,0],[1,1,1]);transform.eval()
        resized,_=transform.resize(torch.zeros(3,h,w))
        sx,sy=input_resize_factors({'width':w,'height':h},100,'FasterRCNN')
        assert np.allclose([resized.shape[-1]/w,resized.shape[-2]/h],[sx,sy],atol=1e-12)
