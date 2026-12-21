"""Read-only data availability and clean-version audit; never trains or infers."""
from pathlib import Path
import argparse
import ast
import importlib.util
import json
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from paper1.io import read,write_json,sha


def audit():
    config=read(ROOT/'configs/paper1.json');paths=read(ROOT/'configs/paths.json');bank=read(ROOT/'configs/bank_rebuild.json')
    dataset=Path(paths['dataset_root']);checks=[]
    def check(name,passed,scope,detail=None):checks.append({'check':name,'pass':bool(passed),'scope':scope,'detail':detail})
    modules=[]
    for path in sorted((ROOT/'src/paper1').glob('*.py')):
        text=path.read_text(encoding='utf-8');tree=ast.parse(text)
        modules.append({'module':path.stem,'lines':len(text.splitlines()),'description':ast.get_docstring(tree),
            'functions':[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))],'sha256':sha(path)})
    check('all_modules_parse',True,'code')
    check('training_is_disabled',read(ROOT/'configs/train_bank.json')['training_authorized'] is False,'code')
    check('Gap_is_single_primary_endpoint',config['statistics']['primary_endpoints']==['Gap'],'code')
    check('primary_is_complete_bank',config['primary_task_scope']=='complete_bank','code')
    check('no_target_dependent_policy_routing',not config['theory']['deployable_routing'],'code')
    models=read(ROOT/'configs/models.json');unique={m['training_run_id'] for ms in models.values() for m in ms}
    check('36_independent_training_jobs_and_144_configurations',len(unique)==36 and sum(map(len,models.values()))==144,'code')
    check('no_inherited_detector_weights',all(m['weights_sha256'] is None and m['status']=='pending_training' for ms in models.values() for m in ms),'code')
    check('image_cache_is_readonly',bank.get('read_only_image_cache') is True,'code')
    for name in ['numpy','scipy','cvxpy','clarabel','pycocotools','torch','torchvision','ultralytics','pytest']:
        check('dependency_'+name,importlib.util.find_spec(name) is not None,'environment')
    check('dataset_directory',dataset.is_dir(),'data')
    specifications={
        'COCO annotations':([dataset/'COCO/source_official/annotations_trainval2017.zip'],
                            [dataset/'COCO/annotations/instances_train2017.json',dataset/'COCO/annotations/instances_val2017.json']),
        'AI-TOD native v1 annotations':([dataset/'aitod/source_official/annotations_v1.zip']+list((dataset/'aitod').rglob('AI-TOD.zip')),[]),
        'ExDark original groundtruth':([dataset/'ExDark/source_official/groundtruth.zip'],[]),
        'UAVDT native images and GT':([dataset/'UAVDT/data/UAV-benchmark-M.zip'],
            [dataset/'UAVDT/images',dataset/'UAVDT/source_official_motd/UAV-benchmark-MOTD_v1.0/GT'])}
    for split in ['train','val','test-dev']:
        specifications['VisDrone '+split]=([dataset/'visdroneTask1ObjectDetectioninImages'/f'VisDrone2019-DET-{split}.zip'],[])
    for name,(archives,direct) in specifications.items():
        valid=any(p.is_file() and zipfile.is_zipfile(p) for p in archives) or bool(direct and all(p.exists() for p in direct))
        check(name,valid,'data',{'archive_paths':[str(p) for p in archives],'restoration_required_if_missing':True})
    check('VOC native XML',any((dataset/'VOC2007/VOCdevkit/VOC2007/Annotations').glob('*.xml')),'data')
    check('raw_images_read_from_dataset_root',bank.get('image_cache_root') is None,'code')
    for name,subdir,expected in [('COCO train','COCO/coco2017_yolo/images/train2017',118287),
            ('COCO val','COCO/coco2017_yolo/images/val2017',5000),('AI-TOD train','aitod/images/train',11214),
            ('AI-TOD val','aitod/images/val',2804),('AI-TOD test','aitod/images/test',14018),
            ('UAVDT','UAVDT/images',40735),('ExDark','ExDark/ExDark',7363),
            ('VOC2007','VOC2007/VOCdevkit/VOC2007/JPEGImages',9963)]:
        count=sum(p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'} for p in (dataset/subdir).rglob('*') if p.is_file())
        check(name+' image count',count==expected,'data',{'actual':count,'expected':expected})
    result={'code_ready':all(x['pass'] for x in checks if x['scope']=='code'),
            'environment_ready':all(x['pass'] for x in checks if x['scope']=='environment'),
            'raw_data_ready':all(x['pass'] for x in checks if x['scope']=='data'),
            'checks':checks,'modules':modules,'old_results_loaded':False,'training_or_inference_executed':False}
    write_json(ROOT/'audit/WORKSPACE_READINESS.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--environment-only',action='store_true');args=parser.parse_args()
    result=audit()
    print(json.dumps({k:v for k,v in result.items() if k!='modules'},ensure_ascii=False,indent=2))
    return 0 if result['environment_ready'] and (args.environment_only or result['code_ready'] and result['raw_data_ready']) else 2


if __name__=='__main__':raise SystemExit(main())
