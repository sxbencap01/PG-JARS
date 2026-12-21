"""Register official torchvision COCO-pretrained detectors as a frozen library (zero training).

Downloads only the official torchvision weight files (URLs come from torchvision's own weight enums, integrity is the
hash prefix embedded in each official file name) into assets/pretrained_v141/, then writes configs/models_pretrained.json.
Nothing is trained, and no V14 asset is used.

Scope caveat recorded in every spec: these detectors were trained on COCO train2017. COCO-based Source images must
therefore come from val2017 (never seen in training); see raw_bank.source_filters in configs/paper1_pretrained.json.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

LIBRARY = [
    ('coco_pre_fasterrcnn_v2', 'FasterRCNN', 'FasterRCNN_ResNet50_FPN_V2_Weights'),
    ('coco_pre_fcos', 'FCOS', 'FCOS_ResNet50_FPN_Weights'),
    ('coco_pre_retinanet_v2', 'RetinaNet', 'RetinaNet_ResNet50_FPN_V2_Weights'),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main():
    import torch
    import torchvision.models.detection as det
    out_dir = ROOT / 'assets/pretrained_v141'
    out_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads((ROOT / 'configs/models.json').read_text(encoding='utf-8'))['coco'][0]
    category_ids = reference['output_category_ids']
    assert len(category_ids) == 80 or len(category_ids) == 91
    specs = []
    for model_id, arch, enum_name in LIBRARY:
        weights = getattr(det, enum_name).COCO_V1
        url = weights.url
        target = out_dir / Path(url).name
        if not target.exists():
            print('downloading', url, flush=True)
            torch.hub.download_url_to_file(url, str(target), hash_prefix=Path(url).stem.split('-')[-1], progress=False)
        digest = sha256(target)
        print(model_id, target.name, digest, flush=True)
        specs.append({
            'id': model_id, 'architecture': arch, 'backend': 'torchvision', 'input_size': 800,
            'weights': target.relative_to(ROOT).as_posix(), 'weights_sha256': digest,
            'output_category_ids': list(range(1, 92)), 'num_classes': 91,
            'status': 'registered_pretrained', 'training_run_id': model_id,
            'provenance': {
                'training_data': 'COCO train2017 (official torchvision weights; upstream, not locally verified)',
                'initialization': 'official_torchvision_COCO_V1_pretrained', 'seed': None,
                'training_recipe': 'torchvision_reference_recipe_not_reproduced_locally',
                'label_protocol': 'COCO_native_91_index', 'norm_layer': 'torchvision_default',
                'source_url': url,
                'overlap_status': 'trained_on_COCO_train2017; COCO Source must use val2017 only; external targets (ExDark, VOC2007) not in COCO'}})
    (ROOT / 'configs/models_pretrained.json').write_text(json.dumps({'coco': specs}, indent=2), encoding='utf-8')
    print('wrote configs/models_pretrained.json with', len(specs), 'models')


if __name__ == '__main__':
    main()
