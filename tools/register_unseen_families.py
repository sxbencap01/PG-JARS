"""Register genuinely unseen official pretrained detector families for Stage 3 blind generalization test.

Downloads official weights into assets/pretrained_v141/ with SHA-256 verification and writes
configs/models_unseen_stage3.json. None of these architecture families participate in Stage 2 development.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

TV_UNSEEN = [
    ('unseen_ssd300_vgg16', 'SSD300_VGG16', 'SSD300_VGG16_Weights', 300),
    ('unseen_ssdlite320_mbv3', 'SSDLite320_MobileNetV3', 'SSDLite320_MobileNet_V3_Large_Weights', 320),
    ('unseen_frcnn_mbv3_fpn', 'FasterRCNN_MobileNetV3_FPN', 'FasterRCNN_MobileNet_V3_Large_FPN_Weights', 800),
    ('unseen_frcnn_mbv3_320', 'FasterRCNN_MobileNetV3_320_FPN', 'FasterRCNN_MobileNet_V3_Large_320_FPN_Weights', 320),
]

ULTRA_UNSEEN = [
    ('unseen_yolo11s_640', 'YOLO11s', 'yolo11s.pt', 640),
    ('unseen_rtdetr_l_640', 'RTDETR_L', 'rtdetr-l.pt', 640),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main():
    import torch
    import torchvision.models.detection as det

    out_dir = ROOT / 'assets/pretrained_v141'
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_coco = json.loads((ROOT / 'configs/models.json').read_text(encoding='utf-8'))['coco'][0]
    coco80_ids = list(ref_coco['output_category_ids'])

    specs = []
    for mid, arch, enum_name, img_size in TV_UNSEEN:
        weights = getattr(det, enum_name).COCO_V1
        url = weights.url
        target = out_dir / Path(url).name
        if not target.exists():
            print(f'[Stage 3 Register] downloading {url}', flush=True)
            torch.hub.download_url_to_file(url, str(target), hash_prefix=Path(url).stem.split('-')[-1], progress=False)
        digest = sha256(target)
        print(f'[Stage 3 Register] {mid} ({arch}) sha={digest[:12]}', flush=True)
        specs.append({
            'id': mid, 'architecture': arch, 'backend': 'torchvision', 'input_size': img_size,
            'weights': target.relative_to(ROOT).as_posix(), 'weights_sha256': digest,
            'output_category_ids': list(range(1, 92)), 'num_classes': 91,
            'status': 'registered_pretrained_unseen_stage3', 'training_run_id': mid,
            'provenance': {
                'training_data': 'COCO train2017 (official torchvision COCO_V1)',
                'initialization': 'official_torchvision_unseen_family',
                'source_url': url,
                'stage3_role': 'held_out_unseen_architecture_family',
            },
        })

    # Also attempt to register modern Ultralytics unseen families (CSPDarknet YOLO11s & Vision Transformer RTDETR_L)
    for mid, arch, fname, img_size in ULTRA_UNSEEN:
        target = out_dir / f'official_{fname}'
        try:
            if not target.exists():
                import urllib.request
                url = f'https://github.com/ultralytics/assets/releases/download/v8.3.0/{fname}'
                print(f'[Stage 3 Register] downloading {url}', flush=True)
                urllib.request.urlretrieve(url, str(target))
            if target.exists() and target.stat().st_size > 1_000_000:
                digest = sha256(target)
                print(f'[Stage 3 Register] {mid} ({arch}) sha={digest[:12]}', flush=True)
                specs.append({
                    'id': mid, 'architecture': arch, 'backend': 'ultralytics', 'input_size': img_size,
                    'weights': target.relative_to(ROOT).as_posix(), 'weights_sha256': digest,
                    'output_category_ids': coco80_ids, 'num_classes': 80,
                    'status': 'registered_pretrained_unseen_stage3', 'training_run_id': mid,
                    'provenance': {
                        'training_data': 'COCO train2017 (official ultralytics v8.3.0 pretrained)',
                        'initialization': 'official_ultralytics_unseen_family',
                        'stage3_role': 'held_out_unseen_architecture_family',
                    },
                })
        except Exception as exc:
            print(f'[Stage 3 Register] optional {mid} skipped ({exc})', flush=True)
            if target.exists() and target.stat().st_size < 1_000_000:
                target.unlink(missing_ok=True)

    cfg_path = ROOT / 'configs/models_unseen_stage3.json'
    cfg_path.write_text(json.dumps({'coco': specs}, indent=2), encoding='utf-8')
    print(f'[Stage 3 Register] wrote {cfg_path} with {len(specs)} unseen models', flush=True)


if __name__ == '__main__':
    main()
