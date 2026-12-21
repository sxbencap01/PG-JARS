"""Stage 7D: Cross-Task Generalization to Instance Segmentation (Exact Weighted COCO Mask AP).

Demonstrates that exact-denominator composition matching + cross-model residual shrinkage generalizes
beyond 2D bounding-box detection to instance segmentation (pycocotools iouType='segm' Mask AP) with zero
algorithmic changes. Uses 8 official torchvision Mask R-CNN models (V1 & V2 x 4 resolutions: 480/640/800/1024)
evaluated on disjoint Source / Cal / Eval splits of COCO instances_val2017 under a realistic clutter/scale
compositional shift.
"""
from __future__ import annotations
from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
import argparse
import gc
import io
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from paper1.io import read, write_csv, write_json, save_npz, sha
from paper1.features import build as build_features, take as feat_take
from paper1.metrics import weighted_ap, bank_utility
from paper1.strategies import fit_candidates, cal_residual_shrinkage, cal_residual_shrinkage_adaptive
from paper1.statistics import paired_t_interval

PANEL = [1, 2, 3, 4, 6, 9, 17, 18, 44, 47, 62, 67]  # Same 12-class panel as ExDark

MASK_FAMILIES = [
    ('maskrcnn_v1', 'MaskRCNN_ResNet50_FPN_Weights', 'maskrcnn_resnet50_fpn'),
    ('maskrcnn_v2', 'MaskRCNN_ResNet50_FPN_V2_Weights', 'maskrcnn_resnet50_fpn_v2'),
]
RESOLUTIONS = [480, 640, 800, 1024]


def _ensure_weights():
    import torch
    import torchvision.models.detection as det
    out_dir = ROOT / 'assets/pretrained_v141'
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for fam, enum_name, fn_name in MASK_FAMILIES:
        w_enum = getattr(det, enum_name).COCO_V1
        url = w_enum.url
        target = out_dir / Path(url).name
        if not target.exists():
            print(f'[Stage 7D] downloading {url}', flush=True)
            torch.hub.download_url_to_file(url, str(target), hash_prefix=Path(url).stem.split('-')[-1], progress=False)
        digest = sha(target)
        for res in RESOLUTIONS:
            specs.append({
                'id': f'seg_{fam}_i{res}', 'family': fam, 'fn_name': fn_name,
                'input_size': res, 'weights': target, 'weights_sha256': digest,
            })
    return specs


def _build_seg_splits(coco_ann_path: Path, img_dir: Path, seed: int = 20261206):
    """Split COCO instances_val2017 into image-disjoint Source (1500), Cal (600), Eval (1200)
    with a realistic density/scale compositional shift (Target favors cluttered/small-object scenes
    while preserving overlapping support across all bins)."""
    raw = json.loads(coco_ann_path.read_text(encoding='utf-8'))
    panel_set = set(PANEL)
    anns_by_img = defaultdict(list)
    for a in raw['annotations']:
        if int(a['category_id']) not in panel_set:
            continue
        if a['bbox'][2] <= 0 or a['bbox'][3] <= 0 or not a.get('segmentation'):
            continue
        anns_by_img[int(a['image_id'])].append(a)

    all_imgs = sorted(raw['images'], key=lambda x: int(x['id']))
    # Score each image by object clutter + small-object presence to create a smooth probabilistic shift
    rng = np.random.default_rng(seed)
    probs_tgt = []
    for im in all_imgs:
        alist = anns_by_img[int(im['id'])]
        n_obj = len(alist)
        n_small = sum(1 for a in alist if float(a.get('area', 0)) < 32.0 ** 2)
        logit = -1.1 + 0.35 * min(n_obj, 12) + 0.55 * min(n_small, 6)
        probs_tgt.append(1.0 / (1.0 + np.exp(-logit)))
    probs_tgt = np.asarray(probs_tgt, float)

    # Sample Target (1800 images: 600 Cal + 1200 Eval) without replacement weighted by probs_tgt
    p_norm = probs_tgt / probs_tgt.sum()
    tgt_ix = rng.choice(len(all_imgs), size=1800, replace=False, p=p_norm)
    tgt_set = set(tgt_ix.tolist())
    rem_ix = np.array([i for i in range(len(all_imgs)) if i not in tgt_set], int)
    # Sample Source (1500 images) inversely tilted toward sparser/larger scenes
    p_src = (1.15 - probs_tgt[rem_ix])
    p_src = np.maximum(p_src, 0.05)
    p_src /= p_src.sum()
    src_ix = rng.choice(rem_ix, size=1500, replace=False, p=p_src)

    rng.shuffle(tgt_ix)
    cal_ix, eval_ix = tgt_ix[:600], tgt_ix[600:1800]

    cats = [c for c in raw['categories'] if int(c['id']) in panel_set]

    def _make_split(indices):
        imgs = []
        anns = []
        for idx in sorted(indices.tolist()):
            im = deepcopy(all_imgs[idx])
            im['file_name'] = str(img_dir / Path(im['file_name']).name).replace('\\', '/')
            im['group_id'] = f"coco_seg:{im['id']}"
            im['ignore_regions'] = []
            imgs.append(im)
            for a in anns_by_img[int(im['id'])]:
                anns.append(deepcopy(a))
        return {'images': imgs, 'annotations': anns, 'categories': cats}

    return {'Source': _make_split(src_ix), 'Cal': _make_split(cal_ix), 'Eval': _make_split(eval_ix)}


def _match_segm_pack(dataset: dict, predictions: list, max_det: int = 100):
    """Exact COCO iouType='segm' per-image TP/FP/GT pack compatible with paper1.metrics.weighted_ap."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    images = sorted(dataset['images'], key=lambda x: int(x['id']))
    lookup = {int(im['id']): i for i, im in enumerate(images)}
    n = len(images)
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dataset
        gt.createIndex()
        dt = gt.loadRes(predictions) if predictions else COCO()
        if not predictions:
            dt.dataset = {'images': dataset['images'], 'annotations': [], 'categories': dataset['categories']}
            dt.createIndex()
        ev = COCOeval(gt, dt, 'segm')
        ev.params.imgIds = [int(im['id']) for im in images]
        ev.params.catIds = list(PANEL)
        ev.params.areaRng = [[0.0, 1e12]]
        ev.params.areaRngLbl = ['all']
        ev.params.maxDets = [max_det]
        ev.evaluate()

    pack = {'image_ids': np.array([int(im['id']) for im in images], np.int64),
            'category_ids': np.array(PANEL, np.int32)}
    by_cat = defaultdict(list)
    for row in ev.evalImgs:
        if row is not None:
            by_cat[int(row['category_id'])].append(row)

    for cid in PANEL:
        gt_counts = np.zeros(n, np.int32)
        det_img, det_score, det_tp, det_fp = [], [], [], []
        for row in by_cat[int(cid)]:
            i = lookup[int(row['image_id'])]
            gt_counts[i] = int(np.sum(~np.asarray(row['gtIgnore'], bool)))
            if len(row['dtIds']) == 0:
                continue
            sc = np.asarray(row['dtScores'], np.float32)
            dtm = np.asarray(row['dtMatches'])
            dti = np.asarray(row['dtIgnore'], bool)
            tp = ((dtm > 0) & (~dti)).astype(np.int8)
            fp = ((dtm == 0) & (~dti)).astype(np.int8)
            det_img.append(np.full(len(sc), i, np.int32))
            det_score.append(sc)
            det_tp.append(tp)
            det_fp.append(fp)
        base = f'all__c{int(cid)}_'
        pack[base + 'gt'] = gt_counts
        if det_score:
            scores = np.concatenate(det_score)
            order = np.argsort(-scores, kind='stable')
            pack[base + 'image'] = np.concatenate(det_img)[order]
            pack[base + 'tp'] = np.concatenate(det_tp, axis=1)[:, order]
            pack[base + 'fp'] = np.concatenate(det_fp, axis=1)[:, order]
        else:
            pack[base + 'image'] = np.zeros(0, np.int32)
            pack[base + 'tp'] = np.zeros((10, 0), np.int8)
            pack[base + 'fp'] = np.zeros((10, 0), np.int8)
    return pack


def _infer_segm_pack(spec: dict, dataset: dict, pack_path: Path, device: str):
    if pack_path.exists():
        with np.load(pack_path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    import torch
    import torchvision.models.detection as det
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from pycocotools import mask as mask_utils

    max_size = round(spec['input_size'] * 1.666666667)
    fn = getattr(det, spec['fn_name'])
    model = fn(weights=None, weights_backbone=None, min_size=spec['input_size'], max_size=max_size,
               box_score_thresh=0.05, box_nms_thresh=0.5, box_detections_per_img=100)
    state = torch.load(spec['weights'], map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    panel_set = set(PANEL)
    preds = []
    images = sorted(dataset['images'], key=lambda x: int(x['id']))
    try:
        for idx, im in enumerate(images, 1):
            with Image.open(im['file_name']) as pil:
                tensor = to_tensor(pil.convert('RGB')).to(device)
            with torch.inference_mode(), torch.autocast(device_type=tensor.device.type, enabled=False):
                out = model([tensor])[0]
            scores = out['scores'].detach().float().cpu().numpy()
            labels = out['labels'].detach().cpu().numpy()
            masks = out['masks'].detach().float().cpu().numpy()  # [N, 1, H, W]
            for j in range(len(scores)):
                cid = int(labels[j])
                if cid not in panel_set or float(scores[j]) < 0.05:
                    continue
                bin_m = np.asfortranarray((masks[j, 0] >= 0.5).astype(np.uint8))
                rle = mask_utils.encode(bin_m)
                rle['counts'] = rle['counts'].decode('ascii')
                preds.append({
                    'image_id': int(im['id']), 'category_id': cid,
                    'segmentation': rle, 'score': float(scores[j]),
                })
            if idx % 200 == 0 or idx == len(images):
                print(f'[Stage 7D] {spec["id"]} {idx}/{len(images)} preds={len(preds)}', flush=True)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pack = _match_segm_pack(dataset, preds, max_det=100)
    save_npz(pack_path, **pack)
    return pack


def _ap_map(packs, weights):
    out = {}
    for m, p in packs.items():
        r = weighted_ap(p, weights, area='all', panel=PANEL)
        out[m] = float(r['ap']) if r.get('evaluable') else np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--reps', type=int, default=20)
    args = ap.parse_args()

    import torch
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    ts = time.strftime('%Y%m%d_%H%M%S')
    run_id = args.run_id or f'stage7d_instance_seg_{ts}'
    out_dir = ROOT / 'runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = read(ROOT / 'configs/paths.json')
    coco_ann = Path(paths['dataset_root']) / 'COCO/annotations/instances_val2017.json'
    coco_img_dir = Path(paths['dataset_root']) / paths['coco_image_dir']
    specs = _ensure_weights()
    splits = _build_seg_splits(coco_ann, coco_img_dir, seed=20261206)

    print(f'[Stage 7D] Instance Seg splits: Source={len(splits["Source"]["images"])}, '
          f'Cal={len(splits["Cal"]["images"])}, Eval={len(splits["Eval"]["images"])}', flush=True)

    packs = {r: {} for r in ('Source', 'Cal', 'Eval')}
    for role in ('Source', 'Cal', 'Eval'):
        for sp in specs:
            p_path = out_dir / 'seg_packs' / role / f'{sp["id"]}.npz'
            packs[role][sp['id']] = _infer_segm_pack(sp, splits[role], p_path, device)

    base_conf = read(ROOT / 'configs/paper1.json')
    f_src = build_features(splits['Source'], base_conf['feature_schema'], PANEL, 'NS_only')
    f_cal = build_features(splits['Cal'], base_conf['feature_schema'], PANEL, 'NS_only')
    regime = deepcopy(base_conf['regimes']['R_sensitivity'])
    models = sorted(packs['Source'])
    task = [{'id': 'Complete_Mask_Bank', 'type': 'complete_bank', 'candidates': models}]
    target_ap = _ap_map(packs['Eval'], np.ones(len(splits['Eval']['images']), float))
    print('[Stage 7D] Target Eval Mask APs:', {k: round(v, 2) for k, v in target_ap.items()}, flush=True)

    rng = np.random.default_rng(20261206)
    n_cal = len(splits['Cal']['images'])
    summary_rows = []
    paired_rows = []

    for B in (64, 128, 256):
        methods = ['Unweighted', 'Controlled_M', 'Controlled_J', 'DirectCal', 'CalResShr_Unw', 'CalResShr_M', 'CalResidualShrinkage', 'CalResShr_Adaptive']
        vals = {m: {'Gap': [], 'Regret': [], 'Kendall_tau_b': []} for m in methods}
        j_ok = 0
        for rep in range(args.reps):
            ix = np.sort(rng.choice(n_cal, size=B, replace=False))
            sub_c = feat_take(f_cal, ix)
            cands, _, _ = fit_candidates(f_src, sub_c, regime, seed=1000 + B * 10 + rep, include_ess_ablation=False, include_extended=False)
            if cands['Controlled_J'].get('fallback') == 'none':
                j_ok += 1
            ap_u = _ap_map(packs['Source'], cands['Unweighted']['weights'])
            ap_m = _ap_map(packs['Source'], cands['Controlled_M']['weights'])
            ap_j = _ap_map(packs['Source'], cands['Controlled_J']['weights'])
            wcal = np.bincount(ix, minlength=n_cal).astype(float)
            direct = _ap_map(packs['Cal'], wcal)
            d_ok = all(np.isfinite(list(direct.values())))
            ests = {'Unweighted': ap_u, 'Controlled_M': ap_m, 'Controlled_J': ap_j, 'DirectCal': direct if d_ok else ap_u}
            if d_ok:
                ests['CalResShr_Unw'] = cal_residual_shrinkage(packs['Cal'], direct, ap_u, ix, sub_c['groups'], PANEL, 700 + rep, draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)[1]
                ests['CalResShr_M'] = cal_residual_shrinkage(packs['Cal'], direct, ap_m, ix, sub_c['groups'], PANEL, 700 + rep, draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)[1]
                ests['CalResidualShrinkage'] = cal_residual_shrinkage(packs['Cal'], direct, ap_j, ix, sub_c['groups'], PANEL, 700 + rep, draws=128, minimum_groups=20, minimum_valid_draws=20, max_shrinkage=0.75)[1]
                ests['CalResShr_Adaptive'] = cal_residual_shrinkage_adaptive(packs['Cal'], direct, ap_j, ix, sub_c['groups'], PANEL, 700 + rep, draws=128, minimum_groups=20, minimum_valid_draws=20, c0=25.0)[1]
            else:
                ests.update({'CalResShr_Unw': ap_u, 'CalResShr_M': ap_m, 'CalResidualShrinkage': ap_j, 'CalResShr_Adaptive': ap_j})
            for m in methods:
                u, _ = bank_utility(ests[m], target_ap, task)
                vals[m]['Gap'].append(u['Gap']); vals[m]['Regret'].append(u['Regret']); vals[m]['Kendall_tau_b'].append(u['Kendall_tau_b'])

        for m in methods:
            summary_rows.append({
                'task': 'instance_segmentation_MaskAP', 'budget': B, 'method': m, 'n_designs': args.reps,
                'J_feasible_rate': j_ok / max(args.reps, 1),
                'Gap_mean': float(np.mean(vals[m]['Gap'])), 'Gap_SD': float(np.std(vals[m]['Gap'], ddof=1)),
                'Regret_mean': float(np.mean(vals[m]['Regret'])), 'Kendall_tau_b_mean': float(np.mean(vals[m]['Kendall_tau_b'])),
            })
        for a, b in [('Controlled_J', 'Controlled_M'), ('Controlled_J', 'Unweighted'),
                     ('CalResidualShrinkage', 'CalResShr_M'), ('CalResidualShrinkage', 'CalResShr_Unw'),
                     ('CalResidualShrinkage', 'DirectCal'), ('CalResShr_Adaptive', 'DirectCal'),
                     ('CalResShr_Adaptive', 'CalResidualShrinkage')]:
            d = np.asarray(vals[a]['Gap']) - np.asarray(vals[b]['Gap'])
            pt = paired_t_interval(d)
            paired_rows.append({
                'task': 'instance_segmentation_MaskAP', 'budget': B, 'contrast': f'{a} - {b}', 'metric': 'Gap',
                'n_designs': args.reps, 'point_difference': float(d.mean()),
                'ci_lo': float(pt['lower']), 'ci_hi': float(pt['upper']), 'p_two_sided': float(pt['p_two_sided']),
            })

    write_csv(out_dir / 'STAGE7D_INSTANCE_SEG_SUMMARY.csv', summary_rows)
    write_csv(out_dir / 'STAGE7D_INSTANCE_SEG_PAIRED_TESTS.csv', paired_rows)
    write_json(out_dir / 'STAGE7D_SUMMARY.json', {
        'run_id': run_id, 'completed': True, 'n_models': len(specs),
        'target_mask_ap': target_ap, 'paired_tests': paired_rows,
    })
    print(f'[Stage 7D] ALL COMPLETE -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
