"""Typed image/GT metadata features (NS_only, coarse_RNS, exact_RNS, NS_class_scale).

No predictions or Eval AP enter feature construction.
"""
import numpy as np
VALID_MODES = ('exact_RNS', 'coarse_RNS', 'NS_only', 'NS_class_scale')


def shares(x):
    x = np.asarray(x, dtype=float)
    s = x.sum()
    return x / s if s else np.zeros_like(x)


def tv(a, b):
    return float(np.abs(shares(a) - shares(b)).sum() / 2.0)


def build(data, schema, panel, mode="coarse_RNS", resolutions=None):
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown feature schema mode: {mode}")
    images = sorted(data["images"], key=lambda im: im["id"])
    ids = np.array([im["id"] for im in images], dtype=np.int64)
    lookup = {int(v): i for i, v in enumerate(ids)}
    n = len(images)
    panel = list(panel)
    panel_index = {c: idx for idx, c in enumerate(panel)}

    if mode == "exact_RNS":
        dims = sorted(
            set(resolutions or []) | {(int(im["width"]), int(im["height"])) for im in images}
        )
        r_lookup = {x: i for i, x in enumerate(dims)}
        R = np.array(
            [r_lookup[(int(im["width"]), int(im["height"]))] for im in images],
            dtype=int,
        )
        nr = len(dims)
    elif mode == "coarse_RNS":
        edges = schema["coarse_resolution_edges"]
        longest = np.array([max(int(im["width"]), int(im["height"])) for im in images])
        R = np.searchsorted(edges, longest, side="right")
        nr = len(edges) + 1
        dims = [f"coarse_r{i}" for i in range(nr)]
    else:  # NS_only or NS_class_scale
        R = np.zeros(n, dtype=int)
        nr = 1
        dims = ["constant_R"]

    ns = len(schema["scale_edges"]) + 1
    S = np.zeros((n, ns), dtype=int)
    classes = np.zeros((n, len(panel)), dtype=int)
    cs = np.zeros((n, len(panel), ns), dtype=int)
    ref_size = float(schema["reference_size"])
    scale_edges = schema["scale_edges"]

    for a in data["annotations"]:
        cat = a["category_id"]
        if cat not in panel_index or a.get("iscrowd", 0) or a.get("paper1_ignore", 0) or not a.get("retain_toolkit_ignore", 1):
            continue
        i = lookup.get(int(a["image_id"]))
        if i is None:
            continue
        w, h = a["bbox"][2], a["bbox"][3]
        if w <= 0 or h <= 0:
            continue
        im = images[i]
        eq = np.sqrt(w * h) * ref_size / max(int(im["width"]), int(im["height"]))
        s = int(np.searchsorted(scale_edges, eq, side="right"))
        c = panel_index[cat]
        S[i, s] += 1
        classes[i, c] += 1
        cs[i, c, s] += 1

    gt_per_img = S.sum(1)
    N = np.searchsorted(schema["density_edges"], gt_per_img, side=schema.get("image_bucket_side", "left"))
    U = np.searchsorted(schema["small_edges"], S[:, :2].sum(1), side=schema.get("image_bucket_side", "left"))
    nn = len(schema["density_edges"]) + 1
    nu = len(schema["small_edges"]) + 1

    if mode == "NS_class_scale":
        # Joint block captures class x scale interaction directly (coarse 3-tier scale to preserve support)
        coarse_s = np.stack([S[:, :2].sum(1), S[:, 2:5].sum(1), S[:, 5:].sum(1)], axis=1)
        cs_coarse = np.stack([cs[:, :, :2].sum(2), cs[:, :, 2:5].sum(2), cs[:, :, 5:].sum(2)], axis=2)
        joint = cs_coarse.reshape(n, -1).astype(int)
        shape = (len(panel), 3, 1)
    else:
        joint = np.zeros((n, nr * nn * ns), dtype=int)
        for i in range(n):
            offset = (R[i] * nn + N[i]) * ns
            joint[i, offset : offset + ns] = S[i]
        shape = (nr, nn, ns)

    img_R = np.eye(nr, dtype=float)[R]
    img_N = np.eye(nn, dtype=float)[N]
    img_U = np.eye(nu, dtype=float)[U]
    gt_R = img_R * gt_per_img[:, None]
    gt_N = img_N * gt_per_img[:, None]

    if mode != "NS_class_scale":
        joint_3d = joint.reshape(n, nr, nn, ns)
        if not np.array_equal(joint_3d.sum((1, 2)), S):
            raise RuntimeError("GT_joint marginal over (R,N) disagrees with GT_S")
        if not np.allclose(joint_3d.sum((2, 3)), gt_R):
            raise RuntimeError("GT_joint marginal over (N,S) disagrees with GT_R")
        if not np.allclose(joint_3d.sum((1, 3)), gt_N):
            raise RuntimeError("GT_joint marginal over (R,S) disagrees with GT_N")
    else:
        if not np.array_equal(joint.sum(1), gt_per_img):
            raise RuntimeError("NS_class_scale GT_joint total disagrees with GT per image")

    blocks = {
        "image_R": img_R,
        "image_N": img_N,
        "image_U": img_U,
        "GT_R": gt_R,
        "GT_N": gt_N,
        "GT_S": S.astype(float),
        "GT_joint": joint.astype(float),
        "GT_class": classes.astype(float),
    }
    raw_R = np.searchsorted(schema['coarse_resolution_edges'], [max(int(im['width']), int(im['height'])) for im in images], side='right')
    raw_onehot = np.eye(len(schema['coarse_resolution_edges']) + 1)[raw_R]
    blocks['diagnostic_GT_native_resolution'] = raw_onehot * gt_per_img[:, None]
    blocks['diagnostic_GT_class_scale'] = cs.reshape(n, -1).astype(float)
    return {
        "mode": mode,
        "ids": ids,
        "images": images,
        "blocks": blocks,
        "resolutions": dims,
        "shape": shape,
        "panel": panel,
        "class_scale": cs.astype(float),
        "gt": gt_per_img.astype(float),
        "groups": np.array([str(im["group_id"]) for im in images]),
    }


def reference(f, weights=None):
    w = np.ones(len(f["ids"]), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    return {k: shares(w @ v) for k, v in f["blocks"].items()}


def take(features, indices):
    indices = np.asarray(indices, dtype=int)
    result = dict(features)
    for key in ['ids', 'gt', 'groups', 'class_scale']:
        result[key] = features[key][indices]
    result['images'] = [features['images'][int(i)] for i in indices]
    result['blocks'] = {k: v[indices] for k, v in features['blocks'].items()}
    return result
