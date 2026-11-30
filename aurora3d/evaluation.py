import numpy as np
from scipy.spatial import cKDTree

from aurora3d.labels import IGNORE, NUM_CLASSES, SCANNET20, STUFF_CLASSES


def transfer_gt(vertices, gt_points, gt_semantic, gt_instance, max_dist=0.05):
    """Nearest-neighbour transfer of GT labels onto our mesh vertices."""
    dist, nn = cKDTree(gt_points).query(vertices, k=1, workers=-1)
    semantic = gt_semantic[nn].copy()
    instance = gt_instance[nn].copy()
    far = dist > max_dist
    semantic[far] = IGNORE
    instance[far] = -1
    return semantic, instance


def semantic_metrics(pred, gt):
    valid = gt != IGNORE
    p, g = pred[valid].astype(np.int64), gt[valid].astype(np.int64)
    p[p == IGNORE] = NUM_CLASSES  # unlabelled vertex counts as a miss
    conf = np.bincount(g * (NUM_CLASSES + 1) + p, minlength=NUM_CLASSES * (NUM_CLASSES + 1))
    conf = conf.reshape(NUM_CLASSES, NUM_CLASSES + 1)

    tp = np.diag(conf[:, :NUM_CLASSES])
    fn = conf.sum(1) - tp
    fp = conf[:, :NUM_CLASSES].sum(0) - tp
    present = conf.sum(1) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
    per_class = {SCANNET20[c]: round(float(iou[c]), 4) for c in range(NUM_CLASSES) if present[c]}
    return {
        "mIoU": round(float(np.nanmean(iou[present])), 4),
        "accuracy": round(float(tp.sum() / max(1, valid.sum())), 4),
        "coverage": round(float((pred[valid] != IGNORE).mean()), 4),
        "iou": per_class,
    }


def instance_metrics(pred_inst, gt_inst, gt_sem, iou_thresh=0.5, min_gt_vertices=100):
    gt_ids = []
    for i in np.unique(gt_inst):
        if i < 0:
            continue
        m = gt_inst == i
        if m.sum() < min_gt_vertices:
            continue
        c = np.bincount(gt_sem[m]).argmax()
        if c == IGNORE or SCANNET20[c] in STUFF_CLASSES:
            continue
        gt_ids.append(i)
    pred_ids = [i for i in np.unique(pred_inst) if i >= 0]
    if not gt_ids:
        return {}

    ious = np.zeros((len(gt_ids), len(pred_ids)))
    for a, g in enumerate(gt_ids):
        gm = gt_inst == g
        overlap = pred_inst[gm]
        for b, p in enumerate(pred_ids):
            inter = np.count_nonzero(overlap == p)
            if inter:
                ious[a, b] = inter / (gm.sum() + np.count_nonzero(pred_inst == p) - inter)

    matched_pred = set()
    tp = 0
    for a in np.argsort(-ious.max(1) if ious.size else np.zeros(len(gt_ids))):
        if not pred_ids:
            break
        order = np.argsort(-ious[a])
        for b in order:
            if ious[a, b] < iou_thresh:
                break
            if b not in matched_pred:
                matched_pred.add(b)
                tp += 1
                break

    precision = tp / max(1, len(pred_ids))
    recall = tp / len(gt_ids)
    return {
        "gt_instances": len(gt_ids),
        "pred_instances": len(pred_ids),
        "precision@50": round(precision, 4),
        "recall@50": round(recall, 4),
        "mean_best_iou": round(float(ious.max(1).mean()) if pred_ids else 0.0, 4),
    }
