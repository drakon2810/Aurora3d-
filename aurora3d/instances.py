import numpy as np
from sklearn.cluster import DBSCAN

from aurora3d.labels import IGNORE, SCANNET20, STUFF_CLASSES


def cluster_instances(vertices, labels, eps=0.05, min_samples=10, min_vertices=300):
    """Split each object class into instances with DBSCAN. Walls/floor stay -1."""
    instance = np.full(len(vertices), -1, dtype=np.int32)
    next_id = 0
    for c in np.unique(labels):
        if c == IGNORE or SCANNET20[c] in STUFF_CLASSES:
            continue
        idx = np.flatnonzero(labels == c)
        if len(idx) < min_vertices:
            continue
        db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(vertices[idx])
        for k in np.unique(db.labels_):
            if k < 0:
                continue
            members = idx[db.labels_ == k]
            if len(members) < min_vertices:
                continue
            instance[members] = next_id
            next_id += 1
    return instance


def instance_summary(vertices, labels, instance):
    out = []
    for i in np.unique(instance):
        if i < 0:
            continue
        m = instance == i
        pts = vertices[m]
        c = int(np.bincount(labels[m]).argmax())
        out.append({
            "id": int(i),
            "class_id": c,
            "class": SCANNET20[c],
            "n_vertices": int(m.sum()),
            "centroid": pts.mean(0).round(4).tolist(),
            "bbox_min": pts.min(0).round(4).tolist(),
            "bbox_max": pts.max(0).round(4).tolist(),
        })
    return out
