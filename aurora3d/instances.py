import heapq

import numpy as np
from scipy import sparse

from aurora3d.labels import SCANNET20, object_classes
from aurora3d.projection import visible_vertices

R = 1 << 16  # cell key layout: class | x | y | z, 16 bits each


def voxel_cells(vertices, labels, cell, min_cell_vertices=1, classes=SCANNET20):
    """Put object (non wall/floor) vertices into voxel cells of one class each.
    Cells with fewer than `min_cell_vertices` vertices are dropped as noise.
    Returns the cell of every vertex (-1 for none) and the sorted cell keys."""
    idx = np.flatnonzero(object_classes(classes)[labels])
    cell_of = np.full(len(vertices), -1, dtype=np.int64)
    if len(idx) == 0:
        return cell_of, np.zeros(0, np.int64)
    q = np.floor(vertices[idx] / cell).astype(np.int64)
    q -= q.min(0) - 8
    keys = ((labels[idx].astype(np.int64) * R + q[:, 0]) * R + q[:, 1]) * R + q[:, 2]
    keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    keep = counts >= min_cell_vertices
    new_id = np.cumsum(keep) - 1
    inv = inv.ravel()
    ok = keep[inv]
    cell_of[idx[ok]] = new_id[inv[ok]]
    return cell_of, keys[keep]


def cell_class(keys):
    return keys // (R ** 3)


def cell_pairs(keys, reach):
    """Pairs of cells of the same class at most `reach` cells apart,
    and whether the two cells touch."""
    a, b, touch = [], [], []
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            for dz in range(-reach, reach + 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                nb = keys + (dx * R + dy) * R + dz
                j = np.minimum(np.searchsorted(keys, nb), len(keys) - 1)
                hit = np.flatnonzero(keys[j] == nb)
                a.append(hit)
                b.append(j[hit])
                touch.append(np.full(len(hit), max(abs(dx), abs(dy), abs(dz)) <= 1))
    return np.concatenate(a), np.concatenate(b), np.concatenate(touch)


def mask_observations(scene, vertices, cell_of, keys, cfg, min_vertices=3, progress=None):
    """For every frame with instance masks, the 2D segment that covers most of each visible cell.

    Returns two sparse matrices over cells: `seen` (cells x frames) and
    `segment` (cells x frames*65536), so that row products count the frames in
    which two cells were both observed / fell into the same segment.
    """
    cls = cell_class(keys)
    n = len(keys)
    rows, cols, frames = [], [], []
    k = 0
    it = scene.iter_frames(step=cfg.frame_step)
    if progress:
        it = progress(it, total=len(scene.frame_ids[::cfg.frame_step]))
    for frame in it:
        if frame.inst is None:
            continue
        idx, u, v, _ = visible_vertices(vertices, frame, scene.intrinsic, cfg)
        c = cell_of[idx]
        ok = c >= 0
        c = c[ok]
        if len(c) == 0:  # the frame sees only walls, floor or ceiling
            continue
        seg = frame.inst[v[ok], u[ok]].astype(np.int64)
        seg[seg >> 8 != cls[c]] = 0  # only segments of the cell's own class count
        total = np.bincount(c, minlength=n)

        key, cnt = np.unique(c * 65536 + seg, return_counts=True)
        kc, ks = key // 65536, key % 65536
        order = np.lexsort((-cnt, kc))
        kc, ks, cnt = kc[order], ks[order], cnt[order]
        best = np.r_[True, kc[1:] != kc[:-1]]
        kc, ks, cnt = kc[best], ks[best], cnt[best]
        good = (ks > 0) & (cnt >= min_vertices) & (cnt * 2 >= total[kc])
        rows.append(kc[good])
        cols.append(k * 65536 + ks[good])
        frames.append(np.full(good.sum(), k))
        k += 1
    if k == 0:
        return None
    rows, cols, frames = np.concatenate(rows), np.concatenate(cols), np.concatenate(frames)
    ones = np.ones(len(rows), np.float32)
    seen = sparse.csr_matrix((ones, (rows, frames)), shape=(n, k))
    segment = sparse.csr_matrix((ones, (rows, cols)), shape=(n, k * 65536))
    return seen, segment


def _row_dot(m, a, b, chunk=50000):
    out = np.empty(len(a))
    for s in range(0, len(a), chunk):
        e = s + chunk
        out[s:e] = np.asarray(m[a[s:e]].multiply(m[b[s:e]]).sum(1)).ravel()
    return out


def contract(n, a, b, w):
    """Average linkage: keep merging the two groups with the highest mean link
    weight between them while it is positive. Returns a group id per node.

    The mean, not the sum, so that a big group does not swallow the cells of
    a neighbour one by one just because it has more links."""
    adj = [dict() for _ in range(n)]  # neighbour -> [weight sum, link count]
    for s, t, x in zip(a.tolist(), b.tolist(), w.tolist()):
        e = adj[s].setdefault(t, [0.0, 0])
        e[0] += x
        e[1] += 1
        adj[t][s] = e
    heap = [(-e[0] / e[1], s, t) for s in range(n) for t, e in adj[s].items() if s < t and e[0] > 0]
    heapq.heapify(heap)
    parent = np.arange(n)
    while heap:
        x, s, t = heapq.heappop(heap)
        e = adj[s].get(t)
        if e is None or -x != e[0] / e[1]:
            continue
        if len(adj[s]) < len(adj[t]):
            s, t = t, s
        parent[t] = s
        nbrs, adj[t] = adj[t], {}
        del adj[s][t]
        for u, e in nbrs.items():
            if u == s:
                continue
            del adj[u][t]
            old = adj[s].get(u)
            if old is not None:
                e = [e[0] + old[0], e[1] + old[1]]
            adj[s][u] = adj[u][s] = e
            if e[0] > 0:
                heapq.heappush(heap, (-e[0] / e[1], min(s, u), max(s, u)))
    while True:
        up = parent[parent]
        if np.array_equal(up, parent):
            return parent
        parent = up


def cluster_instances(vertices, labels, cell=0.1, merge_gap=0.2, prior=0.1, diff_weight=2.0,
                      min_cell_vertices=8, min_vertices=800, classes=SCANNET20, scene=None, cfg=None, progress=None):
    """Split each object class into instances. Walls/floor stay -1.

    Vertices are grouped into voxel cells, neighbouring cells of one class
    (up to `merge_gap` apart, so pieces split by small holes join up) are linked.
    Without instance masks every link gets a small positive `prior`, so all
    linked cells merge. With masks only touching cells get the prior, and a
    link gets +1 for every frame where both cells fall into the same 2D
    segment and -`diff_weight` where they fall into different ones (the
    network often sees two objects standing together as one, rarely one
    object as two, so a split counts more). Groups merge while the mean link
    weight between them is positive.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    instance = np.full(len(vertices), -1, dtype=np.int32)
    cell_of, keys = voxel_cells(vertices, labels, cell, min_cell_vertices, classes)
    if len(keys) == 0:
        return instance, 0

    a, b, touch = cell_pairs(keys, max(1, int(np.ceil(merge_gap / cell))))
    w = np.full(len(a), prior)
    n_frames = 0
    obs = None
    if scene is not None and scene.has_instances():
        obs = mask_observations(scene, vertices, cell_of, keys, cfg, progress=progress)
    if obs is not None:
        seen, segment = obs
        n_frames = seen.shape[1]
        same = _row_dot(segment, a, b)
        both = _row_dot(seen, a, b)
        w = prior * touch + same - diff_weight * (both - same)

    group = contract(len(keys), a, b, w)
    vg = group[cell_of[cell_of >= 0]]
    sizes = np.bincount(vg, minlength=len(keys))
    keep = sizes >= min_vertices
    new_id = np.full(len(keys), -1)
    new_id[keep] = np.arange(keep.sum())
    instance[cell_of >= 0] = new_id[vg]
    return instance, n_frames


def instance_summary(vertices, labels, instance, classes=SCANNET20):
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
            "class": classes[c],
            "n_vertices": int(m.sum()),
            "centroid": pts.mean(0).round(4).tolist(),
            "bbox_min": pts.min(0).round(4).tolist(),
            "bbox_max": pts.max(0).round(4).tolist(),
        })
    return out
