"""Synthetic box-model room in the ScanNet frame layout.

Segmentation is simulated by corrupting the GT label maps (boundaries,
confused classes, random blobs, blurry frames), and instance masks by eroding,
dropping and sometimes merging the GT instances, so the pipeline can be run
without ScanNet or a GPU.
"""

from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageFilter
from scipy import ndimage

from aurora3d.labels import IGNORE, SCANNET20, colorize

C = {name: i for i, name in enumerate(SCANNET20)}

ALBEDO = {
    "wall": (205, 198, 184), "floor": (150, 108, 72), "ceiling": (235, 235, 232),
    "door": (120, 84, 54), "window": (170, 200, 225), "picture": (70, 110, 150),
    "bed": (190, 60, 60), "table": (110, 75, 45), "chair": (60, 60, 65),
    "cabinet": (230, 225, 215), "sofa": (60, 90, 140), "bookshelf": (95, 65, 40),
}

CONFUSIONS = {
    "chair": "sofa", "sofa": "chair", "table": "desk", "cabinet": "bookshelf",
    "bookshelf": "cabinet", "bed": "sofa", "door": "wall", "picture": "window",
    "window": "curtain",
}

WIDTH, HEIGHT = 640, 480
INTRINSIC = np.array([[577.87, 0, 319.5], [0, 577.87, 239.5], [0, 0, 1]])


def _room_parts():
    parts = []  # (class name, instance id, min corner, max corner)

    def add(name, inst, lo, hi):
        parts.append((name, inst, np.array(lo, float), np.array(hi, float)))

    L, W, H = 5.0, 4.0, 2.7
    add("floor", -1, (0, 0, -0.05), (L, W, 0))
    add("ceiling", -1, (0, 0, H), (L, W, H + 0.05))
    add("wall", -1, (-0.05, 0, 0), (0, W, H))
    add("wall", -1, (L, 0, 0), (L + 0.05, W, H))
    add("wall", -1, (0, -0.05, 0), (L, 0, H))
    add("wall", -1, (0, W, 0), (L, W + 0.05, H))

    add("door", 1, (3.8, 0, 0), (4.7, 0.04, 2.05))
    add("window", 2, (4.96, 1.2, 0.9), (5.0, 2.6, 2.0))
    add("picture", 3, (1.5, 3.97, 1.3), (2.5, 4.0, 1.9))

    add("bed", 4, (0.1, 2.3, 0), (2.1, 3.85, 0.5))
    add("bed", 4, (0.1, 3.85, 0), (2.1, 3.95, 1.0))

    # two tables pushed together, and two cabinets side by side
    for inst, x0, x1 in ((5, 2.8, 4.0), (11, 4.0, 4.9)):
        add("table", inst, (x0, 1.4, 0.72), (x1, 2.2, 0.76))
        for x in (x0 + 0.03, x1 - 0.08):
            for y in (1.43, 2.12):
                add("table", inst, (x, y, 0), (x + 0.05, y + 0.05, 0.72))

    for inst, (cx, cy, back) in ((6, (3.1, 1.05, -1)), (7, (3.7, 2.55, 1))):
        add("chair", inst, (cx - 0.22, cy - 0.22, 0.42), (cx + 0.22, cy + 0.22, 0.46))
        for dx in (-0.2, 0.17):
            for dy in (-0.2, 0.17):
                add("chair", inst, (cx + dx, cy + dy, 0), (cx + dx + 0.03, cy + dy + 0.03, 0.42))
        by = cy - 0.22 if back < 0 else cy + 0.18
        add("chair", inst, (cx - 0.22, by, 0.46), (cx + 0.22, by + 0.04, 0.9))

    add("cabinet", 8, (4.4, 3.3, 0), (4.95, 3.95, 1.8))
    add("cabinet", 12, (4.4, 2.7, 0), (4.95, 3.3, 1.8))
    add("bookshelf", 9, (2.6, 3.65, 0), (3.4, 3.97, 1.9))

    add("sofa", 10, (0.1, 0.3, 0), (1.0, 2.0, 0.45))
    add("sofa", 10, (0.1, 0.3, 0.45), (0.3, 2.0, 0.85))
    add("sofa", 10, (0.1, 0.3, 0.45), (1.0, 0.45, 0.65))
    add("sofa", 10, (0.1, 1.85, 0.45), (1.0, 2.0, 0.65))
    return parts


def build_room():
    parts = _room_parts()
    mesh = o3d.geometry.TriangleMesh()
    tri_cls, tri_inst = [], []
    for name, inst, lo, hi in parts:
        size = hi - lo
        box = o3d.geometry.TriangleMesh.create_box(*size).translate(lo)
        mesh += box
        n = len(box.triangles)
        tri_cls.append(np.full(n, C.get(name, IGNORE), np.uint8))
        tri_inst.append(np.full(n, inst, np.int32))
    mesh.compute_triangle_normals()
    return mesh, np.concatenate(tri_cls), np.concatenate(tri_inst), parts


def look_at(eye, target, up=(0, 0, 1)):
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, eye
    return pose


def camera_path(n_frames, rng):
    center = np.array([2.5, 2.0])
    poses = []
    for i in range(n_frames):
        a = 2 * np.pi * i / n_frames
        eye = np.array([center[0] + 1.3 * np.cos(a), center[1] + 0.9 * np.sin(a),
                        1.45 + 0.15 * np.sin(3 * a)])
        look = a + np.pi + 0.6 * np.sin(2 * a)
        target = np.array([center[0] + 2.2 * np.cos(look), center[1] + 1.8 * np.sin(look),
                           0.6 + 0.4 * np.sin(5 * a)])
        target[:2] += rng.normal(0, 0.05, 2)
        poses.append(look_at(eye, target))
    return poses


def _pixel_rays():
    u, v = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3).astype(np.float64)
    return pix @ np.linalg.inv(INTRINSIC).T


def render(scene, pose, mesh_normals, tri_albedo, tri_cls, tri_inst, rng):
    dirs_cam = _pixel_rays()
    dirs = dirs_cam @ pose[:3, :3].T
    origins = np.broadcast_to(pose[:3, 3], dirs.shape)
    rays = o3d.core.Tensor(np.concatenate([origins, dirs], 1).astype(np.float32))
    ans = scene.cast_rays(rays)
    t = ans["t_hit"].numpy()
    prim = ans["primitive_ids"].numpy().astype(np.int64)
    hit = np.isfinite(t)
    prim[~hit] = 0

    depth = np.where(hit, t, 0).reshape(HEIGHT, WIDTH)  # dirs_cam has z = 1, so t is depth
    normals = mesh_normals[prim]
    light = np.array([0.3, 0.5, 0.8])
    light /= np.linalg.norm(light)
    shade = 0.55 + 0.45 * np.abs(normals @ light)
    view_falloff = 1.0 / (1.0 + 0.05 * depth.reshape(-1))
    color = tri_albedo[prim] * (shade * view_falloff)[:, None]
    color += rng.normal(0, 4, color.shape)
    color = np.where(hit[:, None], color, 0).clip(0, 255).astype(np.uint8).reshape(HEIGHT, WIDTH, 3)

    label = np.where(hit, tri_cls[prim], IGNORE).astype(np.uint8).reshape(HEIGHT, WIDTH)
    inst = np.where(hit, tri_inst[prim], -1).reshape(HEIGHT, WIDTH)

    noisy = depth + rng.normal(0, 1, depth.shape) * 0.0015 * depth ** 2
    noisy[rng.random(depth.shape) < 0.01] = 0
    depth_mm = np.round(noisy * 1000).clip(0, 65535).astype(np.uint16)
    return color, depth_mm, label, inst


def simulate_segmentation(label, inst, rng, blurry=False):
    pred = label.copy()
    conf = rng.uniform(0.8, 0.98, label.shape).astype(np.float32)

    edges = np.zeros(label.shape, bool)
    edges[:, 1:] |= label[:, 1:] != label[:, :-1]
    edges[1:, :] |= label[1:, :] != label[:-1, :]
    band = ndimage.binary_dilation(edges, iterations=6 if blurry else 3)
    dy, dx = rng.integers(-5, 6, 2)
    shifted = np.roll(label, (dy, dx), axis=(0, 1))
    flip = band & (rng.random(label.shape) < 0.5)
    pred[flip] = shifted[flip]
    conf[band] = rng.uniform(0.35, 0.7, band.sum())

    p_confuse = 0.35 if blurry else 0.12
    for i in np.unique(inst):
        if i < 0 or rng.random() > p_confuse:
            continue
        mask = inst == i
        name = SCANNET20[np.bincount(label[mask]).argmax()]
        if name in CONFUSIONS:
            region = mask & (rng.random(mask.shape) < rng.uniform(0.5, 1.0))
            region = ndimage.binary_closing(region, iterations=2) & mask
            pred[region] = C[CONFUSIONS[name]]
            conf[region] = rng.uniform(0.3, 0.6, region.sum())

    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    for _ in range(rng.integers(1, 4)):
        cy, cx = rng.integers(0, HEIGHT), rng.integers(0, WIDTH)
        ry, rx = rng.integers(15, 60, 2)
        blob = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
        blob &= label != IGNORE
        pred[blob] = rng.integers(0, len(SCANNET20))
        conf[blob] = rng.uniform(0.25, 0.55, blob.sum())

    if blurry:
        conf *= 0.85
    pred[label == IGNORE] = IGNORE
    return pred, conf


def simulate_instances(label, inst, rng):
    """Instance masks like a panoptic model gives them: class * 256 + segment id, 0 = none.
    Segment ids are random per frame, some instances are missed and some
    instances of one class are merged into one segment."""
    out = np.zeros(label.shape, np.uint16)
    ids = [i for i in np.unique(inst) if i >= 0]
    seg_ids = rng.permutation(len(ids)) + 1
    first_of_class = {}
    for i, k in zip(ids, seg_ids):
        mask = inst == i
        c = int(np.bincount(label[mask]).argmax())
        if rng.random() < 0.1:
            continue
        if c in first_of_class and rng.random() < 0.25:
            k = first_of_class[c]
        first_of_class.setdefault(c, k)
        mask = ndimage.binary_erosion(mask, iterations=2)
        out[mask] = c * 256 + k
    return out


def _sample_box_surface(lo, hi, n, rng):
    size = hi - lo
    areas = np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]] * 2)
    face = rng.choice(6, n, p=areas / areas.sum())
    p = lo + rng.random((n, 3)) * size
    axis = face % 3
    side = face >= 3
    p[np.arange(n), axis] = np.where(side, hi[axis], lo[axis])
    return p.astype(np.float32)


def sample_gt_points(parts, density=2500, rng=None):
    rng = rng or np.random.default_rng(0)
    pts, sem, ins = [], [], []
    for name, inst, lo, hi in parts:
        if name not in C:
            continue
        size = hi - lo
        area = 2 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2])
        p = _sample_box_surface(lo, hi, max(50, int(area * density)), rng)
        pts.append(p)
        sem.append(np.full(len(p), C[name], np.uint8))
        ins.append(np.full(len(p), inst, np.int32))
    return np.concatenate(pts), np.concatenate(sem), np.concatenate(ins)


def make_scene(out_dir, n_frames=120, simulate_seg=True, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    for d in ("color", "depth", "pose", "intrinsic", "label", "gt"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if simulate_seg:
        for d in ("seg", "seg_conf", "inst"):
            (out / d).mkdir(exist_ok=True)
        for d in ("seg", "inst"):
            (out / d / "classes.txt").write_text("\n".join(SCANNET20) + "\n")

    mesh, tri_cls, tri_inst, parts = build_room()
    part_of_tri = np.repeat(np.arange(len(parts)), 12)
    albedo = np.array([ALBEDO.get(p[0], (128, 128, 128)) for p in parts], float)[part_of_tri]
    normals = np.asarray(mesh.triangle_normals)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    K4 = np.eye(4)
    K4[:3, :3] = INTRINSIC
    np.savetxt(out / "intrinsic" / "intrinsic_depth.txt", K4, fmt="%f")
    np.savetxt(out / "intrinsic" / "intrinsic_color.txt", K4, fmt="%f")

    for i, pose in enumerate(camera_path(n_frames, rng)):
        color, depth, label, inst = render(scene, pose, normals, albedo, tri_cls, tri_inst, rng)
        blurry = rng.random() < 0.15
        img = Image.fromarray(color)
        if blurry:
            img = img.filter(ImageFilter.GaussianBlur(3))
        img.save(out / "color" / f"{i}.jpg", quality=92)
        Image.fromarray(depth).save(out / "depth" / f"{i}.png")
        np.savetxt(out / "pose" / f"{i}.txt", pose, fmt="%f")
        Image.fromarray(label).save(out / "label" / f"{i}.png")
        if simulate_seg:
            pred, conf = simulate_segmentation(label, inst, rng, blurry)
            Image.fromarray(pred).save(out / "seg" / f"{i}.png")
            Image.fromarray((conf * 255).astype(np.uint8)).save(out / "seg_conf" / f"{i}.png")
            Image.fromarray(simulate_instances(label, inst, rng)).save(out / "inst" / f"{i}.png")
        if i == 0:
            Image.fromarray(colorize(label)).save(out / "preview_label.png")

    pts, sem, ins = sample_gt_points(parts, rng=rng)
    np.savez_compressed(out / "gt" / "gt_points.npz", points=pts, semantic=sem, instance=ins)
    return out
