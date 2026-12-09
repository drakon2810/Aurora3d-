"""Floor under the furniture for the viewer.

The camera never sees the floor under a bed or a wardrobe, so when an object is
moved away in the viewer there is a hole. For every object that stands on the
floor we look at the floor around it from above, and LaMa (Suvorov et al.,
WACV 2022) paints the part nobody saw. The result is a square picture that the
viewer lays a few millimetres under the floor, so it shows only through holes.

Model: ONNX export of big-lama from the OpenCV model zoo, Apache-2.0.
"""

import hashlib
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

from aurora3d.io.download import download
from aurora3d.labels import IGNORE, SCANNET20, scannet20_lut
from aurora3d.texture import _bilinear

MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
             "models/inpainting_lama/inpainting_lama_2025jan.onnx")
MODEL_SHA256 = "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"
SIZE = 512


def get_model(folder):
    path = download(MODEL_URL, Path(folder) / "inpainting_lama_2025jan.onnx")
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        path.unlink()
        raise RuntimeError("the downloaded LaMa model is damaged, run again to download it once more")
    return path


class Lama:
    def __init__(self, path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, rgb, mask):
        """rgb: 512x512x3 uint8, mask: 512x512 bool, True where to paint."""
        m = mask.astype(np.float32)[None, None]
        # this export keeps colours better in BGR order, like the OpenCV demo feeds it
        x = rgb[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255 * (1 - m)
        out = self.session.run(None, {"image": x, "mask": m})[0][0]
        out = out.transpose(1, 2, 0)[..., ::-1].clip(0, 255).astype(np.uint8)
        return np.where(mask[..., None], out, rgb)


def nearest_fill(rgb, mask):
    """Stand-in for LaMa: every painted pixel takes the colour of the nearest known one."""
    iy, ix = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    return rgb[iy, ix]


def floor_axes(up):
    """Rows: x along the floor, up, z along the floor."""
    up = np.asarray(up, np.float64)
    up = up / np.linalg.norm(up)
    x = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    return np.stack([x, up, np.cross(x, up)])


def floor_classes(classes):
    to20 = scannet20_lut(classes)
    return [i for i in range(len(classes)) if to20[i] != IGNORE and SCANNET20[to20[i]] == "floor"]


def object_parts(local, triangles, semantic, instance, obj_id, floor_h, floor_top, blocked, is_floor, cell=0.05):
    """Vertices of an object near the floor, grouped as in the viewer (loose things on top left out)."""
    seed = instance == obj_id
    keys = np.floor(local[:, [0, 2]] / cell).astype(np.int64)
    keys = keys[:, 0] * 100000 + keys[:, 1]
    near = (np.unique(keys[seed])[:, None] + (np.arange(-1, 2)[:, None] * 100000 + np.arange(-1, 2)).ravel()).ravel()
    top = local[seed, 1].max()
    nodes = seed | ((instance < 0) & ~blocked[semantic] & (local[:, 1] > floor_h + 0.03) &
                    ~(is_floor & (local[:, 1] < floor_top)) & (local[:, 1] < top + 0.05) & np.isin(keys, near))
    edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]])
    edges = edges[nodes[edges[:, 0]] & nodes[edges[:, 1]]]
    n = len(local)
    graph = sparse.coo_matrix((np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    return nodes & np.isin(comp, np.unique(comp[seed]))


def _raster(points, origin, px, dilate=0.0):
    """Pixels hit by points (x, z on the floor), grown by `dilate` metres."""
    ij = np.floor((points - origin) / px).astype(np.int64)
    ok = (ij >= 0).all(1) & (ij < SIZE).all(1)
    img = np.zeros((SIZE, SIZE), bool)
    img[ij[ok, 1], ij[ok, 0]] = True
    if dilate > 0:
        img = ndimage.distance_transform_edt(~img) * px <= dilate
    return img


def _footprint(points, origin, px, grow):
    """Convex outline of the object seen from above, grown by `grow` metres."""
    ij = (points - origin) / px
    img = Image.new("L", (SIZE, SIZE), 0)
    try:
        hull = ij[ConvexHull(ij).vertices]
        ImageDraw.Draw(img).polygon([tuple(p) for p in hull], fill=255)
    except QhullError:
        pass
    inside = np.asarray(img) > 0
    return ndimage.distance_transform_edt(~inside) * px <= grow


def floor_patches(vertices, triangles, colors, semantic, instance, instances, classes, up,
                  corner_uv=None, atlas=None, paint=nearest_fill, margin=0.4, contact=0.03, grow=0.1,
                  on_floor=0.15, progress=None):
    """One patch per object that stands on the floor: (instance id, RGBA image, input with mask, 4 corners)."""
    axes = floor_axes(up)
    local = vertices @ axes.T
    is_floor = np.isin(semantic, floor_classes(classes))
    if is_floor.sum() < 100:
        return []
    blocked = np.zeros(256, bool)
    for i, name in enumerate(classes):
        blocked[i] = bool({"wall", "ceiling"} & {n.strip() for n in name.split(";")})
    ftri = np.flatnonzero(is_floor[triangles].sum(1) >= 2)
    rays = o3d.t.geometry.RaycastingScene()
    rays.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)),
                       o3d.core.Tensor(triangles[ftri].astype(np.uint32)))
    floor_xz, floor_y = local[is_floor][:, [0, 2]], local[is_floor, 1]
    below = 0.3

    out = []
    items = progress(instances, desc="floor patches") if progress else instances
    for inst in items:
        p = local[instance == inst["id"]]
        if len(p) == 0:
            continue
        lo, hi = p[:, [0, 2]].min(0), p[:, [0, 2]].max(0)
        near = (floor_xz > lo - margin).all(1) & (floor_xz < hi + margin).all(1)
        h = np.median(floor_y[near]) if near.sum() > 50 else np.median(floor_y)
        h_top = max(h + 0.03, np.percentile(floor_y[near], 90) + 0.01) if near.sum() > 50 else h + 0.03
        p = local[object_parts(local, triangles, semantic, instance, inst["id"], h, h_top, blocked, is_floor)]
        lo, hi = p[:, [0, 2]].min(0), p[:, [0, 2]].max(0)
        if p[:, 1].min() - h > on_floor:
            continue  # hangs on a wall or lies on something else

        side = (hi - lo).max() + 2 * margin
        px = side / SIZE
        origin = (lo + hi) / 2 - side / 2
        g = (np.arange(SIZE) + 0.5) * px
        gx, gz = np.meshgrid(origin[0] + g, origin[1] + g)
        start = np.stack([gx, np.full_like(gx, h - below), gz], -1).reshape(-1, 3) @ axes
        ray = np.hstack([start, np.broadcast_to(axes[1], start.shape)]).astype(np.float32)
        ans = rays.cast_rays(o3d.core.Tensor(ray))
        t = ans["t_hit"].numpy()
        hit = np.abs(t - below) < 0.06

        rgb = np.zeros((SIZE * SIZE, 3), np.uint8)
        tri = ftri[ans["primitive_ids"].numpy()[hit]]
        bary = ans["primitive_uvs"].numpy()[hit]
        w = np.column_stack([1 - bary.sum(1), bary])
        if corner_uv is not None:
            st = (corner_uv[tri] * w[..., None]).sum(1)
            ah, aw = atlas.shape[:2]
            rgb[hit] = _bilinear(atlas, st[:, 0] * aw - 0.5, st[:, 1] * ah - 0.5).clip(0, 255)
        else:
            rgb[hit] = (colors[triangles[tri]] * w[..., None]).sum(1).clip(0, 255)
        rgb = rgb.reshape(SIZE, SIZE, 3)
        hit = hit.reshape(SIZE, SIZE)

        # the floor right at the object's foot often carries its colour
        foot = _raster(p[p[:, 1] < h + 0.1][:, [0, 2]], origin, px, contact)
        mask = ~hit | foot
        if (~mask).mean() < 0.1:
            continue  # too little floor around to paint from
        # the network paints only what the viewer shows, the rest of the hole gets the
        # typical floor colour, otherwise the network sees a huge hole and paints mud
        alpha = _footprint(p[:, [0, 2]], origin, px, grow)
        context = rgb.copy()
        context[mask] = np.median(rgb[~mask], axis=0)
        filled = paint(context, mask & alpha)

        shown = rgb.copy()
        shown[mask] = (255, 0, 255)
        y = h - 0.004
        corners = np.array([[0, side], [side, side], [side, 0], [0, 0]]) + origin
        corners = np.column_stack([corners[:, 0], np.full(4, y), corners[:, 1]]) @ axes
        out.append((inst["id"], np.dstack([filled, alpha.astype(np.uint8) * 255]), shown, corners))
    return out
