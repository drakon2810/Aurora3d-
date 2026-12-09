import json
import struct
from io import BytesIO
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components

from aurora3d.projection import frame_sharpness, visible_vertices


def choose_frames(scene, vertices, normals, triangles, cfg, block=0.3, colors=None, progress=None):
    """Pick the frame each triangle takes its colour from.

    Frames are scored per 30 cm block of the surface (viewing angle, distance,
    sharpness), so neighbouring triangles mostly come from the same frame and
    there are fewer visible seams. A triangle that is not fully visible in its
    block's frame falls back to the best frame of its best-seen vertex.

    With vertex colours (the TSDF averages all frames) every frame also gets a
    colour gain that brings it to the same brightness, phones change the exposure
    all the time and the blocks would show as patches.
    """
    fids = scene.frame_ids[::cfg.frame_step]
    q = np.floor(vertices / block).astype(np.int64)
    _, vblock = np.unique(q, axis=0, return_inverse=True)
    vblock = vblock.ravel()
    n_blocks = vblock.max() + 1
    score = np.zeros((n_blocks, len(fids)), np.float32)
    best = np.zeros(len(vertices), np.float32)
    best_frame = np.full(len(vertices), -1)
    sharp = np.ones(len(fids), np.float32)
    gain = np.ones((len(fids), 3), np.float32)

    def frames():
        for k, fid in enumerate(fids):
            frame = scene.load(fid, with_seg=False)
            if np.all(np.isfinite(frame.pose)):
                yield k, frame

    it = frames()
    if progress:
        it = progress(it, total=len(fids))
    for k, frame in it:
        idx, u, v, z = visible_vertices(vertices, frame, scene.intrinsic, cfg)
        if colors is not None:
            gain[k] = exposure_gain(frame.color[v, u], colors[idx])
        ray = frame.pose[:3, 3] - vertices[idx]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        s = np.abs(np.sum(normals[idx] * ray, axis=1)) ** 2 / (1 + (z / 1.5) ** 2)
        score[:, k] = np.bincount(vblock[idx], weights=s, minlength=n_blocks)
        better = s > best[idx]
        best[idx[better]] = s[better]
        best_frame[idx[better]] = k
        sharp[k] = frame_sharpness(frame.color)
    score *= np.minimum(1.0, sharp / np.percentile(sharp, 90))

    tri_frame = score[vblock[triangles[:, 0]]].argmax(1)
    ok = np.zeros(len(triangles), bool)
    for k, frame in frames():
        sel = np.flatnonzero(tri_frame == k)
        if len(sel) == 0:
            continue
        vis = np.zeros(len(vertices), bool)
        vis[visible_vertices(vertices, frame, scene.intrinsic, cfg)[0]] = True
        ok[sel] = vis[triangles[sel]].all(1)
    corner = triangles[np.arange(len(triangles)), best[triangles].argmax(1)]
    fallback = best_frame[corner]
    tri_frame = np.where(ok | (fallback < 0), tri_frame, fallback)
    return tri_frame, fids, gain


def exposure_gain(seen, reference, min_pixels=500):
    """Per channel factor that takes the frame's colours to the reference colours,
    from pixels that are neither too dark nor blown out."""
    seen, reference = seen.astype(np.float32), reference.astype(np.float32)
    ok = (seen.min(1) > 10) & (seen.max(1) < 245)
    if ok.sum() < min_pixels:
        return np.ones(3, np.float32)
    return np.clip(reference[ok].mean(0) / seen[ok].mean(0), 0.5, 2.0)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _plane_coords(p, d):
    axis = d % 3
    u = np.take_along_axis(p, ((axis + 1) % 3)[:, None, None].repeat(3, 1), 2)[..., 0]
    v = np.take_along_axis(p, ((axis + 2) % 3)[:, None, None].repeat(3, 1), 2)[..., 0]
    return np.stack([u, v], -1)


def _components(triangles, key, n_vertices):
    """Connected pieces of triangles that share a vertex and have the same key."""
    corner = key[:, None] * n_vertices + triangles
    _, node = np.unique(corner.ravel(), return_inverse=True)
    node = node.reshape(-1, 3)
    n = node.max() + 1
    g = sparse.coo_matrix((np.ones(2 * len(node)), (node[:, :2].ravel(), node[:, 1:].ravel())), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    return np.unique(comp[node[:, 0]], return_inverse=True)[1].ravel()


def _pack(ext, pad, size):
    """Rectangles (in metres) into rows of the atlas, at the largest px per metre that fits."""
    order = np.argsort(-ext[:, 1], kind="stable")
    ext, pad = ext[order], pad[order]

    def place(s):
        w = np.ceil(ext[:, 0] * s).astype(np.int64) + 2 * pad + 1
        h = np.ceil(ext[:, 1] * s).astype(np.int64) + 2 * pad + 1
        if w.max() > size:
            return None
        x = np.r_[0, np.cumsum(w)]
        pos = np.zeros((len(w), 2), np.int64)
        i = y = 0
        while i < len(w):
            j = np.searchsorted(x, x[i] + size, "right") - 1
            pos[i:j, 0] = x[i:j] - x[i]
            pos[i:j, 1] = y
            y += h[i:j].max()
            i = j
        return pos if y <= size else None

    s = size / np.sqrt(ext.prod(1).sum())
    best = None
    while best is None:
        s /= 2
        if s < 1:
            raise ValueError("mesh is too fragmented for the texture atlas")
        best = place(s)
    lo, hi = s, 2 * s
    for _ in range(16):
        mid = (lo + hi) / 2
        pos = place(mid)
        if pos is None:
            hi = mid
        else:
            lo, best = mid, pos
    out = np.empty_like(best)
    out[order] = best
    return out, lo


def unwrap(vertices, triangles, size, block=0.5, gutter=3, min_chart=10):
    """UV layout for a room mesh, per triangle corner (T, 3, 2).

    UVAtlas takes many minutes on a 1 cm mesh, this takes seconds. Every
    triangle is projected on the axis plane its smoothed normal faces most,
    touching triangles of one direction inside one 50 cm block form a chart.
    """
    p = vertices[triangles]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = _unit(cross)
    area = np.linalg.norm(cross, axis=1)
    sliver = area < 0.1 * np.median(area)
    t = len(triangles)
    inc = sparse.csr_matrix((np.ones(3 * t), (triangles.ravel(), np.repeat(np.arange(t), 3))),
                            shape=(len(vertices), t))
    smooth = n
    for _ in range(6):
        smooth = _unit(inc.T @ _unit(inc @ smooth))
    dirs = np.concatenate([np.eye(3), -np.eye(3)])
    own = n @ dirs.T
    score = smooth @ dirs.T
    score[own < 0.3] = -np.inf  # the triangle itself must not get squashed
    d = np.where(np.isfinite(score.max(1)), score.argmax(1), own.argmax(1))
    b = np.floor(_plane_coords(p, d).mean(1) / block).astype(np.int64)
    b -= b.min(0)
    key = d + 6 * (b[:, 0] + (b[:, 0].max() + 1) * b[:, 1])

    chart = _components(triangles, key, len(vertices))
    for _ in range(5):
        # small pieces join a chart they touch unless they face away from it
        small = np.bincount(chart)[chart] < min_chart
        vkey = np.full(len(vertices), -1)
        vkey[triangles[~small].ravel()] = np.repeat(key[~small], 3)
        idx = np.flatnonzero(small)
        cand = vkey[triangles[idx]]
        ok = (cand >= 0) & ((np.take_along_axis(own[idx], cand % 6, 1) > 0.05) | sliver[idx, None])
        has = ok.any(1)
        if not has.any():
            break
        idx, pick = idx[has], cand[has][np.arange(has.sum()), ok[has].argmax(1)]
        key[idx], d[idx] = pick, pick % 6
        chart = _components(triangles, key, len(vertices))

    uv = _plane_coords(p, d)
    k = chart.max() + 1
    lo = np.full((k, 2), np.inf)
    hi = np.full((k, 2), -np.inf)
    np.minimum.at(lo, chart, uv.min(1))
    np.maximum.at(hi, chart, uv.max(1))
    # what is left small is mostly noise on the mesh border, it gets fewer pixels
    tiny = np.bincount(chart) < min_chart
    scale = np.where(tiny, 0.25, 1.0)
    pad = np.where(tiny, 1, gutter)
    pos, s = _pack((hi - lo) * scale[:, None], pad, size)
    uv = pos[chart][:, None] + pad[chart][:, None, None] + 0.5 + (uv - lo[chart][:, None]) * (s * scale[chart])[:, None, None]
    return (uv / size).astype(np.float32)


def _bilinear(img, x, y):
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    img = img.astype(np.float32)
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bottom = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def _project(frame, K, points):
    world_to_cam = np.linalg.inv(frame.pose)
    pc = points @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
    z = pc[:, 2]
    zs = np.maximum(z, 1e-6)
    return K[0, 0] * pc[:, 0] / zs + K[0, 2], K[1, 1] * pc[:, 1] / zs + K[1, 2], z


def _seen(frame, u, v, z, cfg):
    """Points that are inside the frame and not hidden behind something closer."""
    h, w = frame.depth.shape
    ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    ok = (z > cfg.min_depth) & (z < cfg.max_depth) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    d = np.zeros(len(z), np.float32)
    d[ok] = frame.depth[vi[ok], ui[ok]]
    return ok & (d > 0) & (np.abs(z - d) < cfg.depth_tol + cfg.depth_tol_rel * z)


def _full_color(scene, fid):
    """The colour image at its stored size (it can be larger than the depth) and the scale."""
    img = np.asarray(Image.open(scene.color_path(fid)).convert("RGB"))
    return img, img.shape[1] / scene.width


def _sample(img, scale, u, v):
    return _bilinear(img, (u + 0.5) * scale - 0.5, (v + 0.5) * scale - 0.5)


def bake_texture(scene, mesh, cfg, size=4096, progress=None):
    """UV-unwrap the mesh and fill the atlas from the frames.

    Every texel first tries the frame chosen for its triangle. Texels that this
    frame does not see (outside the image or behind something) take the best frame
    that does see them, and texels no frame sees keep the TSDF vertex colour,
    otherwise they would get the colour of whatever stands in front of them.
    Returns (texture HxWx3 uint8, per-corner uv (T, 3, 2), triangles)."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles).astype(np.int64)
    normals = np.asarray(mesh.vertex_normals)
    uv = unwrap(vertices, triangles, size)
    tm = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    tm.triangle.texture_uvs = o3d.core.Tensor(uv)

    colors = np.asarray(mesh.vertex_colors) * 255 if mesh.has_vertex_colors() else None
    tri_frame, fids, gain = choose_frames(scene, vertices, normals, triangles, cfg, colors=colors, progress=progress)
    tm.vertex["xyz"] = tm.vertex.positions.clone()
    tm.vertex["nrm"] = o3d.core.Tensor(normals.astype(np.float32))
    attrs = {"xyz", "nrm"}
    if colors is not None:
        tm.vertex["col"] = o3d.core.Tensor(colors.astype(np.float32))
        attrs.add("col")
    tm.triangle["frame"] = o3d.core.Tensor(tri_frame.astype(np.float32)[:, None])
    baked = tm.bake_vertex_attr_textures(size, attrs, margin=2.0, fill=0.0, update_material=False)
    frame_map = tm.bake_triangle_attr_textures(size, {"frame"}, margin=2.0, fill=-1.0, update_material=False)["frame"]
    xyz = baked["xyz"].numpy().reshape(-1, 3).astype(np.float64)
    nrm = baked["nrm"].numpy().reshape(-1, 3)
    frame_map = np.rint(frame_map.numpy().ravel()).astype(np.int64)

    tex = np.zeros((size * size, 3), np.float32)
    done = np.zeros(size * size, bool)
    order = np.argsort(frame_map, kind="stable")
    starts = np.searchsorted(frame_map[order], np.arange(len(fids) + 1))
    K = scene.intrinsic
    for k, fid in enumerate(fids):
        texels = order[starts[k]:starts[k + 1]]
        if len(texels) == 0:
            continue
        frame = scene.load(fid, with_seg=False)
        u, v, z = _project(frame, K, xyz[texels])
        ok = _seen(frame, u, v, z, cfg)
        img, scale = _full_color(scene, fid)
        tex[texels[ok]] = _sample(img, scale, u[ok], v[ok]) * gain[k]
        done[texels[ok]] = True

    rest = np.flatnonzero((frame_map >= 0) & ~done)
    best = np.zeros(len(rest), np.float32)
    frames = enumerate(fids)
    if progress:
        frames = progress(list(frames))
    for k, fid in frames:
        if len(rest) == 0:
            break
        frame = scene.load(fid, with_seg=False)
        u, v, z = _project(frame, K, xyz[rest])
        idx = np.flatnonzero(_seen(frame, u, v, z, cfg))
        ray = _unit(frame.pose[:3, 3] - xyz[rest[idx]])
        s = np.abs(np.sum(nrm[rest[idx]] * ray, axis=1)) ** 2 / (1 + (z[idx] / 1.5) ** 2)
        better = s > best[idx]
        idx, s = idx[better], s[better]
        best[idx] = s
        img, scale = _full_color(scene, fid)
        tex[rest[idx]] = _sample(img, scale, u[idx], v[idx]) * gain[k]
    done[rest[best > 0]] = True
    if colors is not None:
        unseen = (frame_map >= 0) & ~done
        tex[unseen] = baked["col"].numpy().reshape(-1, 3)[unseen]

    tex = tex.clip(0, 255).astype(np.uint8)
    # empty space between charts takes the nearest colour, otherwise mipmaps darken the seams
    empty = (frame_map < 0).reshape(size, size)
    iy, ix = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
    return tex.reshape(size, size, 3)[iy, ix], uv, triangles


def write_glb(path, vertices, triangles, uv, texture, quality=90):
    """Textured mesh as binary glTF, unlit so the baked colours show as they are.
    uv is per triangle corner (Open3D convention, v up), vertices get split where
    corners of one vertex have different uv."""
    corner_v = triangles.reshape(-1)
    corner_uv = np.round(uv.reshape(-1, 2) * (1 << 24)).astype(np.int64)
    keys = np.column_stack([corner_v, corner_uv])
    uniq, index = np.unique(keys, axis=0, return_inverse=True)
    pos = vertices[uniq[:, 0]].astype(np.float32)
    tc = (uniq[:, 1:] / (1 << 24)).astype(np.float32)
    tc[:, 1] = 1 - tc[:, 1]
    index = index.ravel().astype(np.uint32)

    buf = BytesIO()
    Image.fromarray(texture).save(buf, format="JPEG", quality=quality)
    parts = [pos.tobytes(), tc.tobytes(), index.tobytes(), buf.getvalue()]
    views, blob = [], b""
    for i, data in enumerate(parts):
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if i < 2:
            view["target"] = 34962
        elif i == 2:
            view["target"] = 34963
        views.append(view)
        blob += data + b"\0" * (-len(data) % 4)

    gltf = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "materials": [{
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 1},
            "extensions": {"KHR_materials_unlit": {}},
        }],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": 3, "mimeType": "image/jpeg"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(tc), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": len(index), "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def read_glb(path):
    """Corner uv (glTF convention, v down) per triangle and the atlas of a file from write_glb."""
    data = Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + n])
    blob = data[20 + n + 8:]

    def view(item):
        v = gltf["bufferViews"][item["bufferView"]]
        start = v.get("byteOffset", 0)
        return blob[start:start + v["byteLength"]]

    prim = gltf["meshes"][0]["primitives"][0]
    tc = np.frombuffer(view(gltf["accessors"][prim["attributes"]["TEXCOORD_0"]]), np.float32).reshape(-1, 2)
    index = np.frombuffer(view(gltf["accessors"][prim["indices"]]), np.uint32)
    atlas = np.asarray(Image.open(BytesIO(view(gltf["images"][0]))).convert("RGB"))
    return tc[index].reshape(-1, 3, 2), atlas
