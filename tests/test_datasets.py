import functools
import re
import threading
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import av
import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from aurora3d.depth_refine import refine_scene
from aurora3d.io import iphone, replica, tum
from aurora3d.io.download import extract_from_remote_zip
from aurora3d.io.frames import FrameScene


def _png16(path, value, shape=(6, 8)):
    Image.fromarray(np.full(shape, value, np.uint16)).save(path)


def _rgb(path, shape=(6, 8)):
    Image.fromarray(np.zeros(shape + (3,), np.uint8)).save(path)


def test_tum_names():
    assert tum.sequence_name("fr1_room") == "rgbd_dataset_freiburg1_room"
    assert tum.sequence_url("fr3_long_office_household").endswith(
        "/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz")
    with pytest.raises(ValueError):
        tum.sequence_name("room")


def test_tum_convert(tmp_path):
    seq = tmp_path / "rgbd_dataset_freiburg1_test"
    (seq / "rgb").mkdir(parents=True)
    (seq / "depth").mkdir()
    rgb_lines, depth_lines = ["# color"], ["# depth"]
    for i in range(4):
        t = 100 + i * 0.1
        _rgb(seq / "rgb" / f"{t:.4f}.png")
        _png16(seq / "depth" / f"{t + 0.005:.4f}.png", 5000)
        rgb_lines.append(f"{t:.4f} rgb/{t:.4f}.png")
        depth_lines.append(f"{t + 0.005:.4f} depth/{t + 0.005:.4f}.png")
    (seq / "rgb.txt").write_text("\n".join(rgb_lines))
    (seq / "depth.txt").write_text("\n".join(depth_lines))
    s = np.sqrt(0.5)
    gt = ["# timestamp tx ty tz qx qy qz qw"]
    # moving along x, rotated 90 deg about z, mocap ends at 100.25 s
    gt += [f"{t:.4f} {t - 100:.4f} 2 3 0 0 {s} {s}" for t in np.arange(99.9, 100.2501, 0.01)]
    (seq / "groundtruth.txt").write_text("\n".join(gt))

    n = tum.convert_tum(seq, tmp_path / "out")
    assert n == 3  # the last frame is after the end of the mocap data
    scene = FrameScene(tmp_path / "out")
    f = scene.load(0)
    assert np.allclose(f.depth, 1.0)
    # pose is taken at depth time (100.005) minus 20 ms
    assert np.allclose(f.pose[:3, 3], [-0.015, 2, 3], atol=1e-4)
    assert np.allclose(f.pose[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6)
    assert np.isclose(scene.intrinsic[0, 0], 525.0)


def _fake_replica(root, n=6):
    res = root / "room0" / "results"
    res.mkdir(parents=True)
    poses = []
    for i in range(n):
        _rgb(res / f"frame{i:06d}.jpg")
        _png16(res / f"depth{i:06d}.png", 6553)
        p = np.eye(4)
        p[0, 3] = i
        poses.append(p.flatten())
    np.savetxt(root / "room0" / "traj.txt", np.array(poses))


def test_replica_convert(tmp_path):
    _fake_replica(tmp_path)
    n = replica.convert_replica(tmp_path / "room0", tmp_path / "out", step=2)
    assert n == 3
    scene = FrameScene(tmp_path / "out")
    assert scene.frame_ids == [0, 2, 4]
    f = scene.load(4)
    assert np.allclose(f.depth, 6553 / 6553.5, atol=1e-3)
    assert f.pose[0, 3] == 4


def _stray_recording(folder, frames=3):
    """Phone held upright: the world up points to the left of the landscape video.
    A bright square in the video and a near square in the depth mark one point."""
    for d in ("depth", "confidence"):
        (folder / d).mkdir(parents=True)
    R = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
    q = Rotation.from_matrix(R).as_quat()
    K = np.array([[60, 0, 31.5], [0, 60, 23.5], [0, 0, 1]])
    np.savetxt(folder / "camera_matrix.csv", K, delimiter=", ")
    rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y"]

    image = np.zeros((48, 64, 3), np.uint8)
    image[20:34, 31:45] = 255
    depth = np.full((24, 32), 3000, np.uint16)
    depth[10:17, 15:22] = 1000
    with av.open(str(folder / "rgb.mp4"), "w") as video:
        stream = video.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(frames):
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                video.mux(packet)
            Image.fromarray(depth).save(folder / "depth" / f"{i:06d}.png")
            Image.fromarray(np.full((24, 32), 2, np.uint8)).save(folder / "confidence" / f"{i:06d}.png")
            rows.append(f"{i / 30}, {i:06d}, 0, 0, 0, {q[0]}, {q[1]}, {q[2]}, {q[3]}, 60, 60, 31.5, 23.5, , ")
        for packet in stream.encode():
            video.mux(packet)
    (folder / "odometry.csv").write_text("\n".join(rows) + "\n")
    # (0.1, 0.05, 1) in the camera, at pixel (37.5, 26.5) of the video
    return R @ np.array([0.1, 0.05, 1.0])


def test_iphone_convert(tmp_path):
    point = _stray_recording(tmp_path / "rec" / "scan")
    with zipfile.ZipFile(tmp_path / "scan.zip", "w") as z:
        for f in (tmp_path / "rec").rglob("*"):
            z.write(f, f.relative_to(tmp_path / "rec"))
    rec = iphone.extract_zip(tmp_path / "scan.zip", tmp_path / "extracted")
    assert rec.name == "scan"

    out = tmp_path / "out"
    assert iphone.convert_stray(rec, out, step=1, width=64) == 3
    scene = FrameScene(out)
    assert (scene.width, scene.height) == (48, 64)
    frame = scene.load(1)
    p = frame.pose[:3, :3].T @ (point - frame.pose[:3, 3])
    u, v = (scene.intrinsic @ p)[:2] / p[2]
    u, v = int(round(u)), int(round(v))
    assert frame.depth[v, u] == pytest.approx(1.0)
    assert frame.color[v, u].min() > 200
    # world up points up in the stored images
    assert (frame.pose[:3, :3].T @ [0, 1, 0])[1] < -0.9
    lidar = np.asarray(Image.open(out / "lidar" / "1.png"))
    assert lidar.shape == (32, 24) and lidar.max() == 3000


class FakeRefiner:
    model_name = "fake"

    def __init__(self):
        self.calls = 0

    def __call__(self, color, lidar):
        self.calls += 1
        assert color.shape == (64, 48, 3) and lidar.shape == (32, 24)
        return np.full((32, 24), 1.5, np.float32)


def test_refine_scene(tmp_path):
    _stray_recording(tmp_path / "rec")
    iphone.convert_stray(tmp_path / "rec", tmp_path / "out", step=1, width=64)
    scene = FrameScene(tmp_path / "out")
    refiner = FakeRefiner()
    assert refine_scene(scene, refiner) == 3
    assert refine_scene(scene, refiner) == 0
    refiner.model_name = "other"
    assert refine_scene(scene, refiner) == 3
    assert refiner.calls == 6

    refined = FrameScene(tmp_path / "out", depth="depth_refined")
    assert refined.frame_ids == scene.frame_ids
    assert (refined.width, refined.height) == (48, 64)
    assert np.allclose(refined.load(2).depth, 1.5)


def test_replica_members():
    assert replica.wanted_member("Replica/room0/traj.txt", "room0")
    assert replica.wanted_member("Replica/room0/results/frame000010.jpg", "room0", step=5)
    assert not replica.wanted_member("Replica/room0/results/depth000011.png", "room0", step=5)
    assert not replica.wanted_member("Replica/room1/results/frame000010.jpg", "room0")
    assert not replica.wanted_member("Replica/room0_mesh.ply", "room0")
    assert not replica.wanted_member("Replica/room0/results/frame000020.jpg", "room0", step=5, max_frames=4)


class RangeHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        m = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if not m:
            return super().do_GET()
        data = (self.server.root / self.path.lstrip("/")).read_bytes()
        a, b = int(m.group(1)), min(int(m.group(2)), len(data) - 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
        self.send_header("Content-Length", str(b - a + 1))
        self.end_headers()
        self.wfile.write(data[a:b + 1])


class BusyHandler(RangeHandler):
    """Every other request gets 429 Too Many Requests, like the ETH server when it is busy."""
    calls = 0

    def do_GET(self):
        BusyHandler.calls += 1
        if BusyHandler.calls % 2:
            self.send_response(429)
            self.send_header("Retry-After", "0")
            self.end_headers()
            return
        super().do_GET()


@pytest.mark.parametrize("ranges,busy", [(True, False), (False, False), (True, True)])
def test_remote_zip(tmp_path, ranges, busy):
    src = tmp_path / "src"
    _fake_replica(src / "Replica", n=10)
    _fake_replica(src / "other", n=2)
    www = tmp_path / "www"
    www.mkdir()
    with zipfile.ZipFile(www / "Replica.zip", "w") as zf:
        for p in sorted((src / "Replica").rglob("*")):
            zf.write(p, p.relative_to(src).as_posix())

    handler = (BusyHandler if busy else RangeHandler) if ranges else SimpleHTTPRequestHandler
    handler = functools.partial(handler, directory=str(www))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.root = www
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/Replica.zip"
        n = extract_from_remote_zip(url, tmp_path / "dest",
                                    lambda m: replica.wanted_member(m, "room0", step=5),
                                    cache_zip=tmp_path / "cache" / "Replica.zip")
    finally:
        server.shutdown()
    assert n == 5  # traj + 2 frames x (rgb, depth)
    assert (tmp_path / "dest" / "Replica" / "room0" / "results" / "depth000005.png").exists()
    assert (tmp_path / "cache" / "Replica.zip").exists() != ranges
    assert replica.convert_replica(tmp_path / "dest" / "Replica" / "room0", tmp_path / "out", step=5) == 2
