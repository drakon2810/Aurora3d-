"""Main entry point: sets up .venv, runs the needed steps and opens the viewer.

    python run.py                                   synthetic demo room
    python run.py --tum fr1_room                    TUM RGB-D sequence (downloaded automatically)
    python run.py --replica room0                   Replica scene from NICE-SLAM (downloaded automatically)
    python run.py --iphone ~/Downloads/scan.zip     iPhone LiDAR recording from Stray Scanner (zip or folder)
    python run.py --iphone scan.zip --refine-depth  same, depth sharpened with Prompt Depth Anything
    python run.py --scannet scans/scene0000_00      ScanNet scan (.sens + GT files)
    python run.py --scene data/my_scene             own scene in the frame layout (see README)

Steps whose results already exist are skipped, --recompute forces them.
Only the standard library is used here, everything else goes into .venv.
"""

import argparse
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
SCRIPTS = ROOT / "scripts"
SUPPORTED = [(3, 12), (3, 11), (3, 10)]


def venv_python():
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def python_version(cmd):
    try:
        out = subprocess.run(cmd + ["-c", "import sys; print(*sys.version_info[:2])"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    major, minor = out.stdout.split()
    return int(major), int(minor)


def find_base_python():
    if sys.version_info[:2] in SUPPORTED:
        return [sys.executable]
    candidates = []
    for major, minor in SUPPORTED:
        if os.name == "nt":
            candidates.append(["py", f"-{major}.{minor}"])
        exe = shutil.which(f"python{major}.{minor}")
        if exe:
            candidates.append([exe])
    for cmd in candidates:
        if python_version(cmd) in SUPPORTED:
            return cmd
    sys.exit(
        f"Need Python 3.10-3.12 (Open3D does not support {sys.version_info[0]}.{sys.version_info[1]} yet).\n"
        "macOS:   brew install python@3.12\n"
        "Windows: install Python 3.12 from python.org\n"
        "then run this script again."
    )


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def ensure_venv():
    py = venv_python()
    if py.exists() and python_version([str(py)]) not in SUPPORTED:
        print("existing .venv uses an unsupported Python, recreating it")
        shutil.rmtree(VENV)
    if not py.exists():
        base = find_base_python()
        print(f"creating .venv with {' '.join(base)}")
        run(base + ["-m", "venv", VENV])
        run([py, "-m", "pip", "install", "--upgrade", "pip"])
    return py


def ensure_requirements(py, name):
    req = ROOT / name
    stamp = VENV / f".{name}.sha1"
    digest = hashlib.sha1(req.read_bytes()).hexdigest()
    if stamp.exists() and stamp.read_text().strip() == digest:
        return
    run([py, "-m", "pip", "install", "--disable-pip-version-check", "-r", req])
    stamp.write_text(digest)


def has_files(folder, pattern="*"):
    return folder.is_dir() and any(folder.glob(pattern))


def prepare_scene(py, args):
    if args.scannet:
        scan = Path(args.scannet).resolve()
        scene = ROOT / "data" / scan.name
        if args.recompute or not has_files(scene / "depth"):
            cmd = [py, SCRIPTS / "prepare_scannet.py", "--scan", scan, "--out", scene]
            if args.max_frames:
                cmd += ["--max-frames", args.max_frames]
            run(cmd)
        return scene
    for dataset in ("tum", "replica", "iphone"):
        name = getattr(args, dataset)
        if not name:
            continue
        path = Path(name).expanduser()
        if path.exists():
            name = str(path.resolve())
        short = path.stem if path.suffix.lower() == ".zip" else path.name
        scene = ROOT / "data" / f"{dataset}_{short}"
        if args.recompute:
            # frame numbering can change, so old segmentation must go too
            shutil.rmtree(scene, ignore_errors=True)
        if not has_files(scene / "depth"):
            cmd = [py, SCRIPTS / "prepare_dataset.py", dataset, name, "--out", scene]
            if args.max_frames:
                cmd += ["--max-frames", args.max_frames]
            run(cmd)
        return scene
    if args.scene:
        scene = Path(args.scene).resolve()
        if not has_files(scene / "depth"):
            sys.exit(f"{scene} has no depth/ folder, see 'Scene format' in README.md")
        return scene
    scene = ROOT / "data" / "synthetic_room"
    if args.recompute or not (scene / "gt" / "gt_points.npz").exists() or not (scene / "seg" / "classes.txt").exists():
        shutil.rmtree(scene, ignore_errors=True)
        run([py, SCRIPTS / "make_synthetic_scene.py", "--out", scene])
    return scene


def segment(py, scene, args):
    """Runs the missing 2D steps, returns True if anything was computed."""
    todo = []
    seg, inst = scene / "seg", scene / "inst"
    # older versions saved 20 ScanNet classes and no classes.txt, those are redone with all 150
    old_seg = has_files(seg, "*.png") and not (seg / "classes.txt").exists()
    if args.resegment or old_seg or not has_files(seg, "*.png"):
        todo.append(("2D segmentation", [], old_seg))
    old_inst = has_files(inst, "*.png") and not (inst / "classes.txt").exists()
    if args.resegment or old_seg or old_inst or not (has_files(inst, "*.png") or (inst / "skipped").exists()):
        todo.append(("instance masks", ["--instances"], old_seg or old_inst))
    for what, extra, old in todo:
        if old:
            print(f"\n{what} have the old 20 classes, running Mask2Former again for all 150")
        else:
            print(f"\nno {what} yet, running Mask2Former (first run downloads the model)")
        ensure_requirements(py, "requirements-seg.txt")
        cmd = [py, SCRIPTS / "run_segmentation.py", "--scene", scene, "--step", args.frame_step] + extra
        if args.seg_model and not extra:
            cmd += ["--model", args.seg_model]
        if args.resegment or old:
            cmd.append("--overwrite")
        run(cmd)
    return bool(todo)


def refine_depth(py, scene, args):
    """Sharper depth for iPhone scans, returns True if anything was computed."""
    if not has_files(scene / "lidar"):
        # converted before the LiDAR depth was kept, the frames come out the same
        cmd = [py, SCRIPTS / "prepare_dataset.py", "iphone", Path(args.iphone).expanduser().resolve(), "--out", scene]
        if args.max_frames:
            cmd += ["--max-frames", args.max_frames]
        run(cmd)
    refined = scene / "depth_refined"
    n = len(list((scene / "depth").glob("*.png")))
    stamp = refined / "model.txt"
    wanted = {"small": "vits", "large": "vitl"}.get(args.depth_model, args.depth_model)
    same_model = not wanted or (stamp.exists() and wanted in stamp.read_text())
    if stamp.exists() and len(list(refined.glob("*.png"))) == n and same_model:
        return False
    print("\nrefining the LiDAR depth with Prompt Depth Anything (first run downloads the model)")
    ensure_requirements(py, "requirements-seg.txt")
    cmd = [py, SCRIPTS / "refine_depth.py", "--scene", scene]
    if args.depth_model:
        cmd += ["--model", args.depth_model]
    run(cmd)
    return True


def inpaint(py, out):
    """LaMa paints the floor under the furniture, the viewer shows it when an object is moved."""
    if "floor_patches" in json.loads((out / "meta.json").read_text()):
        return
    print("\npainting the floor under the furniture with LaMa (first run downloads the model, 93 MB)")
    ensure_requirements(py, "requirements-inpaint.txt")
    run([py, SCRIPTS / "inpaint_floor.py", "--out", out])


def settings_changed(out, args):
    try:
        cfg = json.loads((out / "metrics.json").read_text())["config"]
        if args.voxel and abs(cfg["reconstruction"]["voxel_size"] - args.voxel) > 1e-9:
            return True
        if cfg["reconstruction"].get("depth", "depth") != ("depth_refined" if args.refine_depth else "depth"):
            return True
        return cfg.get("texture", {}).get("enabled", False) == args.no_texture
    except (OSError, ValueError, KeyError):
        return True


def reconstruct(py, scene, out, args, changed=False):
    if (out / "meta.json").exists() and not (args.recompute or changed or settings_changed(out, args)):
        print(f"\nresults already in {out.relative_to(ROOT)}, use --recompute to redo them")
        return
    if args.recompute:
        shutil.rmtree(out, ignore_errors=True)
    cmd = [py, SCRIPTS / "run_pipeline.py", "--scene", scene, "--out", out,
           "--weighting", args.weighting, "--frame-step", args.frame_step]
    if args.mesh:
        cmd += ["--mesh", Path(args.mesh).resolve()]
    if args.voxel:
        cmd += ["--voxel", args.voxel]
    if args.no_texture:
        cmd.append("--no-texture")
    if args.refine_depth:
        cmd += ["--depth", "depth_refined"]
    run(cmd)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(port, url_path, open_browser):
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    for p in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), handler)
            break
        except OSError:
            continue
    else:
        sys.exit(f"no free port in {port}-{port + 19}")
    url = f"http://127.0.0.1:{server.server_port}/{url_path}"
    print(f"\nviewer: {url}\npress Ctrl+C to stop")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    ap = argparse.ArgumentParser(description="Aurora3D: semantic 3D reconstruction of a room")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--scene", help="scene folder in the frame layout (color/ depth/ pose/ intrinsic/)")
    src.add_argument("--tum", help="TUM RGB-D sequence: fr1_room, fr1_desk, fr3_long_office_household, ... or a folder")
    src.add_argument("--replica", help="Replica scene: room0..room2, office0..office4, or a folder")
    src.add_argument("--iphone", help="iPhone LiDAR recording from the Stray Scanner app, its .zip or folder")
    src.add_argument("--scannet", help="ScanNet scan folder, e.g. scans/scene0000_00")
    ap.add_argument("--max-frames", type=int, help="convert at most this many frames")
    ap.add_argument("--refine-depth", action="store_true",
                    help="iPhone only: sharpen the LiDAR depth with Prompt Depth Anything before building the mesh")
    ap.add_argument("--depth-model", help="for --refine-depth: small or large (default: large on a GPU or Apple MPS, small on CPU)")
    ap.add_argument("--mesh", help="use an existing mesh instead of TSDF")
    ap.add_argument("--voxel", type=float, help="TSDF voxel size in m, e.g. 0.01 for a finer mesh (default 0.02)")
    ap.add_argument("--no-texture", action="store_true", help="skip the texture atlas, the viewer then shows vertex colours")
    ap.add_argument("--inpaint", action="store_true",
                    help="paint the floor under the furniture with LaMa, so moved objects leave no hole in the viewer")
    ap.add_argument("--out", help="name of the result folder in output/ (default: scene name)")
    ap.add_argument("--weighting", choices=["uniform", "weighted"], default="weighted")
    ap.add_argument("--frame-step", type=int, help="use every n-th frame for segmentation and projection "
                                                    "(default: about 400 frames per scene)")
    ap.add_argument("--seg-model", help="Mask2Former: tiny or large (default: large on a GPU or Apple MPS, tiny on CPU)")
    ap.add_argument("--recompute", action="store_true", help="redo all steps even if results exist")
    ap.add_argument("--resegment", action="store_true", help="run Mask2Former again")
    ap.add_argument("--test", action="store_true", help="run the unit tests and exit")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-viewer", action="store_true", help="only compute, do not start the viewer")
    args = ap.parse_args()
    if args.refine_depth and not args.iphone:
        ap.error("--refine-depth works only with --iphone, the network needs the LiDAR depth as a hint")

    py = ensure_venv()
    ensure_requirements(py, "requirements.txt")
    if args.test:
        run([py, "-m", "pytest", "-q"])
        return

    scene = prepare_scene(py, args)
    out = ROOT / "output" / (args.out or scene.name + ("_refined" if args.refine_depth else ""))
    if args.frame_step is None:
        n = len(list((scene / "depth").glob("*.png")))
        args.frame_step = max(1, round(n / 400))
    changed = segment(py, scene, args)
    if args.refine_depth:
        changed = refine_depth(py, scene, args) or changed
    reconstruct(py, scene, out, args, changed)
    if args.inpaint:
        inpaint(py, out)

    if not args.no_viewer:
        serve(args.port, f"viewer/?data=../output/{out.name}", not args.no_browser)


if __name__ == "__main__":
    main()
