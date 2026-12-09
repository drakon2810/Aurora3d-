import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from aurora3d.depth_refine import DepthRefiner, refine_scene
from aurora3d.io.frames import FrameScene
from aurora3d.segmentation import pick_device


def main():
    ap = argparse.ArgumentParser(description="sharper iPhone depth with Prompt Depth Anything, writes depth_refined/")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", help="small, large or a Hugging Face model id (default: large on a GPU or Apple MPS, small on CPU)")
    ap.add_argument("--device")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    scene = FrameScene(args.scene)
    if not (scene.root / "lidar").is_dir():
        sys.exit(f"{scene.root} has no lidar/ folder, only iPhone scans (--iphone) can be refined")
    device = args.device or pick_device()
    refiner = DepthRefiner(args.model or ("small" if device == "cpu" else "large"), device)
    print(f"{refiner.model_name} on {refiner.device}")
    t0 = time.time()
    n = refine_scene(scene, refiner, overwrite=args.overwrite, progress=tqdm)
    print(f"refined depth for {n} frames in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
