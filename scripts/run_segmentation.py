import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from aurora3d.io.frames import FrameScene
from aurora3d.segmentation import Mask2FormerSegmenter, instance_scene, pick_device, segment_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", help="tiny, large or a Hugging Face model id (default: large on a GPU or Apple MPS, tiny on CPU)")
    ap.add_argument("--step", type=int, default=5, help="segment every n-th frame (should match projection.frame_step)")
    ap.add_argument("--device")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--instances", action="store_true",
                    help="save object masks to inst/ with the panoptic model instead of class labels")
    args = ap.parse_args()

    scene = FrameScene(args.scene)
    if args.instances and not args.model and (args.device or pick_device()) == "cpu":
        print("no GPU, skipping instance masks: objects will be split by geometry only")
        (scene.root / "inst").mkdir(exist_ok=True)
        (scene.root / "inst" / "skipped").touch()
        return
    model = args.model or ("panoptic" if args.instances else None)
    seg = Mask2FormerSegmenter(model, args.device)
    print(f"{seg.model_name} on {seg.device}")
    t0 = time.time()
    run = instance_scene if args.instances else segment_scene
    run(scene, seg, step=args.step, overwrite=args.overwrite, progress=tqdm)
    print(f"{'instance masks' if args.instances else 'segmentation'} took {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
