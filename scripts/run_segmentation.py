import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from aurora3d.io.frames import FrameScene
from aurora3d.segmentation import Mask2FormerSegmenter, segment_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", help="tiny, large or a Hugging Face model id (default: large on a GPU or Apple MPS, tiny on CPU)")
    ap.add_argument("--step", type=int, default=5, help="segment every n-th frame (should match projection.frame_step)")
    ap.add_argument("--device")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    scene = FrameScene(args.scene)
    seg = Mask2FormerSegmenter(args.model, args.device)
    print(f"{seg.model_name} on {seg.device}")
    t0 = time.time()
    segment_scene(scene, seg, step=args.step, overwrite=args.overwrite, progress=tqdm)
    print(f"segmentation took {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
