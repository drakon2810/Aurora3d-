import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aurora3d.io.scannet import export_sens, load_scannet_gt, write_gt


def main():
    ap = argparse.ArgumentParser(description="ScanNet scan folder -> frame folder used by the pipeline")
    ap.add_argument("--scan", required=True, help="e.g. scans/scene0000_00 (with .sens and *_vh_clean_2.labels.ply)")
    ap.add_argument("--out", help="default data/<scene id>")
    ap.add_argument("--frame-skip", type=int, default=1)
    ap.add_argument("--max-frames", type=int)
    args = ap.parse_args()

    scan = Path(args.scan)
    scene_id = scan.name
    out = Path(args.out or Path("data") / scene_id)
    n = export_sens(scan / f"{scene_id}.sens", out, args.frame_skip, args.max_frames)
    print(f"exported {n} frames to {out}")

    if (scan / f"{scene_id}_vh_clean_2.labels.ply").exists():
        write_gt(*load_scannet_gt(scan, scene_id), out)
        print("ground truth written")
    else:
        print("no *_vh_clean_2.labels.ply, skipping ground truth")


if __name__ == "__main__":
    main()
