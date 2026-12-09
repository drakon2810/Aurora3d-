import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aurora3d.io import iphone, replica, tum
from aurora3d.io.download import download, extract_from_remote_zip, extract_tar

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "data" / "downloads"


def prepare_tum(name, out, step, max_frames):
    path = Path(name)
    if path.is_dir():
        seq_dir = path
    else:
        seq = tum.sequence_name(name)
        seq_dir = DOWNLOADS / seq
        if not (seq_dir / "rgb.txt").exists():
            archive = download(tum.sequence_url(name), DOWNLOADS / f"{seq}.tgz")
            print("extracting")
            extract_tar(archive, DOWNLOADS)
            archive.unlink()
    n = tum.convert_tum(seq_dir, out, step=step, max_frames=max_frames)
    print(f"{n} frames -> {out}")


def prepare_replica(name, out, step, max_frames):
    path = Path(name)
    if path.is_dir():
        scene_dir = path
    else:
        if name not in replica.SCENES:
            sys.exit(f"unknown Replica scene '{name}', choose from {', '.join(replica.SCENES)}")
        target = DOWNLOADS / "replica"
        found = list(target.rglob(f"{name}/traj.txt"))
        if not found:
            extract_from_remote_zip(
                replica.ZIP_URL, target,
                lambda m: replica.wanted_member(m, name, step, max_frames),
                cache_zip=DOWNLOADS / "Replica.zip",
            )
            found = list(target.rglob(f"{name}/traj.txt"))
        scene_dir = found[0].parent
    n = replica.convert_replica(scene_dir, out, step=step, max_frames=max_frames)
    print(f"{n} frames -> {out}")


def prepare_iphone(name, out, step, max_frames):
    path = Path(name)
    if path.suffix.lower() == ".zip":
        target = DOWNLOADS / "iphone" / path.stem
        if not list(target.rglob("odometry.csv")):
            print("extracting")
            iphone.extract_zip(path, target)
        path = target
    n = iphone.convert_stray(path, out, step=step, max_frames=max_frames)
    print(f"{n} frames -> {out}")


def main():
    ap = argparse.ArgumentParser(description="download and convert public RGB-D datasets")
    ap.add_argument("dataset", choices=["tum", "replica", "iphone"])
    ap.add_argument("name", help="tum: fr1_room, fr3_long_office_household, ... or a folder; "
                                 "replica: room0, office0, ... or a folder; "
                                 "iphone: Stray Scanner recording, a folder or its .zip")
    ap.add_argument("--out")
    ap.add_argument("--step", type=int, help="keep every n-th frame (default: tum 1, replica 5, iphone 5)")
    ap.add_argument("--max-frames", type=int)
    args = ap.parse_args()

    path = Path(args.name)
    short = path.stem if path.suffix.lower() == ".zip" else path.name
    out = Path(args.out) if args.out else ROOT / "data" / f"{args.dataset}_{short}"
    if args.dataset == "tum":
        prepare_tum(args.name, out, args.step or 1, args.max_frames)
    elif args.dataset == "replica":
        prepare_replica(args.name, out, args.step or 5, args.max_frames)
    else:
        prepare_iphone(args.name, out, args.step or 5, args.max_frames)


if __name__ == "__main__":
    main()
