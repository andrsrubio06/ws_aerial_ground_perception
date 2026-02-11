#!/usr/bin/env python3
"""
Create a small YOLO dataset skeleton from a single video.

What this does:
- Extract frames at a target FPS
- Split into train/val
- Create empty YOLO label files (so "negative" frames are valid)
- Write a portable data.yaml (path: .)

You still need to label the frames (labels/*.txt) with a tool of your choice.

Example:
  python3 tools/yolo_cpu/video_to_yolo_dataset.py \\
    --video tools/yolo_cpu/videos/colab_obj.mp4 \\
    --out-dir tools/yolo_cpu/data_colab_obj \\
    --fps 2 --val-ratio 0.1 --class-name colab_obj
"""

import argparse
import random
import shutil
from pathlib import Path


def _resolve_under(base: Path, maybe_rel: str) -> Path:
    p = Path(maybe_rel)
    return p if p.is_absolute() else (base / p).resolve()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to input video (mp4/avi/mov/...)")
    ap.add_argument(
        "--out-dir",
        default="data_colab_obj",
        help="Dataset output dir (will create images/ and labels/ inside)",
    )
    ap.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate (Hz)")
    ap.add_argument("--skip-seconds", type=float, default=0.0, help="Skip N seconds from the start")
    ap.add_argument("--max-frames", type=int, default=0, help="Limit number of extracted frames (0=all)")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--class-name", default="colab_obj")
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing images/labels under out-dir",
    )
    args = ap.parse_args()

    try:
        import cv2  # type: ignore
    except Exception as e:
        raise SystemExit(f"OpenCV (cv2) is required. Import failed: {e}")

    base = Path(__file__).resolve().parent
    video = _resolve_under(base, args.video)
    if not video.exists():
        raise SystemExit(f"video not found: {video}")

    out_dir = _resolve_under(base, args.out_dir)
    img_train = out_dir / "images" / "train"
    img_val = out_dir / "images" / "val"
    lab_train = out_dir / "labels" / "train"
    lab_val = out_dir / "labels" / "val"
    tmp_dir = out_dir / "_tmp_frames"

    if args.force:
        shutil.rmtree(out_dir / "images", ignore_errors=True)
        shutil.rmtree(out_dir / "labels", ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        # If the user reruns without --force, avoid mixing old+new frames.
        for p in (img_train, img_val, lab_train, lab_val):
            if p.exists() and any(p.iterdir()):
                raise SystemExit(f"out-dir not empty (use --force): {out_dir}")

    for p in (tmp_dir, img_train, img_val, lab_train, lab_val):
        p.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"failed to open video: {video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps < 1.0:
        src_fps = 30.0
    fps = max(float(args.fps), 0.1)
    step = max(int(round(src_fps / fps)), 1)

    start_frame = int(max(args.skip_seconds, 0.0) * src_fps)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    extracted = []
    frame_idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            saved += 1
            out = tmp_dir / f"frame_{saved:06d}.jpg"
            if not cv2.imwrite(str(out), frame):
                raise SystemExit(f"failed to write: {out}")
            extracted.append(out)
            if args.max_frames and saved >= args.max_frames:
                break
        frame_idx += 1

    cap.release()

    if not extracted:
        raise SystemExit("no frames extracted (check --fps / --skip-seconds / video)")

    random.seed(args.seed)
    random.shuffle(extracted)
    n_val = int(len(extracted) * float(args.val_ratio))
    val_set = set(extracted[:n_val])

    def move_pair(src_img: Path, dst_img_dir: Path, dst_lab_dir: Path) -> None:
        dst_img = dst_img_dir / src_img.name
        src_img.replace(dst_img)
        # Empty label file: valid "no objects" sample until you annotate it.
        (dst_lab_dir / f"{dst_img.stem}.txt").write_text("")

    for src_img in extracted:
        if src_img in val_set:
            move_pair(src_img, img_val, lab_val)
        else:
            move_pair(src_img, img_train, lab_train)

    # Cleanup tmp dir if empty.
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                "path: .",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                f"names: ['{args.class_name}']",
            ]
        )
        + "\n"
    )

    print(f"[ok] video: {video}")
    print(f"[ok] out: {out_dir}")
    print(f"[ok] extracted: {len(extracted)} frames @ ~{fps} Hz (src_fps={src_fps:.2f}, step={step})")
    print(f"[ok] train: {len(extracted) - n_val}  val: {n_val}")
    print(f"[ok] data.yaml: {data_yaml}")


if __name__ == "__main__":
    main()

