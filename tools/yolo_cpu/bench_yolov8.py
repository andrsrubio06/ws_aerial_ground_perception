#!/usr/bin/env python3
import argparse
import csv
import time
from pathlib import Path
import os

import cv2
from ultralytics import YOLO


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
BASE_DIR = Path(__file__).resolve().parent


def iter_images_from_dir(source: str, loop: bool):
    src = Path(source)
    if not src.is_absolute():
        src = BASE_DIR / src
    if not src.exists() or not src.is_dir():
        return None
    files = [p for p in sorted(src.rglob("*")) if p.suffix.lower() in IMG_EXTS]
    if not files:
        raise SystemExit(f"no images found in: {src}")
    while True:
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            yield p, img
        if not loop:
            break


def open_capture(source: str, backend: str):
    if source.isdigit():
        idx = int(source)
        if backend == "v4l2":
            return cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if backend == "gstreamer":
            return cv2.VideoCapture(idx, cv2.CAP_GSTREAMER)
        if backend == "any":
            return cv2.VideoCapture(idx)
        # auto
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        return cap
    if backend == "gstreamer" or backend == "auto":
        cap = cv2.VideoCapture(source, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(source)


def read_frame(cap, retries=20, delay=0.05):
    for _ in range(retries):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True, frame
        time.sleep(delay)
    return False, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="Camera index (e.g., 0) or GStreamer pipeline")
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--csv", default="logs/yolov8_cpu.csv")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--frames", type=int, default=0, help="0 = run until camera stops")
    ap.add_argument("--track-iou", type=float, default=0.5, help="IoU threshold for temporal match ratio")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=int, default=0)
    ap.add_argument("--backend", default="auto", choices=["auto", "v4l2", "gstreamer", "any"])
    ap.add_argument("--loop", action="store_true", help="Loop over images when source is a folder")
    ap.add_argument("--show", action="store_true", help="Show preview window")
    ap.add_argument("--debug", action="store_true", help="Print capture diagnostics")
    args = ap.parse_args()

    def dprint(msg):
        if args.debug:
            print(f"[debug] {msg}", flush=True)

    dprint(f"cwd={Path.cwd()}")
    dprint(f"base_dir={BASE_DIR}")
    dprint(f"source={args.source} backend={args.backend} frames={args.frames} warmup={args.warmup}")

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = BASE_DIR / weights
    if not weights.exists():
        raise SystemExit(f"weights not found: {weights}")
    dprint(f"weights={weights}")

    image_iter = None if args.source.isdigit() else iter_images_from_dir(args.source, args.loop)
    dprint(f"image_mode={image_iter is not None}")
    cap = None
    if image_iter is None:
        cap = open_capture(args.source, args.backend)
        if not cap.isOpened():
            raise SystemExit("camera open failed (try --source 1 or --backend any)")
        if args.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        if args.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if args.fps:
            cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        backend = int(cap.get(cv2.CAP_PROP_BACKEND))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        dprint(f"cap backend={backend} size={w}x{h} fps={fps}")
        ok_probe, frame_probe = read_frame(cap, retries=3, delay=0.05)
        dprint(f"probe read ok={ok_probe} shape={getattr(frame_probe, 'shape', None)}")

    model = YOLO(str(weights))
    cpu_cores = os.cpu_count() or 1

    # Warmup
    dprint("warmup start")
    for _ in range(args.warmup):
        if image_iter is not None:
            try:
                _, frame = next(image_iter)
            except StopIteration:
                break
        else:
            ok, frame = read_frame(cap)
            if not ok:
                raise SystemExit("no frames from camera during warmup (try --source 1 or --backend any)")
        _ = model.predict(frame, imgsz=args.imgsz, device="cpu", verbose=False)
    dprint("warmup done")

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = BASE_DIR / csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    dprint(f"csv_path={csv_path}")

    def box_iou_xyxy(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter = inter_w * inter_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    prev_dets = []

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "frame",
            "t_ms",
            "pre_ms",
            "infer_ms",
            "post_ms",
            "latency_ms",
            "fps_inst",
            "fps_avg",
            "det_count",
            "det_mean_conf",
            "match_ratio",
            "cpu_pct",
        ])
        t_start = time.perf_counter()
        i = 0
        while True:
            if args.frames and i >= args.frames:
                break
            t0 = time.perf_counter()
            cpu0 = time.process_time()
            if image_iter is not None:
                try:
                    _, frame = next(image_iter)
                except StopIteration:
                    break
            else:
                ok, frame = read_frame(cap)
                if not ok:
                    if i == 0:
                        raise SystemExit("no frames from camera (try --source 1 or --backend any)")
                    break
            results = model.predict(frame, imgsz=args.imgsz, device="cpu", verbose=False)
            t1 = time.perf_counter()
            cpu1 = time.process_time()

            latency = (t1 - t0) * 1000.0
            fps_inst = 1.0 / (t1 - t0)
            fps_avg = (i + 1) / (t1 - t_start)
            cpu_pct = ((cpu1 - cpu0) / (t1 - t0)) * 100.0 / cpu_cores

            pre_ms = None
            infer_ms = None
            post_ms = None
            det_count = 0
            det_mean_conf = 0.0
            match_ratio = 0.0
            cur_dets = []

            if results:
                r0 = results[0]
                if hasattr(r0, "speed") and isinstance(r0.speed, dict):
                    pre_ms = float(r0.speed.get("preprocess", 0.0))
                    infer_ms = float(r0.speed.get("inference", 0.0))
                    post_ms = float(r0.speed.get("postprocess", 0.0))
                boxes = getattr(r0, "boxes", None)
                if boxes is not None and boxes.xyxy is not None:
                    xyxy = boxes.xyxy.cpu().numpy()
                    conf = boxes.conf.cpu().numpy() if boxes.conf is not None else None
                    cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else None
                    det_count = int(xyxy.shape[0])
                    if det_count > 0:
                        if conf is not None:
                            det_mean_conf = float(conf.mean())
                        for idx in range(det_count):
                            c = int(cls[idx]) if cls is not None else -1
                            x1, y1, x2, y2 = xyxy[idx].tolist()
                            cur_dets.append((c, (x1, y1, x2, y2)))
                        matches = 0
                        used_prev = set()
                        for c, box in cur_dets:
                            best_j = None
                            best_iou = 0.0
                            for j, (pc, pbox) in enumerate(prev_dets):
                                if j in used_prev or pc != c:
                                    continue
                                iou = box_iou_xyxy(box, pbox)
                                if iou > best_iou:
                                    best_iou = iou
                                    best_j = j
                            if best_j is not None and best_iou >= args.track_iou:
                                matches += 1
                                used_prev.add(best_j)
                        match_ratio = matches / max(det_count, 1)
            prev_dets = cur_dets

            w.writerow([
                i,
                (t1 - t_start) * 1000.0,
                pre_ms,
                infer_ms,
                post_ms,
                latency,
                fps_inst,
                fps_avg,
                det_count,
                det_mean_conf,
                match_ratio,
                cpu_pct,
            ])
            f.flush()
            if args.debug and i < 3:
                dprint(f"wrote frame {i} latency_ms={latency:.2f}")

            if args.show:
                cv2.imshow("yolov8_cpu", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            i += 1
        dprint(f"frames_written={i}")

    if cap is not None:
        cap.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
