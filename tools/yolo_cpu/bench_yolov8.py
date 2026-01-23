#!/usr/bin/env python3
import argparse
import csv
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def open_capture(source: str):
    if source.isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(source, cv2.CAP_GSTREAMER)
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="Camera index (e.g., 0) or GStreamer pipeline")
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--csv", default="logs/yolov8_cpu.csv")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--frames", type=int, default=0, help="0 = run until camera stops")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="Show preview window")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"weights not found: {weights}")

    cap = open_capture(args.source)
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if args.fps:
        cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    model = YOLO(str(weights))

    # Warmup
    for _ in range(args.warmup):
        ok, frame = cap.read()
        if not ok:
            break
        _ = model.predict(frame, imgsz=args.imgsz, device="cpu", verbose=False)

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_ms", "latency_ms", "fps_inst", "fps_avg"])
        t_start = time.perf_counter()
        i = 0
        while True:
            if args.frames and i >= args.frames:
                break
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            _ = model.predict(frame, imgsz=args.imgsz, device="cpu", verbose=False)
            t1 = time.perf_counter()

            latency = (t1 - t0) * 1000.0
            fps_inst = 1.0 / (t1 - t0)
            fps_avg = (i + 1) / (t1 - t_start)
            w.writerow([i, (t1 - t_start) * 1000.0, latency, fps_inst, fps_avg])

            if args.show:
                cv2.imshow("yolov8_cpu", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            i += 1

    cap.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
