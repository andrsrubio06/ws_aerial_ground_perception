#!/usr/bin/env python3
"""Fast UAV/UGV object match validator using YOLO + color histogram similarity."""
import argparse
import csv
import time
from pathlib import Path
import sys

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent


def hsv_hist(img, bins=16):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def hist_sim(a, b):
    # correlation in [-1,1]
    sim = cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_CORREL)
    return max(0.0, min(1.0, (sim + 1.0) / 2.0))


def get_crop(frame, xyxy, pad=0.05):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = x2 - x1
    bh = y2 - y1
    x1 = max(0, int(x1 - bw * pad))
    y1 = max(0, int(y1 - bh * pad))
    x2 = min(w - 1, int(x2 + bw * pad))
    y2 = min(h - 1, int(y2 + bh * pad))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


class Detector:
    def __init__(self, args):
        self.args = args
        self.model = None
        self.names = {}
        self.kind = args.model
        self.class_ids = self._resolve_classes(args)
        if self.kind == "yolov8":
            from ultralytics import YOLO
            self.model = YOLO(str(self._resolve_path(args.weights)))
            self.names = self.model.names if hasattr(self.model, "names") else {}
        else:
            yolov7_dir = self._resolve_path(args.yolov7_dir)
            sys.path.insert(0, str(yolov7_dir))
            import torch
            from models.experimental import attempt_load
            self.torch = torch
            self.device = torch.device("cpu")
            self.model = attempt_load(str(self._resolve_path(args.weights)), map_location=self.device)
            self.model.eval()
            torch.set_grad_enabled(False)
            self.names = self.model.names if hasattr(self.model, "names") else {}
            from utils.datasets import letterbox
            from utils.general import check_img_size, non_max_suppression
            self.letterbox = letterbox
            self.check_img_size = check_img_size
            self.nms = non_max_suppression
            self.stride = int(self.model.stride.max())

    def _resolve_path(self, p):
        p = Path(p)
        return p if p.is_absolute() else (BASE_DIR / p)

    def _resolve_classes(self, args):
        if args.class_id is not None:
            return [args.class_id]
        if args.class_name:
            # resolve after model init if possible
            return None
        return None

    def _filter_by_class(self, dets):
        if self.class_ids is None:
            return dets
        return [d for d in dets if int(d[5]) in self.class_ids]

    def _resolve_class_ids_from_names(self):
        if self.class_ids is not None:
            return
        if not self.args.class_name:
            return
        target = self.args.class_name
        ids = []
        for k, v in self.names.items():
            if v == target:
                ids.append(int(k))
        self.class_ids = ids if ids else None

    def detect(self, frame):
        if self.kind == "yolov8":
            if self.class_ids is None and self.args.class_name:
                self._resolve_class_ids_from_names()
            results = self.model.predict(
                frame,
                imgsz=self.args.imgsz,
                conf=self.args.conf,
                device="cpu",
                verbose=False,
                classes=self.class_ids,
            )
            if not results:
                return []
            r0 = results[0]
            boxes = r0.boxes
            if boxes is None or boxes.xyxy is None:
                return []
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy() if boxes.conf is not None else None
            cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else None
            dets = []
            for i in range(xyxy.shape[0]):
                c = int(cls[i]) if cls is not None else -1
                s = float(conf[i]) if conf is not None else 0.0
                dets.append([*xyxy[i].tolist(), s, c])
            return dets

        # yolov7
        if self.class_ids is None and self.args.class_name:
            self._resolve_class_ids_from_names()
        img = self.letterbox(frame, self.args.imgsz, stride=self.stride)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        img = self.torch.from_numpy(img).to(self.device).float() / 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
        with self.torch.no_grad():
            pred = self.model(img)[0]
        dets = self.nms(pred, self.args.conf, self.args.iou)
        if not dets:
            return []
        out = []
        for row in dets[0].cpu().numpy():
            x1, y1, x2, y2, conf, cls = row.tolist()
            if self.class_ids is not None and int(cls) not in self.class_ids:
                continue
            out.append([x1, y1, x2, y2, conf, int(cls)])
        return out


def pick_best(dets):
    if not dets:
        return None
    dets = sorted(dets, key=lambda d: d[4], reverse=True)
    return dets[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uav", required=True, help="UAV video path")
    ap.add_argument("--ugv", required=True, help="UGV video path")
    ap.add_argument("--model", choices=["yolov8", "yolov7"], default="yolov8")
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--yolov7-dir", default="yolov7")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--class-name", default=None, help="filter by class name (e.g., cup)")
    ap.add_argument("--class-id", type=int, default=None, help="filter by class id")
    ap.add_argument("--sim-thresh", type=float, default=0.75)
    ap.add_argument("--stride", type=int, default=5, help="process every Nth frame")
    ap.add_argument("--offset-uav", type=int, default=0)
    ap.add_argument("--offset-ugv", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="logs/match_validator.csv")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--plot-out", default="plots/match_validator.png")
    args = ap.parse_args()

    uav = Path(args.uav)
    ugv = Path(args.ugv)
    if not uav.is_absolute():
        uav = BASE_DIR / uav
    if not ugv.is_absolute():
        ugv = BASE_DIR / ugv

    cap_uav = cv2.VideoCapture(str(uav))
    cap_ugv = cv2.VideoCapture(str(ugv))
    if not cap_uav.isOpened() or not cap_ugv.isOpened():
        raise SystemExit("video open failed")

    cap_uav.set(cv2.CAP_PROP_POS_FRAMES, args.offset_uav)
    cap_ugv.set(cv2.CAP_PROP_POS_FRAMES, args.offset_ugv)

    det = Detector(args)

    out = Path(args.out)
    if not out.is_absolute():
        out = BASE_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    frame_idx = 0
    processed = 0

    while True:
        # skip stride-1 frames
        if frame_idx % args.stride != 0:
            ok1 = cap_uav.grab()
            ok2 = cap_ugv.grab()
            if not ok1 or not ok2:
                break
            frame_idx += 1
            continue

        ok1, f_uav = cap_uav.read()
        ok2, f_ugv = cap_ugv.read()
        if not ok1 or not ok2:
            break

        dets_uav = det.detect(f_uav)
        dets_ugv = det.detect(f_ugv)
        best_uav = pick_best(dets_uav)
        best_ugv = pick_best(dets_ugv)

        sim = 0.0
        match = 0
        conf_uav = best_uav[4] if best_uav else 0.0
        conf_ugv = best_ugv[4] if best_ugv else 0.0

        if best_uav and best_ugv:
            crop_uav = get_crop(f_uav, best_uav[:4])
            crop_ugv = get_crop(f_ugv, best_ugv[:4])
            if crop_uav is not None and crop_ugv is not None:
                h_u = hsv_hist(crop_uav)
                h_g = hsv_hist(crop_ugv)
                sim = hist_sim(h_u, h_g)
                match = 1 if sim >= args.sim_thresh else 0

        rows.append([frame_idx, conf_uav, conf_ugv, sim, match])
        processed += 1
        frame_idx += 1
        if args.max_frames and processed >= args.max_frames:
            break

    cap_uav.release()
    cap_ugv.release()

    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "conf_uav", "conf_ugv", "hist_sim", "match"])
        w.writerows(rows)

    if rows:
        sims = [r[3] for r in rows]
        match_rate = sum(r[4] for r in rows) / len(rows)
        print(f"frames={len(rows)} match_rate={match_rate:.2f} mean_sim={np.mean(sims):.2f}")
    else:
        print("no frames processed")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            print("[warn] matplotlib not available; skip plot")
            return
        x = [r[0] for r in rows]
        y = [r[3] for r in rows]
        plt.figure(figsize=(10, 4))
        plt.plot(x, y, linewidth=1)
        plt.axhline(args.sim_thresh, color="r", linestyle="--", label="threshold")
        plt.ylim(0, 1)
        plt.xlabel("frame")
        plt.ylabel("hist_sim")
        plt.title("UAV vs UGV similarity")
        plt.legend()
        pout = Path(args.plot_out)
        if not pout.is_absolute():
            pout = BASE_DIR / pout
        pout.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(pout, dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
