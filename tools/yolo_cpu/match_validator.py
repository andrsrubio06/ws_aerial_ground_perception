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

def edge_hist(img, bins=9):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = np.mod(ang, 180.0)
    bin_w = 180.0 / bins
    idx = (ang / bin_w).astype(np.int32)
    idx = np.clip(idx, 0, bins - 1)
    hist = np.bincount(idx.ravel(), weights=mag.ravel(), minlength=bins).astype(np.float32)
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


def hist_sim(a, b):
    # correlation in [-1,1]
    sim = cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_CORREL)
    return max(0.0, min(1.0, (sim + 1.0) / 2.0))

def cosine_sim(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)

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
        self.class_names = self._parse_class_names(args.class_name)
        self.class_ids = self._resolve_class_ids(args)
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
        if isinstance(self.names, list):
            self.names = {i: n for i, n in enumerate(self.names)}

    def _resolve_path(self, p):
        p = Path(p)
        return p if p.is_absolute() else (BASE_DIR / p)

    def _parse_class_names(self, s):
        if not s:
            return None
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return parts or None

    def _resolve_class_ids(self, args):
        if args.class_id is not None:
            return [args.class_id]
        return None

    def _filter_by_class(self, dets):
        if self.class_ids is None:
            return dets
        return [d for d in dets if int(d[5]) in self.class_ids]

    def _resolve_class_ids_from_names(self):
        if self.class_ids is not None:
            return
        if not self.class_names:
            return
        target = [t.lower() for t in self.class_names]
        ids = []
        for k, v in self.names.items():
            if str(v).lower() in target:
                ids.append(int(k))
        self.class_ids = ids if ids else None

    def detect(self, frame):
        if self.kind == "yolov8":
            if self.class_ids is None and self.class_names:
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
        if self.class_ids is None and self.class_names:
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

def resolve_path(p):
    p = Path(p).expanduser()
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (BASE_DIR / p).resolve()

def combined_feat(crop, w_hsv, w_edge):
    h = hsv_hist(crop)
    e = edge_hist(crop)
    return np.concatenate([h * w_hsv, e * w_edge])

def build_prototypes(video_path, detector, args):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"video open failed: {video_path}")
    protos = []
    frame_idx = 0
    processed = 0
    det_frames = 0

    while True:
        if frame_idx % args.stride != 0:
            ok = cap.grab()
            if not ok:
                break
            frame_idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        dets = detector.detect(frame)
        if dets:
            det_frames += 1
            dets = sorted(dets, key=lambda d: d[4], reverse=True)[: args.topk]
            for det in dets:
                crop = get_crop(frame, det[:4])
                if crop is None:
                    continue
                feat = combined_feat(crop, args.w_hsv, args.w_edge)
                cls = int(det[5]) if len(det) > 5 else -1
                best_i = -1
                best_sim = -1.0
                for i, p in enumerate(protos):
                    if p["cls"] != -1 and cls != -1 and p["cls"] != cls:
                        continue
                    sim = cosine_sim(feat, p["feat"])
                    if sim > best_sim:
                        best_sim = sim
                        best_i = i
                if best_i != -1 and best_sim >= args.proto_thresh:
                    p = protos[best_i]
                    p["feat"] = (p["feat"] * p["count"] + feat) / (p["count"] + 1)
                    p["count"] += 1
                    p["conf_sum"] += det[4]
                else:
                    if len(protos) < args.proto_k:
                        protos.append({"feat": feat, "count": 1, "cls": cls, "conf_sum": det[4]})
        frame_idx += 1
        processed += 1
        if args.max_frames and processed >= args.max_frames:
            break

    cap.release()
    # filter by minimum frames
    protos = [p for p in protos if p["count"] >= args.min_proto_frames]
    return protos, processed, det_frames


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
    ap.add_argument("--mode", choices=["perframe", "video"], default="perframe", help="perframe sync or video-level")
    ap.add_argument("--sim-thresh", type=float, default=0.75)
    ap.add_argument("--w-hsv", type=float, default=0.6, help="weight for HSV similarity")
    ap.add_argument("--w-edge", type=float, default=0.4, help="weight for edge similarity")
    ap.add_argument("--min-streak", type=int, default=1, help="require N consecutive matches to count")
    ap.add_argument("--proto-k", type=int, default=3, help="max prototypes per video")
    ap.add_argument("--proto-thresh", type=float, default=0.6, help="similarity threshold to assign to prototype")
    ap.add_argument("--min-proto-frames", type=int, default=5, help="min detections for a prototype")
    ap.add_argument("--topk", type=int, default=1, help="top detections per frame for prototypes")
    ap.add_argument("--stride", type=int, default=5, help="process every Nth frame")
    ap.add_argument("--offset-uav", type=int, default=0)
    ap.add_argument("--offset-ugv", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="logs/match_validator.csv")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--plot-out", default="plots/match_validator.png")
    args = ap.parse_args()

    uav = resolve_path(args.uav)
    ugv = resolve_path(args.ugv)

    det = Detector(args)

    out = Path(args.out)
    if not out.is_absolute():
        out = BASE_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "video":
        # Build prototypes independently per video (no frame sync)
        protos_uav, total_uav, det_uav = build_prototypes(uav, det, args)
        protos_ugv, total_ugv, det_ugv = build_prototypes(ugv, det, args)

        best_sim = 0.0
        best_pair = None
        for pu in protos_uav:
            for pg in protos_ugv:
                if pu["cls"] != -1 and pg["cls"] != -1 and pu["cls"] != pg["cls"]:
                    continue
                sim = cosine_sim(pu["feat"], pg["feat"])
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (pu, pg)
        match = 1 if best_sim >= args.sim_thresh else 0
        print(
            f"video_mode: uav_dets={det_uav}/{total_uav} ugv_dets={det_ugv}/{total_ugv} best_sim={best_sim:.2f} match={match}"
        )
        # save summary csv
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["best_sim", "match", "uav_protos", "ugv_protos", "uav_det_frames", "ugv_det_frames"])
            w.writerow([best_sim, match, len(protos_uav), len(protos_ugv), det_uav, det_ugv])
        return

    cap_uav = cv2.VideoCapture(str(uav))
    cap_ugv = cv2.VideoCapture(str(ugv))
    if not cap_uav.isOpened() or not cap_ugv.isOpened():
        raise SystemExit("video open failed")

    cap_uav.set(cv2.CAP_PROP_POS_FRAMES, args.offset_uav)
    cap_ugv.set(cv2.CAP_PROP_POS_FRAMES, args.offset_ugv)

    rows = []
    frame_idx = 0
    processed = 0
    streak = 0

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
        sim_hsv = 0.0
        sim_edge = 0.0
        match = 0
        conf_uav = best_uav[4] if best_uav else 0.0
        conf_ugv = best_ugv[4] if best_ugv else 0.0

        if best_uav and best_ugv:
            crop_uav = get_crop(f_uav, best_uav[:4])
            crop_ugv = get_crop(f_ugv, best_ugv[:4])
            if crop_uav is not None and crop_ugv is not None:
                h_u = hsv_hist(crop_uav)
                h_g = hsv_hist(crop_ugv)
                e_u = edge_hist(crop_uav)
                e_g = edge_hist(crop_ugv)
                sim_hsv = hist_sim(h_u, h_g)
                sim_edge = hist_sim(e_u, e_g)
                w_sum = args.w_hsv + args.w_edge
                if w_sum <= 0:
                    sim = sim_hsv
                else:
                    sim = (args.w_hsv * sim_hsv + args.w_edge * sim_edge) / w_sum
                match = 1 if sim >= args.sim_thresh else 0

        if match:
            streak += 1
        else:
            streak = 0
        match_streak = 1 if streak >= args.min_streak else 0

        rows.append([frame_idx, conf_uav, conf_ugv, sim_hsv, sim_edge, sim, match, match_streak])
        processed += 1
        frame_idx += 1
        if args.max_frames and processed >= args.max_frames:
            break

    cap_uav.release()
    cap_ugv.release()

    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "conf_uav", "conf_ugv", "hsv_sim", "edge_sim", "sim", "match", "match_streak"])
        w.writerows(rows)

    if rows:
        sims = [r[5] for r in rows]
        match_rate = sum(r[6] for r in rows) / len(rows)
        streak_rate = sum(r[7] for r in rows) / len(rows)
        print(f"frames={len(rows)} match_rate={match_rate:.2f} streak_rate={streak_rate:.2f} mean_sim={np.mean(sims):.2f}")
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
        y = [r[5] for r in rows]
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
