#!/usr/bin/env python3
import os
import csv
import time
from pathlib import Path

import numpy as np


def env_default(key, default=None):
    v = os.getenv(key)
    return default if v is None or v == "" else v


def get_param(rospy, name, default):
    try:
        return rospy.get_param(name, default)
    except Exception:
        return default


def parse_class_names(s):
    if not s:
        return None
    return [p.strip() for p in s.split(",") if p.strip()]


def open_csv(path, header):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    f = p.open("a", newline="")
    w = csv.writer(f)
    if f.tell() == 0:
        w.writerow(header)
    return f, w


def depth_at(depth_img, u, v, window=3):
    if depth_img is None:
        return None
    h, w = depth_img.shape[:2]
    u = int(np.clip(u, 0, w - 1))
    v = int(np.clip(v, 0, h - 1))
    r = window // 2
    x1, x2 = max(0, u - r), min(w, u + r + 1)
    y1, y2 = max(0, v - r), min(h, v + r + 1)
    patch = depth_img[y1:y2, x1:x2].astype(np.float32)
    patch = patch[np.isfinite(patch)]
    patch = patch[patch > 0]
    if patch.size == 0:
        return None
    return float(np.median(patch))


def depth_to_meters(depth, encoding):
    if depth is None:
        return None
    if encoding in ("16UC1", "mono16"):
        return depth / 1000.0
    return depth


def bbox_center(xyxy):
    x1, y1, x2, y2 = xyxy
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def camera_xyz(u, v, z, fx, fy, cx, cy):
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return x, y, z
