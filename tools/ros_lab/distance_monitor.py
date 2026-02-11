#!/usr/bin/env python3
"""Monitor distance between two pose topics (OptiTrack/VRPN) and optionally log CSV."""

import argparse
import csv
import math
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple


def _extract_xyz(msg: Any) -> Tuple[float, float, float]:
    if not hasattr(msg, "pose"):
        raise ValueError("message has no .pose field")
    pose = msg.pose
    if hasattr(pose, "pose"):  # Odometry
        pose = pose.pose
    p = pose.position
    return float(p.x), float(p.y), float(p.z)


def main() -> int:
    parser = argparse.ArgumentParser(description="Distance monitor between two pose topics.")
    parser.add_argument("--a", required=True, help="Pose topic A.")
    parser.add_argument("--b", required=True, help="Pose topic B.")
    parser.add_argument("--rate", type=float, default=10.0, help="Print/log rate (Hz).")
    parser.add_argument("--out", default="", help="Optional CSV output path.")
    args = parser.parse_args()

    try:
        import rospy
        import rostopic
    except Exception as e:
        print(f"[err] ROS imports failed: {e}", file=sys.stderr)
        return 2

    rospy.init_node("distance_monitor", anonymous=True)

    def _resolve(topic: str):
        msg_class, real_topic, _ = rostopic.get_topic_class(topic, blocking=False)
        if msg_class is None:
            raise RuntimeError(f"cannot resolve topic class for: {topic}")
        return msg_class, real_topic

    try:
        a_cls, a_topic = _resolve(args.a)
        b_cls, b_topic = _resolve(args.b)
    except Exception as e:
        print(f"[err] {e}", file=sys.stderr)
        return 2

    latest: Dict[str, Optional[Any]] = {"a": None, "b": None}

    def _cb_a(msg):
        latest["a"] = msg

    def _cb_b(msg):
        latest["b"] = msg

    rospy.Subscriber(a_topic, a_cls, _cb_a, queue_size=1)
    rospy.Subscriber(b_topic, b_cls, _cb_b, queue_size=1)

    writer = None
    f_csv = None
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        f_csv = open(args.out, "w", newline="", encoding="utf-8")
        writer = csv.writer(f_csv)
        writer.writerow(["t_wall", "ax", "ay", "az", "bx", "by", "bz", "dist_m"])
        f_csv.flush()
        print(f"[info] logging CSV: {args.out}")

    rate = rospy.Rate(max(1.0, float(args.rate)))
    try:
        while not rospy.is_shutdown():
            a_msg = latest["a"]
            b_msg = latest["b"]
            if a_msg is None or b_msg is None:
                print("[wait] waiting for both topics...")
                rate.sleep()
                continue
            try:
                ax, ay, az = _extract_xyz(a_msg)
                bx, by, bz = _extract_xyz(b_msg)
                d = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)
            except Exception as e:
                print(f"[warn] failed to compute distance: {e}")
                rate.sleep()
                continue

            t = time.time()
            print(f"dist={d:.3f} m | A=({ax:.2f},{ay:.2f},{az:.2f}) B=({bx:.2f},{by:.2f},{bz:.2f})")
            if writer:
                writer.writerow([f"{t:.6f}", ax, ay, az, bx, by, bz, d])
                f_csv.flush()
            rate.sleep()
    finally:
        if f_csv:
            f_csv.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

