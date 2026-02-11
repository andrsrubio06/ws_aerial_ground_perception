#!/usr/bin/env python3
"""Interactive capture of 4+ reference points from a pose topic.

Typical use: place the Turtlebot in 4 corner positions, capture the barycenter
pose from OptiTrack/VRPN, build an axis-aligned rectangle, and derive an ellipse
trajectory that stays inside the rectangle with a safety margin.
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class PoseXYZQ:
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float


def _extract_pose(msg: Any) -> PoseXYZQ:
    # Supports geometry_msgs/PoseStamped and nav_msgs/Odometry (and similar).
    if not hasattr(msg, "pose"):
        raise ValueError("message has no .pose field")

    pose = msg.pose
    if hasattr(pose, "pose"):  # Odometry: PoseWithCovariance -> Pose
        pose = pose.pose

    p = pose.position
    q = pose.orientation
    return PoseXYZQ(
        x=float(p.x),
        y=float(p.y),
        z=float(p.z),
        qx=float(q.x),
        qy=float(q.y),
        qz=float(q.z),
        qw=float(q.w),
    )


def _mean(values: List[float]) -> float:
    return sum(values) / max(1, len(values))


def _capture_burst(latest_ref: Dict[str, Any], n: int, hz: float) -> PoseXYZQ:
    # Capture N samples of the latest pose and average xyz.
    # Quaternion average is not needed for rectangle/ellipse, we keep last.
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    last: Optional[PoseXYZQ] = None

    dt = 1.0 / max(1.0, hz)
    t_end = time.time() + (n * dt)
    while time.time() < t_end:
        msg = latest_ref.get("msg")
        if msg is not None:
            try:
                p = _extract_pose(msg)
                xs.append(p.x)
                ys.append(p.y)
                zs.append(p.z)
                last = p
            except Exception:
                pass
        time.sleep(dt)

    if not xs or last is None:
        raise RuntimeError("no pose samples captured (topic not publishing?)")

    return PoseXYZQ(
        x=_mean(xs),
        y=_mean(ys),
        z=_mean(zs),
        qx=last.qx,
        qy=last.qy,
        qz=last.qz,
        qw=last.qw,
    )


def _ellipse_waypoints(cx: float, cy: float, a: float, b: float, n: int) -> List[Dict[str, float]]:
    pts: List[Dict[str, float]] = []
    for i in range(n):
        t = (2.0 * math.pi) * (i / float(n))
        pts.append({"x": cx + a * math.cos(t), "y": cy + b * math.sin(t)})
    return pts


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture 4 corners and build a rectangle + ellipse.")
    parser.add_argument("--topic", required=True, help="Pose topic (PoseStamped / Odometry).")
    parser.add_argument("--points", type=int, default=4, help="Number of points to capture.")
    parser.add_argument("--samples", type=int, default=30, help="Samples per point (averaged).")
    parser.add_argument("--sample-hz", type=float, default=60.0, help="Sampling frequency.")
    parser.add_argument("--margin", type=float, default=0.20, help="Safety margin (meters).")
    parser.add_argument("--waypoints", type=int, default=60, help="Ellipse waypoint count.")
    parser.add_argument("--out", required=True, help="Output JSON path.")
    args = parser.parse_args()

    try:
        import rospy
        import rostopic
    except Exception as e:
        print(f"[err] ROS imports failed: {e}", file=sys.stderr)
        return 2

    rospy.init_node("capture_rectangle", anonymous=True)

    msg_class, real_topic, _ = rostopic.get_topic_class(args.topic, blocking=False)
    if msg_class is None:
        print(f"[err] cannot resolve topic class for: {args.topic}", file=sys.stderr)
        return 2

    latest: Dict[str, Any] = {"msg": None}

    def _cb(msg):
        latest["msg"] = msg

    sub = rospy.Subscriber(real_topic, msg_class, _cb, queue_size=1)
    _ = sub  # keep reference

    print(f"[info] topic={real_topic} type={msg_class.__name__}")
    print("[info] Place the robot at each corner. Press ENTER to capture.")
    print("[info] Capturing averages; keep the robot still for ~1s each capture.")

    points: List[PoseXYZQ] = []
    for i in range(args.points):
        input(f"\n[{i+1}/{args.points}] Ready? Press ENTER to capture point...")
        # Ensure we have at least one message.
        if latest["msg"] is None:
            print("[info] waiting for first message...")
            try:
                rospy.wait_for_message(real_topic, msg_class, timeout=5.0)
            except Exception as e:
                print(f"[err] no messages on {real_topic}: {e}", file=sys.stderr)
                return 2

        p = _capture_burst(latest, n=args.samples, hz=args.sample_hz)
        points.append(p)
        print(f"[ok] captured: x={p.x:.3f} y={p.y:.3f} z={p.z:.3f}")

    xs = [p.x for p in points]
    ys = [p.y for p in points]
    zs = [p.z for p in points]
    rect = {
        "min_x": min(xs),
        "max_x": max(xs),
        "min_y": min(ys),
        "max_y": max(ys),
        "min_z": min(zs),
        "max_z": max(zs),
    }

    cx = 0.5 * (rect["min_x"] + rect["max_x"])
    cy = 0.5 * (rect["min_y"] + rect["max_y"])
    a = 0.5 * (rect["max_x"] - rect["min_x"]) - float(args.margin)
    b = 0.5 * (rect["max_y"] - rect["min_y"]) - float(args.margin)
    if a <= 0.0 or b <= 0.0:
        print(
            f"[err] margin too large for rectangle: a={a:.3f} b={b:.3f} (reduce --margin)",
            file=sys.stderr,
        )
        return 2

    out = {
        "topic": real_topic,
        "captured_points": [p.__dict__ for p in points],
        "rectangle": rect,
        "ellipse": {"cx": cx, "cy": cy, "a": a, "b": b, "margin": float(args.margin)},
        "ellipse_waypoints_xy": _ellipse_waypoints(cx, cy, a, b, int(args.waypoints)),
        "meta": {"samples_per_point": int(args.samples), "sample_hz": float(args.sample_hz)},
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"\n[done] wrote: {args.out}")
    print(f"[done] rect: x=[{rect['min_x']:.3f}, {rect['max_x']:.3f}] y=[{rect['min_y']:.3f}, {rect['max_y']:.3f}]")
    print(f"[done] ellipse: center=({cx:.3f}, {cy:.3f}) a={a:.3f} b={b:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

