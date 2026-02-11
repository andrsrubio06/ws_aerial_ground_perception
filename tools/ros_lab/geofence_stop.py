#!/usr/bin/env python3
"""Geofence kill-switch for a lab workspace rectangle.

Reads a rectangle JSON produced by capture_rectangle.py and watches UGV/UAV poses.
If either robot leaves the rectangle (optionally shrunk by an extra margin), it:
- publishes a zero Twist to Kobuki cmd_vel (keeps publishing while tripped),
- publishes a land command to the Tello driver (retries at low rate).

This is meant as a simple safety backstop (not a full autonomy controller).
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple


def _extract_xyz(msg: Any) -> Tuple[float, float, float]:
    if not hasattr(msg, "pose"):
        raise ValueError("message has no .pose field")
    pose = msg.pose
    if hasattr(pose, "pose"):  # Odometry: PoseWithCovariance -> Pose
        pose = pose.pose
    p = pose.position
    return float(p.x), float(p.y), float(p.z)


def _load_rect(path: str) -> Tuple[float, float, float, float]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rect = data.get("rectangle") if isinstance(data, dict) else None
    if not isinstance(rect, dict):
        raise ValueError("invalid rectangle JSON: missing 'rectangle' dict")

    min_x = float(rect["min_x"])
    max_x = float(rect["max_x"])
    min_y = float(rect["min_y"])
    max_y = float(rect["max_y"])
    return min_x, max_x, min_y, max_y


def main() -> int:
    parser = argparse.ArgumentParser(description="Geofence stop + land if outside a rectangle.")
    parser.add_argument(
        "--rect",
        default="tools/ros_lab/out/colab_rect.json",
        help="Path to rectangle JSON (from capture_rectangle.py).",
    )
    parser.add_argument("--ugv-pose", default="/natnet_ros/ColabTurtle/pose", help="UGV pose topic.")
    parser.add_argument("--uav-pose", default="/natnet_ros/ColabTello/pose", help="UAV pose topic.")
    parser.add_argument(
        "--extra-margin",
        type=float,
        default=0.0,
        help="Extra safety margin to shrink the rectangle on each side (meters).",
    )
    parser.add_argument("--rate", type=float, default=20.0, help="Check/publish rate (Hz).")

    parser.add_argument(
        "--kobuki-cmd-vel",
        default="/kobuki_node_KobukiNodelet/commands/velocity",
        help="Kobuki cmd_vel topic.",
    )
    parser.add_argument("--tello-land", default="/tello/land", help="Tello land topic (std_msgs/Empty).")
    parser.add_argument("--tello-cmd-vel", default="/tello/cmd_vel", help="Tello cmd_vel topic (Twist).")
    parser.add_argument(
        "--land-period",
        type=float,
        default=1.0,
        help="If tripped, re-send land every N seconds (0 disables retries).",
    )
    args = parser.parse_args()

    if not os.path.exists(args.rect):
        print(f"[err] rectangle JSON not found: {args.rect}", file=sys.stderr)
        print(
            "[hint] generate it with capture_rectangle.py and save to tools/ros_lab/out/colab_rect.json",
            file=sys.stderr,
        )
        return 2

    try:
        min_x, max_x, min_y, max_y = _load_rect(args.rect)
    except Exception as e:
        print(f"[err] failed to load rectangle: {e}", file=sys.stderr)
        return 2

    extra = max(0.0, float(args.extra_margin))
    min_x_i = min_x + extra
    max_x_i = max_x - extra
    min_y_i = min_y + extra
    max_y_i = max_y - extra
    if max_x_i <= min_x_i or max_y_i <= min_y_i:
        print("[err] extra margin shrinks rectangle to empty; reduce --extra-margin", file=sys.stderr)
        return 2

    try:
        import rospy
        import rostopic
        from geometry_msgs.msg import Twist
        from std_msgs.msg import Empty
    except Exception as e:
        print(f"[err] ROS imports failed: {e}", file=sys.stderr)
        return 2

    rospy.init_node("geofence_stop", anonymous=True)

    def _resolve(topic: str):
        msg_class, real_topic, _ = rostopic.get_topic_class(topic, blocking=False)
        if msg_class is None:
            raise RuntimeError(f"cannot resolve topic class for: {topic}")
        return msg_class, real_topic

    try:
        ugv_cls, ugv_topic = _resolve(args.ugv_pose)
        uav_cls, uav_topic = _resolve(args.uav_pose)
    except Exception as e:
        print(f"[err] {e}", file=sys.stderr)
        return 2

    latest: Dict[str, Optional[Any]] = {"ugv": None, "uav": None}

    def _cb_ugv(msg):
        latest["ugv"] = msg

    def _cb_uav(msg):
        latest["uav"] = msg

    rospy.Subscriber(ugv_topic, ugv_cls, _cb_ugv, queue_size=1)
    rospy.Subscriber(uav_topic, uav_cls, _cb_uav, queue_size=1)

    pub_kobuki = rospy.Publisher(args.kobuki_cmd_vel, Twist, queue_size=1)
    pub_land = rospy.Publisher(args.tello_land, Empty, queue_size=1)
    pub_tello_vel = rospy.Publisher(args.tello_cmd_vel, Twist, queue_size=1)

    zero = Twist()
    land_msg = Empty()

    print(f"[info] rect: x=[{min_x_i:.3f}, {max_x_i:.3f}] y=[{min_y_i:.3f}, {max_y_i:.3f}] (extra={extra:.3f} m)")
    print(f"[info] ugv_pose={ugv_topic}")
    print(f"[info] uav_pose={uav_topic}")
    print(f"[info] kobuki_cmd_vel={args.kobuki_cmd_vel}")
    print(f"[info] tello_land={args.tello_land}")

    tripped = False
    trip_reason = ""
    last_land_t = 0.0

    r = rospy.Rate(max(1.0, float(args.rate)))
    while not rospy.is_shutdown():
        ugv_msg = latest["ugv"]
        uav_msg = latest["uav"]
        if ugv_msg is None or uav_msg is None:
            print("[wait] waiting for pose topics...")
            r.sleep()
            continue

        try:
            ugv_x, ugv_y, _ = _extract_xyz(ugv_msg)
            uav_x, uav_y, _ = _extract_xyz(uav_msg)
        except Exception as e:
            print(f"[warn] failed to parse pose: {e}")
            r.sleep()
            continue

        def _inside(x: float, y: float) -> bool:
            return (min_x_i <= x <= max_x_i) and (min_y_i <= y <= max_y_i)

        ugv_ok = _inside(ugv_x, ugv_y)
        uav_ok = _inside(uav_x, uav_y)

        if not tripped and (not ugv_ok or not uav_ok):
            tripped = True
            who = "UGV" if not ugv_ok else "UAV"
            x, y = (ugv_x, ugv_y) if who == "UGV" else (uav_x, uav_y)
            trip_reason = f"{who} outside rect: x={x:.3f} y={y:.3f}"
            print(f"[TRIP] {trip_reason}")

        if tripped:
            # Keep stopping Kobuki (if it's driving, this is the safest default).
            pub_kobuki.publish(zero)
            # Also send zero cmd_vel to Tello (best-effort).
            pub_tello_vel.publish(zero)

            if float(args.land_period) > 0:
                now = time.time()
                if now - last_land_t >= float(args.land_period):
                    pub_land.publish(land_msg)
                    last_land_t = now
        r.sleep()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

