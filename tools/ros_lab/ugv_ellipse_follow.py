#!/usr/bin/env python3
"""Follow the inside-ellipse computed from a captured rectangle (Kobuki).

Input:
- JSON from capture_rectangle.py (rectangle + ellipse params)

Output:
- geometry_msgs/Twist on the Kobuki cmd_vel topic

Notes:
- Direction can be cw/ccw/random (random is 50/50).
- Uses a lightweight pure-pursuit style target on discrete ellipse waypoints.
- If the rigid-body yaw is not aligned with the robot forward direction,
  tune --yaw-offset-deg (often 180).
"""

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


def _wrap_pi(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    # ROS convention (Z up): yaw from quaternion (x,y,z,w).
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _extract_xy_yaw(msg: Any) -> Tuple[float, float, float]:
    if not hasattr(msg, "pose"):
        raise ValueError("message has no .pose field")
    pose = msg.pose
    if hasattr(pose, "pose"):  # Odometry
        pose = pose.pose
    p = pose.position
    q = pose.orientation
    yaw = _yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w))
    return float(p.x), float(p.y), yaw


def _ellipse_waypoints(cx: float, cy: float, a: float, b: float, n: int) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(max(8, int(n))):
        t = (2.0 * math.pi) * (i / float(max(1, n)))
        x = cx + a * math.cos(t)
        y = cy + b * math.sin(t)
        pts.append((x, y))
    return pts


def _ellipse_circumference(a: float, b: float) -> float:
    # Ramanujan approximation.
    h = ((a - b) ** 2) / ((a + b) ** 2 + 1e-9)
    return math.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + math.sqrt(4.0 - 3.0 * h)))


def _load_rect_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("rectangle JSON must be an object")
    if "ellipse" not in data or "rectangle" not in data:
        raise ValueError("rectangle JSON missing 'ellipse'/'rectangle' keys")
    return data


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError("config must be a JSON object")
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Kobuki ellipse follower (OptiTrack pose -> cmd_vel).")
    parser.add_argument("--config", default="", help="Optional JSON config file (see tools/ros_lab/config/).")

    parser.add_argument("--rect", default="", help="Rectangle JSON path (from capture_rectangle.py).")
    parser.add_argument("--ugv-pose", default="", help="UGV pose topic (PoseStamped/Odometry).")
    parser.add_argument("--cmd-vel", default="", help="Kobuki cmd_vel topic (geometry_msgs/Twist).")

    parser.add_argument(
        "--direction",
        default="",
        choices=["", "random", "cw", "ccw"],
        help="Path direction. Default comes from config, otherwise 'random'.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (optional).")

    parser.add_argument("--rate", type=float, default=None, help="Control rate (Hz).")
    parser.add_argument("--waypoints", type=int, default=None, help="Number of ellipse waypoints.")
    parser.add_argument("--lookahead", type=float, default=None, help="Lookahead distance (m).")

    parser.add_argument("--v", type=float, default=None, help="Nominal linear speed (m/s).")
    parser.add_argument("--v-max", type=float, default=None, help="Max linear speed (m/s).")
    parser.add_argument("--omega-max", type=float, default=None, help="Max angular speed (rad/s).")
    parser.add_argument("--k-heading", type=float, default=None, help="Heading P gain (rad/s per rad).")
    parser.add_argument("--yaw-offset-deg", type=float, default=None, help="Yaw offset to align rigid-body yaw.")
    parser.add_argument(
        "--no-slowdown-cos",
        action="store_true",
        help="Disable v scaling by cos(heading_error).",
    )
    parser.add_argument(
        "--stop-if-no-pose-sec",
        type=float,
        default=None,
        help="If no pose for N sec, publish zero and keep waiting (0 disables).",
    )
    args = parser.parse_args()

    # Defaults (can be overridden by config and/or CLI)
    cfg: Dict[str, Any] = {}
    if args.config:
        try:
            cfg = _load_config(args.config)
        except Exception as e:
            print(f"[err] failed to load config {args.config}: {e}", file=sys.stderr)
            return 2

    rect_path = args.rect or cfg.get("rect_path") or "tools/ros_lab/out/colab_rect.json"
    ugv_pose = args.ugv_pose or cfg.get("ugv_pose_topic") or "/natnet_ros/ColabTurtle/pose"
    cmd_vel = args.cmd_vel or cfg.get("cmd_vel_topic") or "/kobuki_node_KobukiNodelet/commands/velocity"

    direction = args.direction or cfg.get("direction") or "random"
    seed = args.seed if args.seed is not None else cfg.get("random_seed", None)
    if seed is not None:
        random.seed(int(seed))
    if direction == "random":
        direction = "cw" if random.random() < 0.5 else "ccw"

    rate_hz = float(args.rate if args.rate is not None else cfg.get("rate_hz", 20.0))
    n_wpts = int(args.waypoints if args.waypoints is not None else cfg.get("waypoints", 240))
    lookahead_m = float(args.lookahead if args.lookahead is not None else cfg.get("lookahead_m", 0.35))

    v_lin = float(args.v if args.v is not None else cfg.get("v_lin", 0.12))
    v_lin_max = float(args.v_max if args.v_max is not None else cfg.get("v_lin_max", 0.20))
    omega_max = float(args.omega_max if args.omega_max is not None else cfg.get("omega_max", 0.9))
    k_heading = float(args.k_heading if args.k_heading is not None else cfg.get("k_heading", 2.0))
    yaw_offset_deg = float(args.yaw_offset_deg if args.yaw_offset_deg is not None else cfg.get("yaw_offset_deg", 0.0))
    slowdown_cos = bool(cfg.get("slowdown_cos", True)) and (not args.no_slowdown_cos)
    stop_if_no_pose = float(
        args.stop_if_no_pose_sec if args.stop_if_no_pose_sec is not None else cfg.get("stop_if_no_pose_sec", 1.0)
    )

    if not os.path.exists(rect_path):
        print(f"[err] rectangle JSON not found: {rect_path}", file=sys.stderr)
        return 2

    try:
        rect_data = _load_rect_json(rect_path)
        ell = rect_data["ellipse"]
        cx = float(ell["cx"])
        cy = float(ell["cy"])
        a = float(ell["a"])
        b = float(ell["b"])
    except Exception as e:
        print(f"[err] failed to parse rectangle JSON: {e}", file=sys.stderr)
        return 2

    waypoints = _ellipse_waypoints(cx, cy, a, b, n_wpts)
    circumference = _ellipse_circumference(a, b)
    step_m = circumference / max(1, len(waypoints))
    look_steps = max(1, int(round(lookahead_m / max(1e-6, step_m))))
    sign = -1 if direction == "cw" else 1  # standard: increasing angle = ccw

    try:
        import rospy
        import rostopic
        from geometry_msgs.msg import Twist
    except Exception as e:
        print(f"[err] ROS imports failed: {e}", file=sys.stderr)
        return 2

    rospy.init_node("ugv_ellipse_follow", anonymous=True)

    msg_cls, real_pose_topic, _ = rostopic.get_topic_class(ugv_pose, blocking=False)
    if msg_cls is None:
        print(f"[err] cannot resolve pose topic class for: {ugv_pose}", file=sys.stderr)
        return 2

    latest: Dict[str, Any] = {"msg": None, "t": 0.0}

    def _cb(msg):
        latest["msg"] = msg
        latest["t"] = time.time()

    rospy.Subscriber(real_pose_topic, msg_cls, _cb, queue_size=1)
    pub = rospy.Publisher(cmd_vel, Twist, queue_size=1)

    yaw_offset = math.radians(yaw_offset_deg)
    zero = Twist()

    print(f"[info] rect={rect_path}")
    print(f"[info] pose={real_pose_topic}")
    print(f"[info] cmd_vel={cmd_vel}")
    print(f"[info] ellipse: center=({cx:.3f},{cy:.3f}) a={a:.3f} b={b:.3f}")
    print(f"[info] direction={direction} (random seed={seed})")
    print(f"[info] v={v_lin:.3f} m/s (max {v_lin_max:.3f}) omega_max={omega_max:.3f} k_heading={k_heading:.3f}")
    print(f"[info] lookahead={lookahead_m:.3f} m ~ {look_steps} steps (step={step_m:.3f} m)")
    if abs(yaw_offset_deg) > 1e-6:
        print(f"[info] yaw_offset_deg={yaw_offset_deg:.1f}")

    # Wait for first pose.
    t0 = time.time()
    while not rospy.is_shutdown() and latest["msg"] is None:
        if time.time() - t0 > 5.0:
            print("[wait] waiting for first pose message...")
            t0 = time.time()
        time.sleep(0.05)

    # Initialize progress: start at nearest waypoint index.
    msg0 = latest["msg"]
    if msg0 is None:
        return 0
    x0, y0, yaw0 = _extract_xy_yaw(msg0)
    yaw0 = _wrap_pi(yaw0 + yaw_offset)
    start_idx = min(range(len(waypoints)), key=lambda i: (waypoints[i][0] - x0) ** 2 + (waypoints[i][1] - y0) ** 2)
    idx = start_idx

    r = rospy.Rate(max(1.0, rate_hz))
    try:
        while not rospy.is_shutdown():
            msg = latest["msg"]
            t_last = float(latest["t"])
            now = time.time()
            if msg is None:
                pub.publish(zero)
                r.sleep()
                continue

            if stop_if_no_pose > 0 and (now - t_last) > stop_if_no_pose:
                # Pose stream stalled -> stop and wait.
                pub.publish(zero)
                r.sleep()
                continue

            x, y, yaw = _extract_xy_yaw(msg)
            yaw = _wrap_pi(yaw + yaw_offset)

            # Update nearest index occasionally (keeps us from drifting).
            idx = min(
                range(len(waypoints)),
                key=lambda i: (waypoints[i][0] - x) ** 2 + (waypoints[i][1] - y) ** 2,
            )
            tgt_i = (idx + sign * look_steps) % len(waypoints)
            tx, ty = waypoints[tgt_i]

            desired = math.atan2(ty - y, tx - x)
            err = _wrap_pi(desired - yaw)

            w = max(-omega_max, min(omega_max, k_heading * err))

            v = v_lin
            if slowdown_cos:
                v *= max(0.0, math.cos(err))
            v = max(0.0, min(v_lin_max, v))

            cmd = Twist()
            cmd.linear.x = float(v)
            cmd.angular.z = float(w)
            pub.publish(cmd)
            r.sleep()
    except KeyboardInterrupt:
        pass
    finally:
        # Best-effort stop.
        for _ in range(10):
            pub.publish(zero)
            time.sleep(0.05)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

