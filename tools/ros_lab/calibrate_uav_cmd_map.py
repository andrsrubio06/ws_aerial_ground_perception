#!/usr/bin/env python3
"""Estimate /tello/cmd_vel axis mapping from OptiTrack motion.

This sends body-frame velocity pulses (+x, -x, +y, -y), measures
world-frame displacement, and suggests:
- cmd_swap_xy
- cmd_sign_x
- cmd_sign_y
- yaw_offset_deg

If movement is too small, it retries automatically with longer pulses.
"""

import argparse
import json
import math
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
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _extract_xyz_yaw(msg: Any) -> Tuple[float, float, float, float]:
    if not hasattr(msg, "pose"):
        raise ValueError("message has no .pose field")
    pose = msg.pose
    if hasattr(pose, "pose"):  # Odometry
        pose = pose.pose
    p = pose.position
    q = pose.orientation
    yaw = _yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w))
    return float(p.x), float(p.y), float(p.z), yaw


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        out = json.load(f)
    if not isinstance(out, dict):
        raise ValueError(f"{path} must be a JSON object")
    return out


def _map_cmd(x: float, y: float, swap: bool, sx: float, sy: float) -> Tuple[float, float]:
    if swap:
        x, y = y, x
    return sx * x, sy * y


def _circular_mean(angles: List[float]) -> float:
    s = sum(math.sin(a) for a in angles)
    c = sum(math.cos(a) for a in angles)
    if abs(s) < 1e-9 and abs(c) < 1e-9:
        return 0.0
    return math.atan2(s, c)


def _fmt_deg(rad: float) -> str:
    return f"{math.degrees(rad):.1f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate UAV cmd_vel mapping with OptiTrack.")
    parser.add_argument("--config", default="", help="Optional JSON config to read defaults from")
    parser.add_argument("--uav-pose", default="", help="UAV pose topic (PoseStamped/Odometry)")
    parser.add_argument("--cmd-vel", default="", help="UAV cmd_vel topic (Twist)")
    parser.add_argument("--takeoff-topic", default="", help="UAV takeoff topic (std_msgs/Empty)")
    parser.add_argument("--land-topic", default="", help="UAV land topic (std_msgs/Empty)")

    parser.add_argument("--speed", type=float, default=0.25, help="Pulse speed for x/y commands (m/s)")
    parser.add_argument("--pulse-sec", type=float, default=1.20, help="Base pulse duration per command (s)")
    parser.add_argument("--pulse-sec-max", type=float, default=2.20, help="Max pulse duration when retrying (s)")
    parser.add_argument("--pulse-grow", type=float, default=1.35, help="Pulse growth factor per retry")
    parser.add_argument("--max-attempts", type=int, default=3, help="Max retries per axis pulse")
    parser.add_argument("--repeats", type=int, default=2, help="How many full +x,-x,+y,-y cycles")
    parser.add_argument("--settle-sec", type=float, default=1.20, help="Settle time before/after each pulse (s)")
    parser.add_argument("--min-move", type=float, default=0.04, help="Minimum displacement to accept sample (m)")
    parser.add_argument(
        "--wait-pose-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for first pose before abort (<=0 means wait forever)",
    )

    parser.add_argument("--auto-takeoff", action="store_true", help="Publish /takeoff before calibration")
    parser.add_argument("--takeoff-wait-sec", type=float, default=3.0, help="Wait after takeoff publish (s)")
    parser.add_argument("--land-on-exit", action="store_true", help="Publish /land after calibration")

    parser.add_argument(
        "--write-config",
        default="",
        help="Write suggested mapping into this JSON config (e.g. tools/ros_lab/config/uav_ellipse_default.json)",
    )
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if args.config:
        try:
            cfg = _load_json(args.config)
        except Exception as e:
            print(f"[err] failed to load config {args.config}: {e}", file=sys.stderr)
            return 2

    pose_topic = args.uav_pose or cfg.get("uav_pose_topic") or "/natnet_ros/ColabTello/pose"
    cmd_vel_topic = args.cmd_vel or cfg.get("cmd_vel_topic") or "/tello/cmd_vel"
    takeoff_topic = args.takeoff_topic or cfg.get("takeoff_topic") or "/tello/takeoff"
    land_topic = args.land_topic or cfg.get("land_topic") or "/tello/land"

    try:
        import rospy
        import rostopic
        from geometry_msgs.msg import Twist
        from std_msgs.msg import Empty
    except Exception as e:
        print(f"[err] ROS imports failed: {e}", file=sys.stderr)
        return 2

    rospy.init_node("calibrate_uav_cmd_map", anonymous=True)

    msg_cls, real_pose_topic, _ = rostopic.get_topic_class(pose_topic, blocking=False)
    if msg_cls is None:
        print(f"[err] cannot resolve pose topic class for: {pose_topic}", file=sys.stderr)
        return 2

    latest: Dict[str, Any] = {"msg": None}

    def _cb(msg: Any) -> None:
        latest["msg"] = msg

    rospy.Subscriber(real_pose_topic, msg_cls, _cb, queue_size=1)
    pub_cmd = rospy.Publisher(cmd_vel_topic, Twist, queue_size=1)
    pub_takeoff = rospy.Publisher(takeoff_topic, Empty, queue_size=1)
    pub_land = rospy.Publisher(land_topic, Empty, queue_size=1)

    zero = Twist()

    print(f"[info] pose={real_pose_topic}")
    print(f"[info] cmd_vel={cmd_vel_topic}")
    print(
        "[info] "
        f"speed={args.speed:.3f} pulse={args.pulse_sec:.2f}s "
        f"(max={args.pulse_sec_max:.2f}s, grow={args.pulse_grow:.2f}) "
        f"attempts={args.max_attempts} repeats={args.repeats} "
        f"settle={args.settle_sec:.2f}s"
    )

    wait_start = time.time()
    next_log = wait_start + 5.0
    print("[wait] waiting for first pose... (Ctrl+C to abort)")
    while not rospy.is_shutdown() and latest["msg"] is None:
        now = time.time()
        if now >= next_log:
            print("[wait] waiting for first pose...")
            next_log = now + 5.0
        if args.wait_pose_timeout > 0 and (now - wait_start) > args.wait_pose_timeout:
            print(
                f"[err] no pose received after {args.wait_pose_timeout:.1f}s; "
                "check OptiTrack topic and rigid body visibility.",
                file=sys.stderr,
            )
            return 2
        try:
            time.sleep(0.05)
        except KeyboardInterrupt:
            print("[info] interrupted while waiting for first pose")
            return 130
    if latest["msg"] is None:
        print("[err] pose stream unavailable (node shutdown before first pose)", file=sys.stderr)
        return 2

    if args.auto_takeoff:
        pub_takeoff.publish(Empty())
        time.sleep(0.05)
        pub_takeoff.publish(Empty())
        print(f"[info] takeoff published, waiting {args.takeoff_wait_sec:.1f}s")
        time.sleep(max(0.0, args.takeoff_wait_sec))

    pulses = [
        ("+x", 1.0, 0.0),
        ("-x", -1.0, 0.0),
        ("+y", 0.0, 1.0),
        ("-y", 0.0, -1.0),
    ]
    samples: List[Dict[str, float]] = []
    rate_hz = 25.0
    dt = 1.0 / rate_hz

    interrupted = False
    try:
        for rep in range(max(1, args.repeats)):
            print(f"[info] cycle {rep + 1}/{max(1, args.repeats)}")
            for name, ux, uy in pulses:
                pulse_sec = max(0.10, args.pulse_sec)
                accepted = False
                for attempt in range(max(1, args.max_attempts)):
                    for _ in range(int(args.settle_sec * rate_hz)):
                        pub_cmd.publish(zero)
                        time.sleep(dt)

                    msg0 = latest["msg"]
                    if msg0 is None:
                        continue
                    x0, y0, _, yaw0 = _extract_xyz_yaw(msg0)

                    cmd = Twist()
                    cmd.linear.x = float(args.speed * ux)
                    cmd.linear.y = float(args.speed * uy)
                    cmd.linear.z = 0.0
                    cmd.angular.z = 0.0
                    for _ in range(int(pulse_sec * rate_hz)):
                        pub_cmd.publish(cmd)
                        time.sleep(dt)

                    for _ in range(int(args.settle_sec * rate_hz)):
                        pub_cmd.publish(zero)
                        time.sleep(dt)

                    msg1 = latest["msg"]
                    if msg1 is None:
                        continue
                    x1, y1, _, _ = _extract_xyz_yaw(msg1)
                    dx = x1 - x0
                    dy = y1 - y0
                    dist = math.hypot(dx, dy)
                    if dist < args.min_move:
                        nxt = min(args.pulse_sec_max, pulse_sec * args.pulse_grow)
                        print(
                            f"[warn] {name} try {attempt + 1}/{max(1, args.max_attempts)}: "
                            f"small motion ({dist:.3f}m), pulse {pulse_sec:.2f}s -> {nxt:.2f}s"
                        )
                        pulse_sec = nxt
                        continue

                    ang_obs = math.atan2(dy, dx)
                    samples.append(
                        {
                            "ux": ux,
                            "uy": uy,
                            "yaw": yaw0,
                            "obs_ang": ang_obs,
                            "dist": dist,
                        }
                    )
                    print(
                        f"[ok] {name} try {attempt + 1}: "
                        f"d=({dx:.3f},{dy:.3f})m dist={dist:.3f}m "
                        f"angle={_fmt_deg(ang_obs)}deg pulse={pulse_sec:.2f}s"
                    )
                    accepted = True
                    break
                if not accepted:
                    print(f"[warn] {name}: no valid sample after {max(1, args.max_attempts)} attempts")
    except KeyboardInterrupt:
        interrupted = True
        print("[info] interrupted by user")
    finally:
        for _ in range(10):
            pub_cmd.publish(zero)
            time.sleep(0.03)
        if args.land_on_exit:
            pub_land.publish(Empty())
            time.sleep(0.05)
            pub_land.publish(Empty())
            print("[info] land published on exit")

    if interrupted:
        return 130

    if len(samples) < 2:
        print("[err] not enough valid motion samples. Drone likely not airborne or commands not applied.", file=sys.stderr)
        return 2

    candidates: List[Dict[str, float]] = []
    for swap in (False, True):
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                offs: List[float] = []
                errs: List[float] = []
                for s in samples:
                    bx, by = _map_cmd(s["ux"], s["uy"], swap, sx, sy)
                    map_ang = math.atan2(by, bx)
                    off = _wrap_pi(s["obs_ang"] - (s["yaw"] + map_ang))
                    offs.append(off)
                off_mean = _circular_mean(offs)
                for s in samples:
                    bx, by = _map_cmd(s["ux"], s["uy"], swap, sx, sy)
                    map_ang = math.atan2(by, bx)
                    pred = s["yaw"] + off_mean + map_ang
                    errs.append(abs(_wrap_pi(s["obs_ang"] - pred)))
                mae = sum(errs) / max(1, len(errs))
                candidates.append(
                    {
                        "swap": 1.0 if swap else 0.0,
                        "sx": sx,
                        "sy": sy,
                        "off": off_mean,
                        "mae": mae,
                    }
                )

    candidates.sort(key=lambda c: c["mae"])
    best = candidates[0]
    print("")
    print("[result] top mapping candidates (lower mean angle error is better):")
    for i, c in enumerate(candidates[:3], start=1):
        print(
            f"  {i}. swap_xy={bool(c['swap'])} sign_x={int(c['sx'])} sign_y={int(c['sy'])} "
            f"yaw_offset_deg={_fmt_deg(c['off'])} mae_deg={_fmt_deg(c['mae'])}"
        )

    suggested = {
        "cmd_swap_xy": bool(best["swap"]),
        "cmd_sign_x": float(best["sx"]),
        "cmd_sign_y": float(best["sy"]),
        "yaw_offset_deg": float(round(math.degrees(best["off"]), 3)),
    }
    print("")
    print("[suggested]")
    print(json.dumps(suggested, indent=2))

    if args.write_config:
        cfg_out: Dict[str, Any] = {}
        try:
            if args.write_config:
                try:
                    cfg_out = _load_json(args.write_config)
                except FileNotFoundError:
                    cfg_out = {}
        except Exception as e:
            print(f"[warn] cannot read existing config {args.write_config}: {e}", file=sys.stderr)
            cfg_out = {}

        cfg_out.update(suggested)
        try:
            with open(args.write_config, "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
                f.write("\n")
            print(f"[done] wrote mapping into {args.write_config}")
        except Exception as e:
            print(f"[err] failed writing config {args.write_config}: {e}", file=sys.stderr)
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
