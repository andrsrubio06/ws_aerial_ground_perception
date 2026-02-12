#!/usr/bin/env python3
"""Follow an OptiTrack ellipse with Tello via /tello/cmd_vel.

This node reads UAV pose from OptiTrack, then publishes body-frame velocity
commands so the UAV tracks an ellipse in XY while holding a fixed Z.
"""

import argparse
import json
import math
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


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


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


def _ellipse_waypoints(cx: float, cy: float, a: float, b: float, n: int) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    n = max(8, int(n))
    for i in range(n):
        t = (2.0 * math.pi) * (i / float(n))
        pts.append((cx + a * math.cos(t), cy + b * math.sin(t)))
    return pts


def _ellipse_circumference(a: float, b: float) -> float:
    # Ramanujan approximation.
    h = ((a - b) ** 2) / ((a + b) ** 2 + 1e-9)
    return math.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + math.sqrt(4.0 - 3.0 * h)))


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        out = json.load(f)
    if not isinstance(out, dict):
        raise ValueError(f"{path} must be a JSON object")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="UAV ellipse follower using OptiTrack pose and /tello/cmd_vel.")
    parser.add_argument("--config", default="", help="JSON config path")
    parser.add_argument("--rect", default="", help="Rectangle JSON path (capture_rectangle output)")
    parser.add_argument("--uav-pose", default="", help="UAV pose topic (PoseStamped/Odometry)")
    parser.add_argument("--cmd-vel", default="", help="UAV cmd_vel topic (Twist)")
    parser.add_argument("--takeoff-topic", default="", help="UAV takeoff topic (std_msgs/Empty)")
    parser.add_argument("--land-topic", default="", help="UAV land topic (std_msgs/Empty)")
    parser.add_argument("--stop-topic", default="", help="External stop topic (std_msgs/Bool)")

    parser.add_argument("--direction", default="", choices=["", "random", "cw", "ccw"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rate", type=float, default=None)
    parser.add_argument("--waypoints", type=int, default=None)
    parser.add_argument("--lookahead", type=float, default=None)
    parser.add_argument("--ellipse-scale", type=float, default=None, help="Scale ellipse radii (e.g. 0.9)")

    parser.add_argument("--v-xy-max", type=float, default=None, help="Max XY speed (m/s)")
    parser.add_argument("--k-xy", type=float, default=None, help="XY proportional gain")
    parser.add_argument("--z-target", type=float, default=None, help="Fixed target altitude Z (m, OptiTrack frame)")
    parser.add_argument("--v-z-max", type=float, default=None, help="Max Z speed (m/s)")
    parser.add_argument("--k-z", type=float, default=None, help="Z proportional gain")
    parser.add_argument("--z-hard-max", type=float, default=None, help="Hard max Z safety (land if exceeded)")
    parser.add_argument("--z-hard-min", type=float, default=None, help="Hard min Z safety (land if under)")
    parser.add_argument("--cmd-sign-x", type=float, default=None, help="Sign for cmd linear.x (+1 or -1)")
    parser.add_argument("--cmd-sign-y", type=float, default=None, help="Sign for cmd linear.y (+1 or -1)")
    parser.add_argument("--cmd-sign-wz", type=float, default=None, help="Sign for cmd angular.z (+1 or -1)")
    parser.add_argument("--cmd-swap-xy", action="store_true", help="Swap cmd linear.x and linear.y")
    parser.add_argument("--no-cmd-swap-xy", action="store_true", help="Do not swap cmd linear.x and linear.y")

    parser.add_argument(
        "--yaw-mode",
        default="",
        choices=["", "none", "tangent", "face_center", "fixed", "hold_start"],
        help="Yaw target mode",
    )
    parser.add_argument("--yaw-target-deg", type=float, default=None, help="Used when yaw-mode=fixed")
    parser.add_argument("--k-yaw", type=float, default=None, help="Yaw proportional gain")
    parser.add_argument("--omega-max", type=float, default=None, help="Max yaw rate (rad/s)")
    parser.add_argument(
        "--yaw-priority-deg",
        type=float,
        default=None,
        help="If |yaw error| exceeds this, reduce XY speed to prioritize heading",
    )
    parser.add_argument(
        "--xy-min-scale-when-yaw",
        type=float,
        default=None,
        help="Minimum XY scale when yaw priority is active (0.0 means rotate in place)",
    )
    parser.add_argument("--yaw-offset-deg", type=float, default=None, help="Rigid-body yaw offset")
    parser.add_argument(
        "--camera-yaw-bias-deg",
        type=float,
        default=None,
        help="Visual front bias for yaw control only (does not affect XY transform)",
    )
    parser.add_argument(
        "--use-yaw-offset-for-motion",
        action="store_true",
        help="Apply yaw_offset_deg to world->body XY transform",
    )
    parser.add_argument(
        "--no-use-yaw-offset-for-motion",
        action="store_true",
        help="Do not apply yaw_offset_deg to world->body XY transform",
    )

    parser.add_argument("--stop-if-no-pose-sec", type=float, default=None)
    parser.add_argument(
        "--log-every-sec",
        type=float,
        default=None,
        help="Print loop status every N seconds (0 disables periodic logs)",
    )
    parser.add_argument("--geofence-margin", type=float, default=None, help="Shrink geofence rectangle by this margin (m)")
    parser.add_argument(
        "--geofence-action",
        default="",
        choices=["", "land", "recover"],
        help="Action when outside geofence: land immediately or recover back to ellipse",
    )
    parser.add_argument("--land-on-pose-timeout", action="store_true", help="Land immediately if pose timeout is exceeded")
    parser.add_argument(
        "--no-land-on-pose-timeout",
        action="store_true",
        help="Do not land on pose timeout (publish zero only)",
    )
    parser.add_argument("--auto-takeoff", action="store_true", help="Publish /takeoff on startup")
    parser.add_argument("--no-auto-takeoff", action="store_true", help="Do not publish /takeoff on startup")
    parser.add_argument("--takeoff-wait-sec", type=float, default=None, help="Wait time after takeoff publish")
    parser.add_argument("--land-on-exit", action="store_true", help="Publish /land on shutdown")
    parser.add_argument("--no-land-on-exit", action="store_true", help="Disable landing on shutdown")
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if args.config:
        cfg_path = args.config
        try:
            cfg = _load_json(cfg_path)
        except Exception as e:
            print(f"[err] failed to load config {cfg_path}: {e}", file=sys.stderr)
            return 2

    rect_path = args.rect or cfg.get("rect_path") or "tools/ros_lab/out/colab_rect.json"
    uav_pose = args.uav_pose or cfg.get("uav_pose_topic") or "/natnet_ros/ColabTello/pose"
    cmd_vel_topic = args.cmd_vel or cfg.get("cmd_vel_topic") or "/tello/cmd_vel"
    takeoff_topic = args.takeoff_topic or cfg.get("takeoff_topic") or "/tello/takeoff"
    land_topic = args.land_topic or cfg.get("land_topic") or "/tello/land"
    stop_topic = args.stop_topic or cfg.get("stop_topic") or "/ros_lab/uav_ellipse_stop"

    direction = args.direction or cfg.get("direction") or "random"
    seed = args.seed if args.seed is not None else cfg.get("random_seed", None)
    if seed is not None:
        random.seed(int(seed))
    if direction == "random":
        direction = "cw" if random.random() < 0.5 else "ccw"

    rate_hz = float(args.rate if args.rate is not None else cfg.get("rate_hz", 20.0))
    n_wpts = int(args.waypoints if args.waypoints is not None else cfg.get("waypoints", 240))
    lookahead_m = float(args.lookahead if args.lookahead is not None else cfg.get("lookahead_m", 0.35))
    ellipse_scale = float(args.ellipse_scale if args.ellipse_scale is not None else cfg.get("ellipse_scale", 1.0))

    v_xy_max = float(args.v_xy_max if args.v_xy_max is not None else cfg.get("v_xy_max", 0.35))
    k_xy = float(args.k_xy if args.k_xy is not None else cfg.get("k_xy", 0.9))
    z_target = float(args.z_target if args.z_target is not None else cfg.get("z_target_m", 1.20))
    v_z_max = float(args.v_z_max if args.v_z_max is not None else cfg.get("v_z_max", 0.30))
    k_z = float(args.k_z if args.k_z is not None else cfg.get("k_z", 0.9))
    z_hard_max = args.z_hard_max if args.z_hard_max is not None else cfg.get("z_hard_max_m", None)
    z_hard_min = args.z_hard_min if args.z_hard_min is not None else cfg.get("z_hard_min_m", None)
    z_hard_max = float(z_hard_max) if z_hard_max is not None else None
    z_hard_min = float(z_hard_min) if z_hard_min is not None else None
    z_hard_trip_margin = float(cfg.get("z_hard_trip_margin_m", 0.05))
    z_hard_trip_hold_sec = float(cfg.get("z_hard_trip_hold_sec", 2.0))
    cmd_sign_x = float(args.cmd_sign_x if args.cmd_sign_x is not None else cfg.get("cmd_sign_x", 1.0))
    cmd_sign_y = float(args.cmd_sign_y if args.cmd_sign_y is not None else cfg.get("cmd_sign_y", 1.0))
    cmd_sign_wz = float(args.cmd_sign_wz if args.cmd_sign_wz is not None else cfg.get("cmd_sign_wz", 1.0))

    yaw_mode = args.yaw_mode or cfg.get("yaw_mode", "tangent")
    yaw_target_deg = float(args.yaw_target_deg if args.yaw_target_deg is not None else cfg.get("yaw_target_deg", 0.0))
    k_yaw = float(args.k_yaw if args.k_yaw is not None else cfg.get("k_yaw", 1.8))
    omega_max = float(args.omega_max if args.omega_max is not None else cfg.get("omega_max", 0.8))
    yaw_priority_deg = float(
        args.yaw_priority_deg if args.yaw_priority_deg is not None else cfg.get("yaw_priority_deg", 35.0)
    )
    xy_min_scale_when_yaw = float(
        args.xy_min_scale_when_yaw
        if args.xy_min_scale_when_yaw is not None
        else cfg.get("xy_min_scale_when_yaw", 0.25)
    )
    yaw_offset_deg = float(args.yaw_offset_deg if args.yaw_offset_deg is not None else cfg.get("yaw_offset_deg", 0.0))
    camera_yaw_bias_deg = float(
        args.camera_yaw_bias_deg
        if args.camera_yaw_bias_deg is not None
        else cfg.get("camera_yaw_bias_deg", 0.0)
    )
    use_yaw_offset_for_motion = bool(cfg.get("use_yaw_offset_for_motion", False))
    if args.use_yaw_offset_for_motion:
        use_yaw_offset_for_motion = True
    if args.no_use_yaw_offset_for_motion:
        use_yaw_offset_for_motion = False
    stop_if_no_pose = float(
        args.stop_if_no_pose_sec if args.stop_if_no_pose_sec is not None else cfg.get("stop_if_no_pose_sec", 1.0)
    )
    log_every_sec = float(args.log_every_sec if args.log_every_sec is not None else cfg.get("log_every_sec", 0.5))
    log_every_sec = max(0.0, log_every_sec)
    geofence_margin = float(
        args.geofence_margin if args.geofence_margin is not None else cfg.get("geofence_margin_m", 0.10)
    )
    geofence_action = args.geofence_action or cfg.get("geofence_action", "recover")
    geofence_breach_eps = float(cfg.get("geofence_breach_eps_m", 0.03))
    geofence_recover_clearance = float(cfg.get("geofence_recover_clearance_m", 0.03))

    if args.land_on_exit and args.no_land_on_exit:
        print("[err] choose either --land-on-exit or --no-land-on-exit", file=sys.stderr)
        return 2
    if args.land_on_pose_timeout and args.no_land_on_pose_timeout:
        print("[err] choose either --land-on-pose-timeout or --no-land-on-pose-timeout", file=sys.stderr)
        return 2
    if args.auto_takeoff and args.no_auto_takeoff:
        print("[err] choose either --auto-takeoff or --no-auto-takeoff", file=sys.stderr)
        return 2
    if args.cmd_swap_xy and args.no_cmd_swap_xy:
        print("[err] choose either --cmd-swap-xy or --no-cmd-swap-xy", file=sys.stderr)
        return 2
    auto_takeoff = bool(cfg.get("auto_takeoff", True))
    if args.auto_takeoff:
        auto_takeoff = True
    if args.no_auto_takeoff:
        auto_takeoff = False
    cmd_swap_xy = bool(cfg.get("cmd_swap_xy", False))
    if args.cmd_swap_xy:
        cmd_swap_xy = True
    if args.no_cmd_swap_xy:
        cmd_swap_xy = False
    takeoff_wait_sec = float(args.takeoff_wait_sec if args.takeoff_wait_sec is not None else cfg.get("takeoff_wait_sec", 0.5))
    takeoff_grace_sec = float(cfg.get("takeoff_grace_sec", 7.0))
    takeoff_vertical_only_z_tol = float(cfg.get("takeoff_vertical_only_z_tol_m", 0.10))
    takeoff_vertical_only_hold_sec = float(cfg.get("takeoff_vertical_only_hold_sec", 1.0))
    takeoff_settle_max_sec = float(cfg.get("takeoff_settle_max_sec", 15.0))
    takeoff_min_delta_m = float(cfg.get("takeoff_min_delta_m", 0.35))
    takeoff_republish_sec = float(cfg.get("takeoff_republish_sec", 3.0))
    takeoff_timeout_action = str(cfg.get("takeoff_timeout_action", "continue_current_z"))
    cmd_smooth_alpha = float(cfg.get("cmd_smooth_alpha", 0.25))
    cmd_smooth_alpha = _clamp(cmd_smooth_alpha, 0.0, 1.0)
    land_on_pose_timeout = bool(cfg.get("land_on_pose_timeout", True))
    if args.land_on_pose_timeout:
        land_on_pose_timeout = True
    if args.no_land_on_pose_timeout:
        land_on_pose_timeout = False
    land_on_exit = bool(cfg.get("land_on_exit", True))
    if args.land_on_exit:
        land_on_exit = True
    if args.no_land_on_exit:
        land_on_exit = False

    try:
        rect = _load_json(rect_path)
        ell = rect["ellipse"]
        cx = float(ell["cx"])
        cy = float(ell["cy"])
        a = float(ell["a"]) * ellipse_scale
        b = float(ell["b"]) * ellipse_scale
        r = rect["rectangle"]
        min_x = float(r["min_x"]) + geofence_margin
        max_x = float(r["max_x"]) - geofence_margin
        min_y = float(r["min_y"]) + geofence_margin
        max_y = float(r["max_y"]) - geofence_margin
        if max_x <= min_x or max_y <= min_y:
            raise ValueError(
                "geofence margin too large: "
                f"x=[{min_x:.3f},{max_x:.3f}] y=[{min_y:.3f},{max_y:.3f}]"
            )
    except Exception as e:
        print(f"[err] failed to read ellipse from {rect_path}: {e}", file=sys.stderr)
        print(
            "[hint] Generate it with: "
            "python3 tools/ros_lab/capture_rectangle.py "
            "--topic /natnet_ros/ColabTurtle/pose "
            "--out tools/ros_lab/out/colab_rect.json "
            "--points 4 --samples 30 --margin 0.20",
            file=sys.stderr,
        )
        return 2

    waypoints = _ellipse_waypoints(cx, cy, a, b, n_wpts)
    _ = _ellipse_circumference(a, b)
    _ = waypoints
    sign = -1 if direction == "cw" else 1
    controller_mode = str(cfg.get("controller_mode", "simple")).strip().lower()
    if controller_mode not in ("simple", "vector"):
        print(f"[err] invalid controller_mode={controller_mode!r}; use 'simple' or 'vector'", file=sys.stderr)
        return 2
    simple_target_radius = float(cfg.get("simple_target_radius_m", 0.18))
    simple_k_xy = float(cfg.get("simple_k_xy", k_xy))

    try:
        import rospy
        import rostopic
        from geometry_msgs.msg import Twist
        from std_msgs.msg import Bool, Empty
    except Exception as e:
        print(f"[err] ROS imports failed: {e}", file=sys.stderr)
        return 2

    rospy.init_node("uav_ellipse_follow", anonymous=True)

    msg_cls, real_pose_topic, _ = rostopic.get_topic_class(uav_pose, blocking=False)
    if msg_cls is None:
        print(f"[err] cannot resolve pose topic class for: {uav_pose}", file=sys.stderr)
        return 2

    latest: Dict[str, Any] = {"msg": None, "t": 0.0}

    def _cb(msg: Any) -> None:
        latest["msg"] = msg
        latest["t"] = time.time()

    rospy.Subscriber(real_pose_topic, msg_cls, _cb, queue_size=1)
    pub_cmd = rospy.Publisher(cmd_vel_topic, Twist, queue_size=1)
    pub_takeoff = rospy.Publisher(takeoff_topic, Empty, queue_size=1)
    pub_land = rospy.Publisher(land_topic, Empty, queue_size=1)
    stop_flag: Dict[str, bool] = {"stop": False}

    def _stop_cb(msg: Any) -> None:
        stop_flag["stop"] = bool(getattr(msg, "data", False))

    rospy.Subscriber(stop_topic, Bool, _stop_cb, queue_size=1)

    zero = Twist()
    yaw_offset = math.radians(yaw_offset_deg)
    # Use configured camera bias as-is; this is calibration data.
    camera_yaw_bias = math.radians(camera_yaw_bias_deg)

    print(f"[info] rect={rect_path}")
    print(f"[info] pose={real_pose_topic}")
    print(f"[info] cmd_vel={cmd_vel_topic}")
    print(f"[info] takeoff_topic={takeoff_topic} auto_takeoff={auto_takeoff}")
    print(f"[info] land_topic={land_topic}")
    print(f"[info] stop_topic={stop_topic} (publish std_msgs/Bool true to force land)")
    print(f"[info] ellipse center=({cx:.3f},{cy:.3f}) a={a:.3f} b={b:.3f} scale={ellipse_scale:.3f}")
    print(f"[info] direction={direction} (seed={seed})")
    print(f"[info] z_target={z_target:.3f}m v_xy_max={v_xy_max:.3f} v_z_max={v_z_max:.3f}")
    print(f"[info] yaw_mode={yaw_mode} yaw_offset_deg={yaw_offset_deg:.1f}")
    print(
        f"[info] controller_mode={controller_mode} "
        f"simple_target_radius={simple_target_radius:.2f} simple_k_xy={simple_k_xy:.2f}"
    )
    print(
        "[info] yaw priority "
        f"deg={yaw_priority_deg:.1f} xy_min_scale={xy_min_scale_when_yaw:.2f}"
    )
    print(
        "[info] cmd map "
        f"swap_xy={cmd_swap_xy} sign_x={cmd_sign_x:.1f} sign_y={cmd_sign_y:.1f} sign_wz={cmd_sign_wz:.1f}"
    )
    print(f"[info] use_yaw_offset_for_motion={use_yaw_offset_for_motion}")
    print(f"[info] camera_yaw_bias_deg={camera_yaw_bias_deg:.1f}")
    print(
        "[info] geofence "
        f"x=[{min_x:.3f},{max_x:.3f}] y=[{min_y:.3f},{max_y:.3f}] "
        f"margin={geofence_margin:.3f} action={geofence_action} "
        f"land_on_pose_timeout={land_on_pose_timeout}"
    )
    print(
        f"[info] geofence hysteresis: breach_eps={geofence_breach_eps:.3f} "
        f"recover_clearance={geofence_recover_clearance:.3f}"
    )
    print(f"[info] loop_log_every_sec={log_every_sec:.2f}")
    if z_hard_min is not None or z_hard_max is not None:
        print(f"[info] z hard limits: min={z_hard_min} max={z_hard_max}")
        print(
            f"[info] z trip guard: margin={z_hard_trip_margin:.3f}m "
            f"hold={z_hard_trip_hold_sec:.1f}s"
        )
    if auto_takeoff:
        print(f"[info] takeoff grace (z_hard_max ignore): {takeoff_grace_sec:.1f}s")
        print(
            "[info] takeoff vertical-only until "
            f"|z-z_target|<{takeoff_vertical_only_z_tol:.2f}m "
            f"for {takeoff_vertical_only_hold_sec:.1f}s"
        )
        print(f"[info] takeoff settle max: {takeoff_settle_max_sec:.1f}s")
        print(
            f"[info] takeoff min delta={takeoff_min_delta_m:.2f}m "
            f"republish={takeoff_republish_sec:.1f}s action={takeoff_timeout_action}"
        )
    print(f"[info] cmd smoothing alpha={cmd_smooth_alpha:.2f}")

    # Wait first pose.
    t0 = time.time()
    while not rospy.is_shutdown() and latest["msg"] is None:
        if time.time() - t0 > 5.0:
            print("[wait] waiting for first pose...")
            t0 = time.time()
        time.sleep(0.05)

    msg0 = latest["msg"]
    if msg0 is None:
        return 0

    takeoff_ts: Optional[float] = None
    takeoff_repub_ts: Optional[float] = None
    takeoff_settled = not auto_takeoff
    z_stable_start: Optional[float] = None
    if auto_takeoff:
        try:
            # Redundant publish improves reliability with best-effort transports.
            pub_takeoff.publish(Empty())
            time.sleep(0.05)
            pub_takeoff.publish(Empty())
            print(f"[info] takeoff published; waiting {takeoff_wait_sec:.1f}s")
            takeoff_ts = time.time()
            takeoff_repub_ts = takeoff_ts
            time.sleep(max(0.0, takeoff_wait_sec))
        except Exception as e:
            print(f"[warn] takeoff publish failed: {e}", file=sys.stderr)

    x0, y0, z0, yaw0_raw = _extract_xyz_yaw(msg0)
    yaw0 = _wrap_pi(yaw0_raw + yaw_offset)
    takeoff_min_z = z0 + max(0.05, takeoff_min_delta_m)
    prev_vx = 0.0
    prev_vy = 0.0
    prev_vz = 0.0
    prev_wz = 0.0
    # Keep a stable phase reference if UAV gets very close to ellipse center.
    phi_ref = 0.0
    wpt_idx = 0
    wpt_init = False
    last_loop_log_t = 0.0

    r = rospy.Rate(max(1.0, rate_hz))
    tripped = False
    recovering = False
    try:
        last_grace_warn_t = 0.0
        z_over_start: Optional[float] = None
        while not rospy.is_shutdown():
            msg = latest["msg"]
            t_last = float(latest["t"])
            now = time.time()
            if stop_flag["stop"]:
                print("[TRIP] external stop requested -> landing")
                pub_cmd.publish(zero)
                pub_land.publish(Empty())
                time.sleep(0.05)
                pub_land.publish(Empty())
                break
            if msg is None:
                pub_cmd.publish(zero)
                r.sleep()
                continue
            if stop_if_no_pose > 0 and (now - t_last) > stop_if_no_pose:
                pub_cmd.publish(zero)
                if land_on_pose_timeout and not tripped:
                    tripped = True
                    print(f"[TRIP] pose timeout {now - t_last:.2f}s > {stop_if_no_pose:.2f}s -> landing")
                    pub_land.publish(Empty())
                    time.sleep(0.05)
                    pub_land.publish(Empty())
                    break
                r.sleep()
                continue

            x, y, z, yaw_raw = _extract_xyz_yaw(msg)
            yaw_ctrl = _wrap_pi(yaw_raw + yaw_offset)
            yaw_motion = _wrap_pi(yaw_raw + yaw_offset) if use_yaw_offset_for_motion else yaw_raw

            # Auto-takeoff settle phase: keep only vertical control until altitude is stable.
            if auto_takeoff and takeoff_ts is not None and not takeoff_settled:
                if z < takeoff_min_z and takeoff_republish_sec > 0.0:
                    if takeoff_repub_ts is None or (now - takeoff_repub_ts) >= takeoff_republish_sec:
                        pub_takeoff.publish(Empty())
                        takeoff_repub_ts = now
                        print(
                            f"[warn] below takeoff_min_z ({z:.3f} < {takeoff_min_z:.3f}); "
                            "republished takeoff"
                        )
                z_err = abs(z_target - z)
                if z_err <= takeoff_vertical_only_z_tol:
                    if z_stable_start is None:
                        z_stable_start = now
                    elif (now - z_stable_start) >= takeoff_vertical_only_hold_sec:
                        takeoff_settled = True
                        print(
                            f"[info] takeoff settled at z={z:.3f} "
                            f"(tol={takeoff_vertical_only_z_tol:.2f}m hold={takeoff_vertical_only_hold_sec:.1f}s)"
                        )
                else:
                    z_stable_start = None

                if not takeoff_settled:
                    if (now - takeoff_ts) >= takeoff_settle_max_sec:
                        if z >= takeoff_min_z and takeoff_timeout_action == "continue_current_z":
                            z_target = z
                            takeoff_settled = True
                            print(
                                f"[warn] takeoff settle timeout {takeoff_settle_max_sec:.1f}s; "
                                f"continuing with z_target={z_target:.3f}"
                            )
                        else:
                            print(
                                f"[TRIP] takeoff did not settle within {takeoff_settle_max_sec:.1f}s "
                                f"(z={z:.3f}, target={z_target:.3f}, min_z={takeoff_min_z:.3f}) -> landing"
                            )
                            pub_cmd.publish(zero)
                            pub_land.publish(Empty())
                            time.sleep(0.05)
                            pub_land.publish(Empty())
                            break
                if not takeoff_settled:
                    cmd = Twist()
                    cmd.linear.z = float(_clamp(k_z * (z_target - z), -v_z_max, v_z_max))
                    prev_vx = 0.0
                    prev_vy = 0.0
                    prev_vz = cmd.linear.z
                    prev_wz = 0.0
                    pub_cmd.publish(cmd)
                    r.sleep()
                    continue

            in_takeoff_grace = (
                takeoff_ts is not None
                and (
                    (not takeoff_settled)
                    or (takeoff_grace_sec > 0.0 and (now - takeoff_ts) < takeoff_grace_sec)
                )
            )
            if z_hard_max is not None and z > z_hard_max:
                if in_takeoff_grace:
                    if now - last_grace_warn_t > 1.0:
                        print(
                            f"[WARN] z={z:.3f} > z_hard_max={z_hard_max:.3f} during takeoff grace; "
                            "continuing and correcting down"
                        )
                        last_grace_warn_t = now
                else:
                    if z_over_start is None:
                        z_over_start = now
                        print(
                            f"[WARN] z high: z={z:.3f} > z_hard_max={z_hard_max:.3f}; "
                            "holding descent before trip"
                        )
                    over_dur = now - z_over_start
                    if z > (z_hard_max + z_hard_trip_margin) and over_dur >= z_hard_trip_hold_sec:
                        print(
                            f"[TRIP] z={z:.3f} > z_hard_max+margin="
                            f"{(z_hard_max + z_hard_trip_margin):.3f} for {over_dur:.2f}s -> landing"
                        )
                        pub_cmd.publish(zero)
                        pub_land.publish(Empty())
                        time.sleep(0.05)
                        pub_land.publish(Empty())
                        break
            else:
                z_over_start = None
            if z_hard_min is not None and z < z_hard_min:
                print(f"[TRIP] z={z:.3f} < z_hard_min={z_hard_min:.3f} -> landing")
                pub_cmd.publish(zero)
                pub_land.publish(Empty())
                time.sleep(0.05)
                pub_land.publish(Empty())
                break

            outside = (
                (x < (min_x - geofence_breach_eps))
                or (x > (max_x + geofence_breach_eps))
                or (y < (min_y - geofence_breach_eps))
                or (y > (max_y + geofence_breach_eps))
            )
            inside_recover_clear = (
                (min_x + geofence_recover_clearance) <= x <= (max_x - geofence_recover_clearance)
                and (min_y + geofence_recover_clearance) <= y <= (max_y - geofence_recover_clearance)
            )

            if outside:
                if geofence_action == "land":
                    if not tripped:
                        tripped = True
                        print(
                            "[TRIP] geofence breach: "
                            f"x={x:.3f} y={y:.3f} "
                            f"outside x=[{min_x:.3f},{max_x:.3f}] y=[{min_y:.3f},{max_y:.3f}] -> landing"
                        )
                    pub_cmd.publish(zero)
                    pub_land.publish(Empty())
                    time.sleep(0.05)
                    pub_land.publish(Empty())
                    break
                if not recovering:
                    recovering = True
                    print(
                        "[WARN] geofence breach: "
                        f"x={x:.3f} y={y:.3f} "
                        f"outside x=[{min_x:.3f},{max_x:.3f}] y=[{min_y:.3f},{max_y:.3f}] "
                        f"(eps={geofence_breach_eps:.3f}) -> recover"
                    )
            elif recovering and inside_recover_clear:
                recovering = False
                print(f"[INFO] geofence recovered at x={x:.3f} y={y:.3f}")

            desired_flow_yaw = None
            follow_tx = cx
            follow_ty = cy
            track_err = 0.0
            if controller_mode == "simple":
                if not wpt_init:
                    best_i = 0
                    best_d2 = float("inf")
                    for i, (wx, wy) in enumerate(waypoints):
                        d2 = (x - wx) * (x - wx) + (y - wy) * (y - wy)
                        if d2 < best_d2:
                            best_d2 = d2
                            best_i = i
                    wpt_idx = best_i
                    wpt_init = True

                if recovering:
                    best_i = 0
                    best_d2 = float("inf")
                    for i, (wx, wy) in enumerate(waypoints):
                        d2 = (x - wx) * (x - wx) + (y - wy) * (y - wy)
                        if d2 < best_d2:
                            best_d2 = d2
                            best_i = i
                    wpt_idx = best_i

                tx_w, ty_w = waypoints[wpt_idx]
                dx_t = tx_w - x
                dy_t = ty_w - y
                dist_t = math.hypot(dx_t, dy_t)
                if dist_t < max(0.05, simple_target_radius):
                    step = 1 if sign > 0 else -1
                    wpt_idx = (wpt_idx + step) % len(waypoints)
                    tx_w, ty_w = waypoints[wpt_idx]
                    dx_t = tx_w - x
                    dy_t = ty_w - y
                    dist_t = math.hypot(dx_t, dy_t)
                follow_tx, follow_ty = tx_w, ty_w
                track_err = dist_t

                vx_w = _clamp(simple_k_xy * dx_t, -v_xy_max, v_xy_max)
                vy_w = _clamp(simple_k_xy * dy_t, -v_xy_max, v_xy_max)
                v_norm_w = math.hypot(vx_w, vy_w)
                if v_norm_w > v_xy_max > 1e-9:
                    s = v_xy_max / v_norm_w
                    vx_w *= s
                    vy_w *= s
                if v_norm_w > 1e-6:
                    desired_flow_yaw = math.atan2(vy_w, vx_w)
            else:
                # Vector-field ellipse tracker.
                sxn = (x - cx) / max(1e-6, a)
                syn = (y - cy) / max(1e-6, b)
                s_norm = math.hypot(sxn, syn)
                if s_norm > 1e-4:
                    phi = math.atan2(syn, sxn)
                    phi_ref = phi
                else:
                    phi = phi_ref

                xt = cx + a * math.cos(phi)
                yt = cy + b * math.sin(phi)
                tx = -a * math.sin(phi)
                ty = b * math.cos(phi)
                t_norm = math.hypot(tx, ty)
                if t_norm < 1e-9:
                    tx_u, ty_u = -math.sin(phi), math.cos(phi)
                else:
                    tx_u, ty_u = tx / t_norm, ty / t_norm

                rx = xt - x
                ry = yt - y
                r_err = math.hypot(rx, ry)
                follow_tx, follow_ty = xt, yt
                track_err = r_err
                if r_err > 1e-9:
                    rx_u, ry_u = rx / r_err, ry / r_err
                else:
                    rx_u, ry_u = 0.0, 0.0

                k_rad = k_xy * (1.8 if recovering else 1.0)
                v_rad = _clamp(
                    k_rad * r_err,
                    0.0,
                    v_xy_max * (0.90 if recovering else 0.75),
                )
                r_switch = max(0.20 * min(a, b), 0.12)
                t_scale = _clamp(
                    1.0 - (r_err / max(1e-6, r_switch)),
                    (0.0 if recovering else 0.10),
                    1.0,
                )
                v_t = v_xy_max * (0.60 if recovering else 0.80) * t_scale

                vtx = sign * v_t * tx_u
                vty = sign * v_t * ty_u
                vrx = v_rad * rx_u
                vry = v_rad * ry_u

                vx_w = vtx + vrx
                vy_w = vty + vry
                v_norm_w = math.hypot(vx_w, vy_w)
                if v_norm_w > v_xy_max > 1e-9:
                    s = v_xy_max / v_norm_w
                    vx_w *= s
                    vy_w *= s
                desired_flow_yaw = math.atan2(sign * ty_u, sign * tx_u)

            # Transform desired XY velocity into body frame for /tello/cmd_vel.
            vx_b = math.cos(yaw_motion) * vx_w + math.sin(yaw_motion) * vy_w
            vy_b = -math.sin(yaw_motion) * vx_w + math.cos(yaw_motion) * vy_w
            if cmd_swap_xy:
                vx_b, vy_b = vy_b, vx_b
            vx_b *= cmd_sign_x
            vy_b *= cmd_sign_y
            v_norm = math.hypot(vx_b, vy_b)
            if v_norm > v_xy_max > 1e-9:
                s = v_xy_max / v_norm
                vx_b *= s
                vy_b *= s

            vz = _clamp(k_z * (z_target - z), -v_z_max, v_z_max)

            if yaw_mode == "face_center":
                yaw_for_control = _wrap_pi(yaw_ctrl + camera_yaw_bias)
            else:
                yaw_for_control = yaw_ctrl
            desired_yaw = yaw_for_control
            if yaw_mode == "none":
                wz = 0.0
                yaw_err = 0.0
            elif yaw_mode == "fixed":
                desired_yaw = math.radians(yaw_target_deg)
                yaw_err = _wrap_pi(desired_yaw - yaw_for_control)
                wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
            elif yaw_mode == "hold_start":
                desired_yaw = yaw0
                yaw_err = _wrap_pi(desired_yaw - yaw_for_control)
                wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
            elif yaw_mode == "face_center":
                desired_yaw = math.atan2(cy - y, cx - x)
                yaw_err = _wrap_pi(desired_yaw - yaw_for_control)
                wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
            else:
                # Face path direction produced by active controller.
                desired_yaw = desired_flow_yaw if desired_flow_yaw is not None else yaw_for_control
                yaw_err = _wrap_pi(desired_yaw - yaw_for_control)
                wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
            wz *= cmd_sign_wz

            # Prioritize heading: if yaw error is large, reduce XY translation.
            if yaw_mode != "none" and yaw_priority_deg > 0.0:
                lim = math.radians(yaw_priority_deg)
                ratio = 1.0 - (abs(yaw_err) / max(1e-6, lim))
                ratio = _clamp(ratio, 0.0, 1.0)
                scale_xy = max(0.0, min(1.0, max(xy_min_scale_when_yaw, ratio)))
                vx_b *= scale_xy
                vy_b *= scale_xy

            # Smooth commands to reduce OptiTrack jitter and zig-zag behavior.
            if cmd_smooth_alpha > 0.0:
                vx_b = prev_vx + cmd_smooth_alpha * (vx_b - prev_vx)
                vy_b = prev_vy + cmd_smooth_alpha * (vy_b - prev_vy)
                vz = prev_vz + cmd_smooth_alpha * (vz - prev_vz)
                wz = prev_wz + cmd_smooth_alpha * (wz - prev_wz)
            prev_vx = vx_b
            prev_vy = vy_b
            prev_vz = vz
            prev_wz = wz

            cmd = Twist()
            cmd.linear.x = float(vx_b)
            cmd.linear.y = float(vy_b)
            cmd.linear.z = float(vz)
            cmd.angular.z = float(wz)
            pub_cmd.publish(cmd)
            if log_every_sec > 0.0 and (now - last_loop_log_t) >= log_every_sec:
                d_center = math.hypot(x - cx, y - cy)
                d_track = math.hypot(x - follow_tx, y - follow_ty)
                print(
                    "[info] "
                    f"uav=({x:.2f},{y:.2f},{z:.2f}) "
                    f"ctr=({cx:.2f},{cy:.2f}) "
                    f"trk=({follow_tx:.2f},{follow_ty:.2f}) "
                    f"d_ctr={d_center:.3f} d_trk={d_track:.3f} e_trk={track_err:.3f} "
                    f"cmd_x={vx_b:.2f} cmd_y={vy_b:.2f} vz={vz:.2f} wz={wz:.2f} "
                    f"yaw_mot={math.degrees(yaw_motion):.1f} "
                    f"yaw={math.degrees(yaw_for_control):.1f} "
                    f"des={math.degrees(desired_yaw):.1f} "
                    f"err={math.degrees(yaw_err):.1f} "
                    f"mode={controller_mode}/{yaw_mode} recov={recovering}"
                )
                last_loop_log_t = now
            r.sleep()
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(10):
            pub_cmd.publish(zero)
            time.sleep(0.05)
        if land_on_exit:
            try:
                pub_land.publish(Empty())
                time.sleep(0.05)
                pub_land.publish(Empty())
                print("[info] land published on exit")
            except Exception:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
