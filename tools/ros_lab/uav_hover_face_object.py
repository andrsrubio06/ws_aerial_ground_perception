#!/usr/bin/env python3
"""Hover over a target pose and face an object using OptiTrack poses.

This is a simple calibration test:
- UAV moves to the target (e.g., Turtlebot) XY position and holds there.
- UAV yaw faces the object pose (e.g., ColabObj) using camera bias.
"""

import argparse
import json
import math
import sys
import time
from typing import Any, Dict, Optional, Tuple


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


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        out = json.load(f)
    if not isinstance(out, dict):
        raise ValueError(f"{path} must be a JSON object")
    return out


def _load_rect_bounds(path: str) -> Tuple[float, float, float, float]:
    data = _load_json(path)
    rect = data.get("rectangle") or data.get("rect")
    if not isinstance(rect, dict):
        raise ValueError(f"{path} has no rectangle/rect object")

    if {"min_x", "max_x", "min_y", "max_y"}.issubset(rect.keys()):
        x_min = float(rect["min_x"])
        x_max = float(rect["max_x"])
        y_min = float(rect["min_y"])
        y_max = float(rect["max_y"])
        return x_min, x_max, y_min, y_max

    if {"x_min", "x_max", "y_min", "y_max"}.issubset(rect.keys()):
        x_min = float(rect["x_min"])
        x_max = float(rect["x_max"])
        y_min = float(rect["y_min"])
        y_max = float(rect["y_max"])
        return x_min, x_max, y_min, y_max

    raise ValueError(f"{path} rect object missing min/max keys")


def main() -> int:
    parser = argparse.ArgumentParser(description="UAV hover over target and face object (OptiTrack).")
    parser.add_argument("--config", default="", help="JSON config path")
    parser.add_argument("--uav-pose", default="", help="UAV pose topic (PoseStamped/Odometry)")
    parser.add_argument("--target-pose", default="", help="Target pose topic (e.g., Turtlebot)")
    parser.add_argument("--object-pose", default="", help="Object pose topic (e.g., ColabObj)")
    parser.add_argument("--cmd-vel", default="", help="UAV cmd_vel topic (Twist)")
    parser.add_argument("--takeoff-topic", default="", help="UAV takeoff topic (std_msgs/Empty)")
    parser.add_argument("--land-topic", default="", help="UAV land topic (std_msgs/Empty)")
    parser.add_argument("--stop-topic", default="", help="External stop topic (std_msgs/Bool)")
    parser.add_argument("--rect-path", default="", help="Path to captured rectangle JSON for geofence")
    parser.add_argument("--geofence-margin", type=float, default=None, help="Inner safety margin (m)")
    parser.add_argument(
        "--trip-if-target-outside",
        action="store_true",
        help="Trip/land if target pose is outside geofence",
    )
    parser.add_argument(
        "--no-trip-if-target-outside",
        action="store_true",
        help="Do not trip when target goes outside geofence",
    )

    parser.add_argument("--rate", type=float, default=None, help="Control rate (Hz)")
    parser.add_argument("--v-xy-max", type=float, default=None, help="Max XY speed (m/s)")
    parser.add_argument("--k-xy", type=float, default=None, help="XY proportional gain")
    parser.add_argument("--xy-hold-radius", type=float, default=None, help="Hold radius around target (m)")
    parser.add_argument("--xy-hold-enter-radius", type=float, default=None, help="Enter XY hold radius (m)")
    parser.add_argument("--xy-hold-exit-radius", type=float, default=None, help="Exit XY hold radius (m)")
    parser.add_argument("--z-target", type=float, default=None, help="Fixed target altitude Z (m)")
    parser.add_argument("--v-z-max", type=float, default=None, help="Max Z speed (m/s)")
    parser.add_argument("--k-z", type=float, default=None, help="Z proportional gain")

    parser.add_argument(
        "--yaw-mode",
        default="",
        choices=["", "none", "face_object", "face_object_always", "hold_start", "fixed"],
    )
    parser.add_argument("--yaw-target-deg", type=float, default=None, help="Used when yaw-mode=fixed")
    parser.add_argument("--k-yaw", type=float, default=None, help="Yaw proportional gain")
    parser.add_argument("--omega-max", type=float, default=None, help="Max yaw rate (rad/s)")
    parser.add_argument("--yaw-offset-deg", type=float, default=None, help="Rigid-body yaw offset")
    parser.add_argument("--camera-yaw-bias-deg", type=float, default=None, help="Camera front bias (deg)")
    parser.add_argument(
        "--yaw-face-radius", type=float, default=None,
        help="Only face object when within this XY radius to target (m)"
    )
    parser.add_argument("--yaw-face-enter-radius", type=float, default=None, help="Enter face mode radius (m)")
    parser.add_argument("--yaw-face-exit-radius", type=float, default=None, help="Exit face mode radius (m)")
    parser.add_argument(
        "--face-hold-xy", action="store_true",
        help="When in face mode, force XY cmd to zero to stabilize yaw"
    )
    parser.add_argument(
        "--no-face-hold-xy", action="store_true",
        help="Allow XY cmd while in face mode"
    )
    parser.add_argument(
        "--face-xy-scale",
        type=float,
        default=None,
        help="Scale XY correction while in face mode (0.0..1.0). "
             "Use >0 to prevent drift while rotating.",
    )

    parser.add_argument("--cmd-sign-x", type=float, default=None, help="Sign for cmd linear.x (+1 or -1)")
    parser.add_argument("--cmd-sign-y", type=float, default=None, help="Sign for cmd linear.y (+1 or -1)")
    parser.add_argument("--cmd-sign-wz", type=float, default=None, help="Sign for cmd angular.z (+1 or -1)")
    parser.add_argument("--cmd-swap-xy", action="store_true", help="Swap cmd linear.x and linear.y")
    parser.add_argument("--no-cmd-swap-xy", action="store_true", help="Do not swap cmd linear.x and linear.y")
    parser.add_argument(
        "--use-yaw-offset-for-motion",
        action="store_true",
        help="Apply yaw_offset_deg to world->body XY transform (normally keep disabled)",
    )
    parser.add_argument(
        "--no-use-yaw-offset-for-motion",
        action="store_true",
        help="Do not apply yaw_offset_deg to world->body XY transform",
    )
    parser.add_argument(
        "--tello-cmd-mapping",
        action="store_true",
        help="Map body commands to tello_driver semantics (linear.x=roll/right, linear.y=pitch/forward)",
    )
    parser.add_argument(
        "--no-tello-cmd-mapping",
        action="store_true",
        help="Use direct mapping (linear.x=body_x, linear.y=body_y)",
    )
    parser.add_argument(
        "--auto-motion-yaw-calib",
        action="store_true",
        help="Run a short forward pulse after takeoff to auto-calibrate motion yaw bias",
    )
    parser.add_argument(
        "--no-auto-motion-yaw-calib",
        action="store_true",
        help="Disable startup motion yaw auto-calibration",
    )
    parser.add_argument(
        "--motion-probe-speed",
        type=float,
        default=None,
        help="Probe speed for startup motion yaw auto-calibration (m/s)",
    )
    parser.add_argument(
        "--motion-probe-sec",
        type=float,
        default=None,
        help="Probe pulse duration for startup motion yaw auto-calibration (s)",
    )
    parser.add_argument(
        "--motion-probe-settle-sec",
        type=float,
        default=None,
        help="Settle time before/after probe pulse (s)",
    )
    parser.add_argument(
        "--motion-probe-min-dist",
        type=float,
        default=None,
        help="Minimum probe displacement to accept auto-calibration (m)",
    )
    parser.add_argument(
        "--auto-motion-yaw-flip-on-diverge",
        action="store_true",
        help="If UAV keeps moving away from target, flip motion yaw by 180 deg once",
    )
    parser.add_argument(
        "--no-auto-motion-yaw-flip-on-diverge",
        action="store_true",
        help="Disable automatic 180 deg motion yaw flip on sustained divergence",
    )
    parser.add_argument(
        "--diverge-dist-eps",
        type=float,
        default=None,
        help="Distance increase threshold to count as divergence (m)",
    )
    parser.add_argument(
        "--diverge-hold-sec",
        type=float,
        default=None,
        help="Continuous divergence time before auto yaw flip (s)",
    )
    parser.add_argument(
        "--auto-cmd-sign-calib",
        action="store_true",
        help="Run short +X/+Y pulses after takeoff to auto-correct cmd_sign_x/cmd_sign_y",
    )
    parser.add_argument(
        "--no-auto-cmd-sign-calib",
        action="store_true",
        help="Disable startup cmd sign auto-calibration",
    )
    parser.add_argument(
        "--cmd-sign-probe-speed",
        type=float,
        default=None,
        help="Probe speed for cmd sign auto-calibration (m/s)",
    )
    parser.add_argument(
        "--cmd-sign-probe-sec",
        type=float,
        default=None,
        help="Probe pulse duration for cmd sign auto-calibration (s)",
    )
    parser.add_argument(
        "--cmd-sign-probe-settle-sec",
        type=float,
        default=None,
        help="Settle time before/after sign probe pulse (s)",
    )
    parser.add_argument(
        "--cmd-sign-probe-min-dist",
        type=float,
        default=None,
        help="Minimum probe displacement to accept sign auto-calibration (m)",
    )

    parser.add_argument("--calc-yaw-offset", action="store_true", help="Print suggested yaw_offset_deg and exit")
    parser.add_argument(
        "--calc-camera-bias", action="store_true",
        help="Print suggested camera_yaw_bias_deg (using current yaw_offset_deg) and exit"
    )

    parser.add_argument("--auto-takeoff", action="store_true", help="Publish /takeoff on startup")
    parser.add_argument("--no-auto-takeoff", action="store_true", help="Do not publish /takeoff on startup")
    parser.add_argument("--takeoff-wait-sec", type=float, default=None, help="Wait after takeoff publish (s)")
    parser.add_argument(
        "--takeoff-settle-z-min",
        type=float,
        default=None,
        help="Before XY control, wait until UAV reaches at least this Z after takeoff (m)",
    )
    parser.add_argument(
        "--takeoff-settle-timeout-sec",
        type=float,
        default=None,
        help="Max wait for takeoff settle Z gate (s)",
    )
    parser.add_argument(
        "--require-takeoff-settle",
        action="store_true",
        help="Abort if takeoff settle gate is not reached",
    )
    parser.add_argument(
        "--no-require-takeoff-settle",
        action="store_true",
        help="Continue even if takeoff settle gate is not reached",
    )
    parser.add_argument("--land-on-exit", action="store_true", help="Publish /land on shutdown")
    parser.add_argument("--no-land-on-exit", action="store_true", help="Disable landing on shutdown")
    parser.add_argument("--stop-if-no-pose-sec", type=float, default=None, help="Stop/land if no pose for N sec")
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if args.config:
        try:
            cfg = _load_json(args.config)
        except Exception as e:
            print(f"[err] failed to load config {args.config}: {e}", file=sys.stderr)
            return 2

    uav_pose = args.uav_pose or cfg.get("uav_pose_topic") or "/natnet_ros/ColabTello/pose"
    target_pose = args.target_pose or cfg.get("target_pose_topic") or "/natnet_ros/ColabTurtle/pose"
    object_pose = args.object_pose or cfg.get("object_pose_topic") or "/natnet_ros/ColabObj/pose"
    cmd_vel_topic = args.cmd_vel or cfg.get("cmd_vel_topic") or "/tello/cmd_vel"
    takeoff_topic = args.takeoff_topic or cfg.get("takeoff_topic") or "/tello/takeoff"
    land_topic = args.land_topic or cfg.get("land_topic") or "/tello/land"
    stop_topic = args.stop_topic or cfg.get("stop_topic") or "/ros_lab/uav_hover_stop"
    rect_path = args.rect_path or cfg.get("rect_path", "")

    rate_hz = float(args.rate if args.rate is not None else cfg.get("rate_hz", 20.0))
    v_xy_max = float(args.v_xy_max if args.v_xy_max is not None else cfg.get("v_xy_max", 0.30))
    k_xy = float(args.k_xy if args.k_xy is not None else cfg.get("k_xy", 0.8))
    xy_hold_radius = float(
        args.xy_hold_radius if args.xy_hold_radius is not None else cfg.get("xy_hold_radius_m", 0.20)
    )
    xy_hold_enter = float(
        args.xy_hold_enter_radius
        if args.xy_hold_enter_radius is not None
        else cfg.get("xy_hold_enter_radius_m", xy_hold_radius)
    )
    xy_hold_exit = float(
        args.xy_hold_exit_radius
        if args.xy_hold_exit_radius is not None
        else cfg.get("xy_hold_exit_radius_m", xy_hold_enter + 0.12)
    )
    if xy_hold_exit < xy_hold_enter:
        xy_hold_exit = xy_hold_enter
    z_target = float(args.z_target if args.z_target is not None else cfg.get("z_target_m", 1.0))
    v_z_max = float(args.v_z_max if args.v_z_max is not None else cfg.get("v_z_max", 0.30))
    k_z = float(args.k_z if args.k_z is not None else cfg.get("k_z", 1.0))

    yaw_mode = args.yaw_mode or cfg.get("yaw_mode", "face_object")
    yaw_target_deg = float(args.yaw_target_deg if args.yaw_target_deg is not None else cfg.get("yaw_target_deg", 0.0))
    k_yaw = float(args.k_yaw if args.k_yaw is not None else cfg.get("k_yaw", 1.2))
    omega_max = float(args.omega_max if args.omega_max is not None else cfg.get("omega_max", 0.8))
    yaw_offset_deg = float(args.yaw_offset_deg if args.yaw_offset_deg is not None else cfg.get("yaw_offset_deg", 0.0))
    camera_yaw_bias_deg = float(
        args.camera_yaw_bias_deg if args.camera_yaw_bias_deg is not None else cfg.get("camera_yaw_bias_deg", 0.0)
    )
    yaw_face_radius = float(
        args.yaw_face_radius if args.yaw_face_radius is not None else cfg.get("yaw_face_radius_m", xy_hold_radius)
    )
    yaw_face_enter = float(
        args.yaw_face_enter_radius
        if args.yaw_face_enter_radius is not None
        else cfg.get("yaw_face_enter_radius_m", yaw_face_radius)
    )
    yaw_face_exit = float(
        args.yaw_face_exit_radius
        if args.yaw_face_exit_radius is not None
        else cfg.get("yaw_face_exit_radius_m", max(yaw_face_enter + 0.08, yaw_face_radius + 0.08))
    )
    if yaw_face_exit < yaw_face_enter:
        yaw_face_exit = yaw_face_enter
    face_hold_xy = bool(cfg.get("face_hold_xy", True))
    if args.face_hold_xy:
        face_hold_xy = True
    if args.no_face_hold_xy:
        face_hold_xy = False
    face_xy_scale = float(
        args.face_xy_scale if args.face_xy_scale is not None else cfg.get("face_xy_scale", 0.35)
    )
    face_xy_scale = _clamp(face_xy_scale, 0.0, 1.0)

    cmd_sign_x = float(args.cmd_sign_x if args.cmd_sign_x is not None else cfg.get("cmd_sign_x", 1.0))
    cmd_sign_y = float(args.cmd_sign_y if args.cmd_sign_y is not None else cfg.get("cmd_sign_y", 1.0))
    cmd_sign_wz = float(args.cmd_sign_wz if args.cmd_sign_wz is not None else cfg.get("cmd_sign_wz", 1.0))
    cmd_swap_xy = bool(cfg.get("cmd_swap_xy", False))
    if args.cmd_swap_xy:
        cmd_swap_xy = True
    if args.no_cmd_swap_xy:
        cmd_swap_xy = False
    use_yaw_offset_for_motion = bool(cfg.get("use_yaw_offset_for_motion", False))
    if args.use_yaw_offset_for_motion:
        use_yaw_offset_for_motion = True
    if args.no_use_yaw_offset_for_motion:
        use_yaw_offset_for_motion = False
    tello_cmd_mapping = bool(cfg.get("tello_cmd_mapping", False))
    if args.tello_cmd_mapping:
        tello_cmd_mapping = True
    if args.no_tello_cmd_mapping:
        tello_cmd_mapping = False
    auto_motion_yaw_calib = bool(cfg.get("auto_motion_yaw_calib", True))
    if args.auto_motion_yaw_calib:
        auto_motion_yaw_calib = True
    if args.no_auto_motion_yaw_calib:
        auto_motion_yaw_calib = False
    motion_probe_speed = float(
        args.motion_probe_speed if args.motion_probe_speed is not None else cfg.get("motion_probe_speed", 0.12)
    )
    motion_probe_sec = float(
        args.motion_probe_sec if args.motion_probe_sec is not None else cfg.get("motion_probe_sec", 0.35)
    )
    motion_probe_settle_sec = float(
        args.motion_probe_settle_sec
        if args.motion_probe_settle_sec is not None
        else cfg.get("motion_probe_settle_sec", 0.25)
    )
    motion_probe_min_dist = float(
        args.motion_probe_min_dist if args.motion_probe_min_dist is not None else cfg.get("motion_probe_min_dist", 0.015)
    )
    motion_yaw_bias_max_deg = float(cfg.get("motion_yaw_bias_max_deg", 90.0))
    auto_motion_yaw_flip_on_diverge = bool(cfg.get("auto_motion_yaw_flip_on_diverge", True))
    if args.auto_motion_yaw_flip_on_diverge:
        auto_motion_yaw_flip_on_diverge = True
    if args.no_auto_motion_yaw_flip_on_diverge:
        auto_motion_yaw_flip_on_diverge = False
    diverge_dist_eps = float(
        args.diverge_dist_eps if args.diverge_dist_eps is not None else cfg.get("diverge_dist_eps_m", 0.004)
    )
    diverge_hold_sec = float(
        args.diverge_hold_sec if args.diverge_hold_sec is not None else cfg.get("diverge_hold_sec", 1.2)
    )
    diverge_total_increase = float(cfg.get("diverge_total_increase_m", 0.08))
    auto_cmd_sign_flip_on_diverge = bool(cfg.get("auto_cmd_sign_flip_on_diverge", True))
    auto_cmd_sign_calib = bool(cfg.get("auto_cmd_sign_calib", True))
    if args.auto_cmd_sign_calib:
        auto_cmd_sign_calib = True
    if args.no_auto_cmd_sign_calib:
        auto_cmd_sign_calib = False
    cmd_sign_probe_speed = float(
        args.cmd_sign_probe_speed if args.cmd_sign_probe_speed is not None else cfg.get("cmd_sign_probe_speed", 0.10)
    )
    cmd_sign_probe_sec = float(
        args.cmd_sign_probe_sec if args.cmd_sign_probe_sec is not None else cfg.get("cmd_sign_probe_sec", 0.25)
    )
    cmd_sign_probe_settle_sec = float(
        args.cmd_sign_probe_settle_sec
        if args.cmd_sign_probe_settle_sec is not None
        else cfg.get("cmd_sign_probe_settle_sec", 0.20)
    )
    cmd_sign_probe_min_dist = float(
        args.cmd_sign_probe_min_dist
        if args.cmd_sign_probe_min_dist is not None
        else cfg.get("cmd_sign_probe_min_dist", 0.012)
    )

    auto_takeoff = bool(cfg.get("auto_takeoff", True))
    if args.auto_takeoff:
        auto_takeoff = True
    if args.no_auto_takeoff:
        auto_takeoff = False
    takeoff_wait_sec = float(args.takeoff_wait_sec if args.takeoff_wait_sec is not None else cfg.get("takeoff_wait_sec", 0.5))
    takeoff_settle_z_min = float(
        args.takeoff_settle_z_min if args.takeoff_settle_z_min is not None else cfg.get("takeoff_settle_z_min_m", 0.35)
    )
    takeoff_settle_timeout_sec = float(
        args.takeoff_settle_timeout_sec
        if args.takeoff_settle_timeout_sec is not None
        else cfg.get("takeoff_settle_timeout_sec", 6.0)
    )
    takeoff_require_settle = bool(cfg.get("takeoff_require_settle", True))
    if args.require_takeoff_settle:
        takeoff_require_settle = True
    if args.no_require_takeoff_settle:
        takeoff_require_settle = False
    land_on_exit = bool(cfg.get("land_on_exit", True))
    if args.land_on_exit:
        land_on_exit = True
    if args.no_land_on_exit:
        land_on_exit = False
    stop_if_no_pose = float(
        args.stop_if_no_pose_sec if args.stop_if_no_pose_sec is not None else cfg.get("stop_if_no_pose_sec", 1.0)
    )
    geofence_margin = float(
        args.geofence_margin if args.geofence_margin is not None else cfg.get("geofence_margin_m", 0.10)
    )
    trip_if_target_outside = bool(cfg.get("trip_if_target_outside", True))
    if args.trip_if_target_outside:
        trip_if_target_outside = True
    if args.no_trip_if_target_outside:
        trip_if_target_outside = False

    try:
        import rospy
        import rostopic
        from geometry_msgs.msg import Twist
        from std_msgs.msg import Bool, Empty
    except Exception as e:
        print(f"[err] ROS imports failed: {e}", file=sys.stderr)
        return 2

    rospy.init_node("uav_hover_face_object", anonymous=True)

    def _resolve(topic: str):
        msg_cls, real_topic, _ = rostopic.get_topic_class(topic, blocking=False)
        if msg_cls is None:
            raise RuntimeError(f"cannot resolve topic class for: {topic}")
        return msg_cls, real_topic

    try:
        uav_cls, uav_topic = _resolve(uav_pose)
        tgt_cls, tgt_topic = _resolve(target_pose)
        obj_cls, obj_topic = _resolve(object_pose)
    except Exception as e:
        print(f"[err] {e}", file=sys.stderr)
        return 2

    latest: Dict[str, Dict[str, Any]] = {
        "uav": {"msg": None, "t": 0.0},
        "tgt": {"msg": None, "t": 0.0},
        "obj": {"msg": None, "t": 0.0},
    }

    def _make_cb(key: str):
        def _cb(msg: Any) -> None:
            latest[key]["msg"] = msg
            latest[key]["t"] = time.time()
        return _cb

    rospy.Subscriber(uav_topic, uav_cls, _make_cb("uav"), queue_size=1)
    rospy.Subscriber(tgt_topic, tgt_cls, _make_cb("tgt"), queue_size=1)
    rospy.Subscriber(obj_topic, obj_cls, _make_cb("obj"), queue_size=1)

    pub_cmd = rospy.Publisher(cmd_vel_topic, Twist, queue_size=1)
    pub_takeoff = rospy.Publisher(takeoff_topic, Empty, queue_size=1)
    pub_land = rospy.Publisher(land_topic, Empty, queue_size=1)
    zero = Twist()
    stop_flag: Dict[str, bool] = {"stop": False}

    def _stop_cb(msg: Any) -> None:
        stop_flag["stop"] = bool(getattr(msg, "data", False))

    rospy.Subscriber(stop_topic, Bool, _stop_cb, queue_size=1)

    yaw_offset = math.radians(yaw_offset_deg)
    camera_yaw_bias = math.radians(camera_yaw_bias_deg)

    geofence: Optional[Tuple[float, float, float, float]] = None
    if rect_path:
        try:
            geofence = _load_rect_bounds(rect_path)
        except Exception as e:
            print(f"[err] failed to load geofence rect from {rect_path}: {e}", file=sys.stderr)
            return 2

    print(f"[info] uav_pose={uav_topic}")
    print(f"[info] target_pose={tgt_topic}")
    print(f"[info] object_pose={obj_topic}")
    print(f"[info] cmd_vel={cmd_vel_topic}")
    print(f"[info] takeoff_topic={takeoff_topic} auto_takeoff={auto_takeoff}")
    print(f"[info] land_topic={land_topic}")
    print(f"[info] stop_topic={stop_topic} (publish std_msgs/Bool true to force land)")
    print(f"[info] tello_cmd_mapping={tello_cmd_mapping}")
    print(f"[info] use_yaw_offset_for_motion={use_yaw_offset_for_motion}")
    print(f"[info] cmd map swap_xy={cmd_swap_xy} sign_x={cmd_sign_x:.1f} sign_y={cmd_sign_y:.1f} sign_wz={cmd_sign_wz:.1f}")
    print(
        f"[info] auto_motion_yaw_calib={auto_motion_yaw_calib} "
        f"probe(speed={motion_probe_speed:.2f}, sec={motion_probe_sec:.2f}, "
        f"settle={motion_probe_settle_sec:.2f}, min_dist={motion_probe_min_dist:.3f}, "
        f"bias_max_deg={motion_yaw_bias_max_deg:.1f})"
    )
    print(
        f"[info] auto_motion_yaw_flip_on_diverge={auto_motion_yaw_flip_on_diverge} "
        f"diverge_eps={diverge_dist_eps:.3f} hold={diverge_hold_sec:.2f}s "
        f"total_inc={diverge_total_increase:.3f} "
        f"auto_cmd_sign_flip_on_diverge={auto_cmd_sign_flip_on_diverge}"
    )
    print(
        f"[info] auto_cmd_sign_calib={auto_cmd_sign_calib} "
        f"probe(speed={cmd_sign_probe_speed:.2f}, sec={cmd_sign_probe_sec:.2f}, "
        f"settle={cmd_sign_probe_settle_sec:.2f}, min_dist={cmd_sign_probe_min_dist:.3f})"
    )
    if geofence is not None:
        x_min, x_max, y_min, y_max = geofence
        print(
            f"[info] geofence x=[{x_min:.3f},{x_max:.3f}] y=[{y_min:.3f},{y_max:.3f}] "
            f"margin={geofence_margin:.3f} trip_if_target_outside={trip_if_target_outside}"
        )
    print(
        f"[info] v_xy_max={v_xy_max:.2f} k_xy={k_xy:.2f} "
        f"hold_enter={xy_hold_enter:.2f} hold_exit={xy_hold_exit:.2f}"
    )
    print(f"[info] z_target={z_target:.2f} v_z_max={v_z_max:.2f} k_z={k_z:.2f}")
    print(
        f"[info] takeoff_settle_z_min={takeoff_settle_z_min:.2f}m "
        f"timeout={takeoff_settle_timeout_sec:.1f}s "
        f"require={takeoff_require_settle}"
    )
    print(
        f"[info] yaw_mode={yaw_mode} yaw_offset_deg={yaw_offset_deg:.1f} "
        f"camera_yaw_bias_deg={camera_yaw_bias_deg:.1f} "
        f"yaw_face_enter={yaw_face_enter:.2f} yaw_face_exit={yaw_face_exit:.2f}"
    )
    print(f"[info] face_hold_xy={face_hold_xy} face_xy_scale={face_xy_scale:.2f}")

    # Detect competing publishers, which can silently override this controller.
    try:
        _, _, sys_state = rospy.get_master().getSystemState()
        pub_state = sys_state[0]  # [(topic, [node1, node2, ...]), ...]
        pub_map = {topic: nodes for topic, nodes in pub_state}
        cmd_nodes = pub_map.get(cmd_vel_topic, [])
        land_nodes = pub_map.get(land_topic, [])
        if len(cmd_nodes) > 1:
            print(f"[warn] multiple publishers on {cmd_vel_topic}: {cmd_nodes}")
        if len(land_nodes) > 1:
            print(f"[warn] multiple publishers on {land_topic}: {land_nodes}")
    except Exception:
        pass

    # Wait first poses.
    t0 = time.time()
    while not rospy.is_shutdown():
        if all(latest[k]["msg"] is not None for k in ("uav", "tgt", "obj")):
            break
        if time.time() - t0 > 5.0:
            print("[wait] waiting for pose topics...")
            t0 = time.time()
        time.sleep(0.05)

    if any(latest[k]["msg"] is None for k in ("uav", "tgt", "obj")):
        print("[err] pose topics not ready", file=sys.stderr)
        return 2

    if args.calc_yaw_offset or args.calc_camera_bias:
        uav = latest["uav"]["msg"]
        obj = latest["obj"]["msg"]
        x, y, _, yaw = _extract_xyz_yaw(uav)
        ox, oy, _, _ = _extract_xyz_yaw(obj)
        desired_yaw = math.atan2(oy - y, ox - x)
        if args.calc_yaw_offset:
            suggested = _wrap_pi(desired_yaw - yaw)
            print(f"[calc] suggested yaw_offset_deg={math.degrees(suggested):.1f} (assumes camera_yaw_bias_deg=0)")
        if args.calc_camera_bias:
            suggested = _wrap_pi(desired_yaw - _wrap_pi(yaw + yaw_offset))
            print(f"[calc] suggested camera_yaw_bias_deg={math.degrees(suggested):.1f}")
        return 0

    if auto_takeoff:
        if geofence is not None and latest["uav"]["msg"] is not None:
            ux0, uy0, _, _ = _extract_xyz_yaw(latest["uav"]["msg"])
            x_min, x_max, y_min, y_max = geofence
            in_uav_bounds = (
                (x_min + geofence_margin) <= ux0 <= (x_max - geofence_margin)
                and (y_min + geofence_margin) <= uy0 <= (y_max - geofence_margin)
            )
            if not in_uav_bounds:
                print(
                    f"[TRIP] UAV outside geofence before takeoff: "
                    f"uav=({ux0:.3f},{uy0:.3f}) "
                    f"bounds x=[{x_min + geofence_margin:.3f},{x_max - geofence_margin:.3f}] "
                    f"y=[{y_min + geofence_margin:.3f},{y_max - geofence_margin:.3f}] -> aborting"
                )
                return 2

        if geofence is not None and latest["tgt"]["msg"] is not None:
            tx0, ty0, _, _ = _extract_xyz_yaw(latest["tgt"]["msg"])
            x_min, x_max, y_min, y_max = geofence
            in_target_bounds = (
                (x_min + geofence_margin) <= tx0 <= (x_max - geofence_margin)
                and (y_min + geofence_margin) <= ty0 <= (y_max - geofence_margin)
            )
            if trip_if_target_outside and not in_target_bounds:
                print(
                    f"[TRIP] target outside geofence before takeoff: "
                    f"tgt=({tx0:.3f},{ty0:.3f}) -> aborting"
                )
                return 2
        pub_takeoff.publish(Empty())
        time.sleep(0.05)
        pub_takeoff.publish(Empty())
        print(f"[info] takeoff published; waiting {takeoff_wait_sec:.1f}s")
        time.sleep(max(0.0, takeoff_wait_sec))

        # Keep zero XY during takeoff settle to avoid drifting while the drone
        # is still climbing from the internal auto-takeoff routine.
        settle_start = time.time()
        while not rospy.is_shutdown():
            ux, uy, uz, _ = _extract_xyz_yaw(latest["uav"]["msg"])
            if uz >= takeoff_settle_z_min:
                print(f"[info] takeoff settle reached z={uz:.3f}m")
                break
            if (time.time() - settle_start) > max(0.0, takeoff_settle_timeout_sec):
                msg = (
                    f"[warn] takeoff settle timeout: z={uz:.3f}m < {takeoff_settle_z_min:.3f}m; "
                    "continuing"
                )
                if takeoff_require_settle:
                    print(
                        msg.replace("continuing", "aborting control loop (takeoff not confirmed)")
                    )
                    for _ in range(5):
                        pub_cmd.publish(zero)
                        time.sleep(0.03)
                    return 2
                print(msg)
                break
            pub_cmd.publish(zero)
            time.sleep(0.03)

    motion_yaw_bias = 0.0
    if auto_motion_yaw_calib:
        try:
            px0, py0, pz0, pyaw_raw0 = _extract_xyz_yaw(latest["uav"]["msg"])
            if pz0 < 0.20:
                print(
                    f"[warn] skip auto motion yaw calibration: z={pz0:.3f}m too low "
                    "(takeoff not settled yet)"
                )
            else:
                # Probe physical "forward" direction (driver pitch+) directly, then
                # align motion yaw so world->body transform matches real flight.
                probe_cmd_fwd = Twist()
                probe_cmd_fwd.linear.y = float(_clamp(motion_probe_speed, -0.35, 0.35))
                probe_cmd_back = Twist()
                probe_cmd_back.linear.y = -probe_cmd_fwd.linear.y

                t_end = time.time() + max(0.0, motion_probe_settle_sec)
                while time.time() < t_end:
                    pub_cmd.publish(zero)
                    time.sleep(0.03)

                t_end = time.time() + max(0.05, motion_probe_sec)
                while time.time() < t_end:
                    pub_cmd.publish(probe_cmd_fwd)
                    time.sleep(0.03)

                t_end = time.time() + max(0.0, motion_probe_settle_sec)
                while time.time() < t_end:
                    pub_cmd.publish(zero)
                    time.sleep(0.03)

                px1, py1, _, _ = _extract_xyz_yaw(latest["uav"]["msg"])
                mdx = px1 - px0
                mdy = py1 - py0
                mdist = math.hypot(mdx, mdy)

                # Back pulse to roughly cancel the probe displacement.
                t_end = time.time() + max(0.05, motion_probe_sec)
                while time.time() < t_end:
                    pub_cmd.publish(probe_cmd_back)
                    time.sleep(0.03)
                t_end = time.time() + max(0.0, motion_probe_settle_sec)
                while time.time() < t_end:
                    pub_cmd.publish(zero)
                    time.sleep(0.03)

                if mdist < motion_probe_min_dist:
                    print(
                        f"[warn] auto motion yaw calibration rejected: probe_dist={mdist:.3f}m "
                        f"< {motion_probe_min_dist:.3f}m"
                    )
                else:
                    probe_heading = math.atan2(mdy, mdx)
                    base_motion_yaw = _wrap_pi(pyaw_raw0 + yaw_offset) if use_yaw_offset_for_motion else pyaw_raw0
                    candidate_bias = _wrap_pi(probe_heading - base_motion_yaw)
                    if abs(math.degrees(candidate_bias)) > motion_yaw_bias_max_deg:
                        print(
                            "[warn] auto motion yaw calibration rejected: "
                            f"candidate_bias={math.degrees(candidate_bias):.1f}deg "
                            f"> bias_max_deg={motion_yaw_bias_max_deg:.1f}"
                        )
                    else:
                        motion_yaw_bias = candidate_bias
                        print(
                            "[info] auto motion yaw calibration: "
                            f"probe_heading={math.degrees(probe_heading):.1f}deg "
                            f"base={math.degrees(base_motion_yaw):.1f}deg "
                            f"bias={math.degrees(motion_yaw_bias):.1f}deg "
                            f"probe_dist={mdist:.3f}m"
                        )
        except Exception as e:
            print(f"[warn] auto motion yaw calibration failed: {e}")

    if auto_cmd_sign_calib:
        try:
            sx0 = cmd_sign_x
            sy0 = cmd_sign_y

            def _probe_disp(px_cmd: float, py_cmd: float) -> Tuple[float, float, float]:
                t_end = time.time() + max(0.0, cmd_sign_probe_settle_sec)
                while time.time() < t_end:
                    pub_cmd.publish(zero)
                    time.sleep(0.03)

                x0p, y0p, _, _ = _extract_xyz_yaw(latest["uav"]["msg"])

                p = Twist()
                p.linear.x = float(_clamp(px_cmd, -0.35, 0.35))
                p.linear.y = float(_clamp(py_cmd, -0.35, 0.35))
                t_end = time.time() + max(0.05, cmd_sign_probe_sec)
                while time.time() < t_end:
                    pub_cmd.publish(p)
                    time.sleep(0.03)

                t_end = time.time() + max(0.0, cmd_sign_probe_settle_sec)
                while time.time() < t_end:
                    pub_cmd.publish(zero)
                    time.sleep(0.03)

                x1p, y1p, _, _ = _extract_xyz_yaw(latest["uav"]["msg"])
                ddx = x1p - x0p
                ddy = y1p - y0p
                dd = math.hypot(ddx, ddy)

                # Return near start to reduce drift from probe.
                p.linear.x = -p.linear.x
                p.linear.y = -p.linear.y
                t_end = time.time() + max(0.05, cmd_sign_probe_sec)
                while time.time() < t_end:
                    pub_cmd.publish(p)
                    time.sleep(0.03)
                t_end = time.time() + max(0.0, cmd_sign_probe_settle_sec)
                while time.time() < t_end:
                    pub_cmd.publish(zero)
                    time.sleep(0.03)

                return ddx, ddy, dd

            _, _, zc, yaw_raw_c = _extract_xyz_yaw(latest["uav"]["msg"])
            if zc < 0.20:
                print(f"[warn] skip auto cmd sign calibration: z={zc:.3f}m too low")
            else:
                # Project probe displacement into the controller body frame.
                base_motion_yaw = _wrap_pi(yaw_raw_c + yaw_offset) if use_yaw_offset_for_motion else yaw_raw_c
                yaw_probe = _wrap_pi(base_motion_yaw + motion_yaw_bias)

                # Probe +cmd_x.
                ddx_x, ddy_x, dist_x = _probe_disp(cmd_sign_probe_speed, 0.0)
                if dist_x >= cmd_sign_probe_min_dist:
                    fwd_x = math.cos(yaw_probe) * ddx_x + math.sin(yaw_probe) * ddy_x
                    left_x = -math.sin(yaw_probe) * ddx_x + math.cos(yaw_probe) * ddy_x
                    # Expectations:
                    # - tello_cmd_mapping: +cmd_x should move right => left component negative
                    # - direct mapping:    +cmd_x should move forward => fwd component positive
                    if tello_cmd_mapping:
                        if left_x > 0.0:
                            cmd_sign_x *= -1.0
                    else:
                        if fwd_x < 0.0:
                            cmd_sign_x *= -1.0
                else:
                    print(
                        f"[warn] auto cmd sign X rejected: probe_dist={dist_x:.3f}m "
                        f"< {cmd_sign_probe_min_dist:.3f}m"
                    )

                # Probe +cmd_y.
                ddx_y, ddy_y, dist_y = _probe_disp(0.0, cmd_sign_probe_speed)
                if dist_y >= cmd_sign_probe_min_dist:
                    fwd_y = math.cos(yaw_probe) * ddx_y + math.sin(yaw_probe) * ddy_y
                    left_y = -math.sin(yaw_probe) * ddx_y + math.cos(yaw_probe) * ddy_y
                    # Expectations:
                    # - tello_cmd_mapping: +cmd_y should move forward => fwd component positive
                    # - direct mapping:    +cmd_y should move left => left component positive
                    if tello_cmd_mapping:
                        if fwd_y < 0.0:
                            cmd_sign_y *= -1.0
                    else:
                        if left_y < 0.0:
                            cmd_sign_y *= -1.0
                else:
                    print(
                        f"[warn] auto cmd sign Y rejected: probe_dist={dist_y:.3f}m "
                        f"< {cmd_sign_probe_min_dist:.3f}m"
                    )

                if (cmd_sign_x != sx0) or (cmd_sign_y != sy0):
                    print(
                        f"[info] auto cmd sign calibration: "
                        f"sign_x {sx0:+.0f}->{cmd_sign_x:+.0f}, "
                        f"sign_y {sy0:+.0f}->{cmd_sign_y:+.0f}"
                    )
                else:
                    print(
                        f"[info] auto cmd sign calibration: no change "
                        f"(sign_x={cmd_sign_x:+.0f}, sign_y={cmd_sign_y:+.0f})"
                    )
        except Exception as e:
            print(f"[warn] auto cmd sign calibration failed: {e}")

    # Capture starting yaw (after offset) for hold_start mode.
    x0, y0, z0, yaw0_raw = _extract_xyz_yaw(latest["uav"]["msg"])
    yaw0 = _wrap_pi(yaw0_raw + yaw_offset)
    face_active = False
    xy_hold_active = False
    prev_dist: Optional[float] = None
    diverge_count = 0
    diverge_total = 0.0
    diverge_flip_done = False
    cmd_sign_flip_stage = 0

    r = rospy.Rate(max(1.0, rate_hz))
    last_log = 0.0
    try:
        while not rospy.is_shutdown():
            now = time.time()
            if stop_flag["stop"]:
                print("[TRIP] external stop -> landing")
                pub_cmd.publish(zero)
                pub_land.publish(Empty())
                time.sleep(0.05)
                pub_land.publish(Empty())
                break

            if stop_if_no_pose > 0:
                for key in ("uav", "tgt", "obj"):
                    if (now - latest[key]["t"]) > stop_if_no_pose:
                        pub_cmd.publish(zero)
                        print(f"[TRIP] pose timeout on {key} -> landing")
                        pub_land.publish(Empty())
                        time.sleep(0.05)
                        pub_land.publish(Empty())
                        return 2

            uav = latest["uav"]["msg"]
            tgt = latest["tgt"]["msg"]
            obj = latest["obj"]["msg"]
            x, y, z, yaw_raw = _extract_xyz_yaw(uav)
            yaw_ctrl = _wrap_pi(yaw_raw + yaw_offset)
            base_motion_yaw = _wrap_pi(yaw_raw + yaw_offset) if use_yaw_offset_for_motion else yaw_raw
            yaw_motion = _wrap_pi(base_motion_yaw + motion_yaw_bias)
            tx, ty, _, _ = _extract_xyz_yaw(tgt)
            ox, oy, _, _ = _extract_xyz_yaw(obj)

            if geofence is not None:
                x_min, x_max, y_min, y_max = geofence
                in_uav_bounds = (
                    (x_min + geofence_margin) <= x <= (x_max - geofence_margin)
                    and (y_min + geofence_margin) <= y <= (y_max - geofence_margin)
                )
                if not in_uav_bounds:
                    pub_cmd.publish(zero)
                    print(
                        f"[TRIP] UAV out of geofence: uav=({x:.3f},{y:.3f}) "
                        f"bounds x=[{x_min + geofence_margin:.3f},{x_max - geofence_margin:.3f}] "
                        f"y=[{y_min + geofence_margin:.3f},{y_max - geofence_margin:.3f}] -> landing"
                    )
                    pub_land.publish(Empty())
                    time.sleep(0.05)
                    pub_land.publish(Empty())
                    break

                if trip_if_target_outside:
                    in_target_bounds = (
                        (x_min + geofence_margin) <= tx <= (x_max - geofence_margin)
                        and (y_min + geofence_margin) <= ty <= (y_max - geofence_margin)
                    )
                    if not in_target_bounds:
                        pub_cmd.publish(zero)
                        print(
                            f"[TRIP] target outside geofence: tgt=({tx:.3f},{ty:.3f}) "
                            f"-> landing"
                        )
                        pub_land.publish(Empty())
                        time.sleep(0.05)
                        pub_land.publish(Empty())
                        break

            dx = tx - x
            dy = ty - y
            dist = math.hypot(dx, dy)

            if xy_hold_active:
                if dist > xy_hold_exit:
                    xy_hold_active = False
            else:
                if dist <= xy_hold_enter:
                    xy_hold_active = True

            if xy_hold_active:
                vx_w = 0.0
                vy_w = 0.0
            else:
                vx_w = _clamp(k_xy * dx, -v_xy_max, v_xy_max)
                vy_w = _clamp(k_xy * dy, -v_xy_max, v_xy_max)
                n = math.hypot(vx_w, vy_w)
                if n > v_xy_max > 1e-9:
                    s = v_xy_max / n
                    vx_w *= s
                    vy_w *= s

            # World -> body frame (x=fwd, y=left)
            vx_b = math.cos(yaw_motion) * vx_w + math.sin(yaw_motion) * vy_w
            vy_b = -math.sin(yaw_motion) * vx_w + math.cos(yaw_motion) * vy_w

            # tello_driver uses:
            #   linear.x -> roll (right +)
            #   linear.y -> pitch (forward +)
            if tello_cmd_mapping:
                cmd_x = -vy_b  # left+ becomes right-
                cmd_y = vx_b   # forward+
            else:
                cmd_x = vx_b
                cmd_y = vy_b

            if cmd_swap_xy:
                cmd_x, cmd_y = cmd_y, cmd_x
            cmd_x *= cmd_sign_x
            cmd_y *= cmd_sign_y

            vz = _clamp(k_z * (z_target - z), -v_z_max, v_z_max)

            desired_yaw = None
            yaw_err = None
            if yaw_mode == "none":
                wz = 0.0
            elif yaw_mode == "fixed":
                desired_yaw = math.radians(yaw_target_deg)
                yaw_err = _wrap_pi(desired_yaw - yaw_ctrl)
                wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
            elif yaw_mode == "hold_start":
                desired_yaw = yaw0
                yaw_err = _wrap_pi(yaw0 - yaw_ctrl)
                wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
            elif yaw_mode == "face_object_always":
                desired_yaw = math.atan2(oy - y, ox - x)
                yaw_err = _wrap_pi(desired_yaw - _wrap_pi(yaw_ctrl + camera_yaw_bias))
                wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
            else:  # face_object
                if face_active:
                    if dist > yaw_face_exit:
                        face_active = False
                else:
                    if dist <= yaw_face_enter:
                        face_active = True

                if face_active:
                    desired_yaw = math.atan2(oy - y, ox - x)
                    yaw_err = _wrap_pi(desired_yaw - _wrap_pi(yaw_ctrl + camera_yaw_bias))
                    wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
                else:
                    desired_yaw = yaw0
                    yaw_err = _wrap_pi(yaw0 - yaw_ctrl)
                    wz = _clamp(k_yaw * yaw_err, -omega_max, omega_max)
            wz *= cmd_sign_wz
            if (
                (yaw_mode == "face_object" and face_active)
                or (yaw_mode == "face_object_always")
            ) and face_hold_xy:
                # Keep some XY correction while facing object, so the UAV does
                # not drift away when yawing near the target.
                cmd_x *= face_xy_scale
                cmd_y *= face_xy_scale

            cmd = Twist()
            cmd.linear.x = float(cmd_x)
            cmd.linear.y = float(cmd_y)
            cmd.linear.z = float(vz)
            cmd.angular.z = float(wz)
            pub_cmd.publish(cmd)

            if prev_dist is not None and not xy_hold_active:
                dist_delta = dist - prev_dist
                if dist_delta > diverge_dist_eps:
                    diverge_count += 1
                    diverge_total += dist_delta
                elif dist_delta < -diverge_dist_eps:
                    diverge_count = max(0, diverge_count - 2)
                    diverge_total = max(0.0, diverge_total + dist_delta)
                else:
                    diverge_count = max(0, diverge_count - 1)
                    diverge_total = max(0.0, diverge_total - 0.5 * diverge_dist_eps)
                diverge_limit = max(1, int(rate_hz * max(0.1, diverge_hold_sec)))
                if (
                    diverge_total >= diverge_total_increase
                    and diverge_count >= diverge_limit
                    and math.hypot(cmd_x, cmd_y) > (0.35 * v_xy_max)
                ):
                    if auto_cmd_sign_flip_on_diverge and cmd_sign_flip_stage == 0:
                        old = cmd_sign_y
                        cmd_sign_y *= -1.0
                        cmd_sign_flip_stage = 1
                        print(f"[auto] divergence -> flipping cmd_sign_y {old:+.0f}->{cmd_sign_y:+.0f}")
                    elif auto_cmd_sign_flip_on_diverge and cmd_sign_flip_stage == 1:
                        old = cmd_sign_x
                        cmd_sign_x *= -1.0
                        cmd_sign_flip_stage = 2
                        print(f"[auto] divergence -> flipping cmd_sign_x {old:+.0f}->{cmd_sign_x:+.0f}")
                    elif auto_motion_yaw_flip_on_diverge and not diverge_flip_done:
                        motion_yaw_bias = _wrap_pi(motion_yaw_bias + math.pi)
                        diverge_flip_done = True
                        print(
                            "[auto] sustained divergence detected -> "
                            "flipping motion yaw bias by 180deg"
                        )
                    diverge_count = 0
                    diverge_total = 0.0
            prev_dist = dist

            if now - last_log > 1.0:
                yaw_raw_deg = math.degrees(yaw_raw)
                yaw_motion_deg = math.degrees(yaw_motion)
                yaw_ctrl_deg = math.degrees(yaw_ctrl)
                cam_yaw_deg = math.degrees(_wrap_pi(yaw_ctrl + camera_yaw_bias))
                des_deg = math.degrees(desired_yaw) if desired_yaw is not None else None
                err_deg = math.degrees(yaw_err) if yaw_err is not None else None
                yaw_note = ""
                if des_deg is not None and err_deg is not None:
                    if yaw_mode == "face_object_always":
                        yaw_state = "face_always"
                    else:
                        yaw_state = "face" if (yaw_mode == "face_object" and face_active) else "hold"
                    if yaw_mode in ("none", "fixed", "hold_start"):
                        yaw_state = yaw_mode
                    yaw_note = (
                        f" yaw_raw={yaw_raw_deg:.1f} yaw_motion={yaw_motion_deg:.1f} "
                        f"yaw_ctrl={yaw_ctrl_deg:.1f} cam_yaw={cam_yaw_deg:.1f} "
                        f"des={des_deg:.1f} err={err_deg:.1f} yaw_state={yaw_state}"
                    )
                print(
                    f"[info] uav=({x:.2f},{y:.2f},{z:.2f}) "
                    f"tgt=({tx:.2f},{ty:.2f}) obj=({ox:.2f},{oy:.2f}) "
                    f"d_xy={dist:.3f} dx={dx:.2f} dy={dy:.2f} "
                    f"cmd_x={cmd_x:.2f} cmd_y={cmd_y:.2f} vz={vz:.2f} wz={wz:.2f} "
                    f"xy_hold={'on' if xy_hold_active else 'off'} "
                    f"motion_bias_deg={math.degrees(motion_yaw_bias):.1f} "
                    f"sign_x={cmd_sign_x:+.0f} sign_y={cmd_sign_y:+.0f} "
                    f"diverge_total={diverge_total:.3f}"
                    f"{yaw_note}"
                )
                last_log = now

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
