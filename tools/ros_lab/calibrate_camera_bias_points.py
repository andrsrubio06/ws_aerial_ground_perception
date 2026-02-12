#!/usr/bin/env python3
"""Interactive multi-point camera yaw bias calibration.

Operator workflow:
1) Place UAV at several points in the arena.
2) At each point, manually rotate UAV so the camera points at the object.
3) Press ENTER to capture a sample.

The script estimates camera_yaw_bias_deg using circular averaging.
"""

import argparse
import json
import math
import sys
import time
from typing import Any, Dict, List, Tuple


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
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def _circular_mean(angles: List[float]) -> float:
    if not angles:
        return 0.0
    s = sum(math.sin(a) for a in angles)
    c = sum(math.cos(a) for a in angles)
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return 0.0
    return math.atan2(s, c)


def _deg(a: float) -> float:
    return math.degrees(a)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate camera_yaw_bias_deg with multiple manual samples.")
    parser.add_argument("--config", default="", help="JSON config to read defaults from")
    parser.add_argument("--uav-pose", default="", help="UAV pose topic (PoseStamped/Odometry)")
    parser.add_argument("--object-pose", default="", help="Object pose topic (PoseStamped/Odometry)")
    parser.add_argument("--samples", type=int, default=6, help="Target number of capture points")
    parser.add_argument(
        "--yaw-offset-deg",
        type=float,
        default=None,
        help="Yaw offset (deg) already used by controller. Bias is solved on top of this value.",
    )
    parser.add_argument("--write-config", default="", help="Write suggested camera_yaw_bias_deg into this config")
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if args.config:
        try:
            cfg = _load_json(args.config)
        except Exception as e:
            print(f"[err] failed to load config {args.config}: {e}", file=sys.stderr)
            return 2

    uav_pose = args.uav_pose or cfg.get("uav_pose_topic") or "/natnet_ros/ColabTello/pose"
    object_pose = args.object_pose or cfg.get("object_pose_topic") or "/natnet_ros/ColabObj/pose"
    yaw_offset_deg = float(
        args.yaw_offset_deg if args.yaw_offset_deg is not None else cfg.get("yaw_offset_deg", 0.0)
    )
    yaw_offset = math.radians(yaw_offset_deg)

    try:
        import rospy
        import rostopic
    except Exception as e:
        print(f"[err] ROS imports failed: {e}", file=sys.stderr)
        return 2

    rospy.init_node("calibrate_camera_bias_points", anonymous=True)

    def _resolve(topic: str):
        msg_cls, real_topic, _ = rostopic.get_topic_class(topic, blocking=False)
        if msg_cls is None:
            raise RuntimeError(f"cannot resolve topic class for: {topic}")
        return msg_cls, real_topic

    try:
        uav_cls, uav_topic = _resolve(uav_pose)
        obj_cls, obj_topic = _resolve(object_pose)
    except Exception as e:
        print(f"[err] {e}", file=sys.stderr)
        return 2

    latest: Dict[str, Dict[str, Any]] = {
        "uav": {"msg": None, "t": 0.0},
        "obj": {"msg": None, "t": 0.0},
    }

    def _make_cb(key: str):
        def _cb(msg: Any) -> None:
            latest[key]["msg"] = msg
            latest[key]["t"] = time.time()

        return _cb

    rospy.Subscriber(uav_topic, uav_cls, _make_cb("uav"), queue_size=1)
    rospy.Subscriber(obj_topic, obj_cls, _make_cb("obj"), queue_size=1)

    print(f"[info] uav_pose={uav_topic}")
    print(f"[info] object_pose={obj_topic}")
    print(f"[info] using yaw_offset_deg={yaw_offset_deg:.2f}")

    t0 = time.time()
    while not rospy.is_shutdown():
        if latest["uav"]["msg"] is not None and latest["obj"]["msg"] is not None:
            break
        if time.time() - t0 > 5.0:
            print("[wait] waiting for uav/object pose topics...")
            t0 = time.time()
        time.sleep(0.05)

    if latest["uav"]["msg"] is None or latest["obj"]["msg"] is None:
        print("[err] pose topics not ready", file=sys.stderr)
        return 2

    print("")
    print("=== Camera Bias Multi-Point Calibration ===")
    print("Put UAV at different positions and manually aim camera to ColabObj.")
    print("ENTER = capture sample, r = reset samples, q = finish.")
    print("")

    target_samples = max(2, int(args.samples))
    samples: List[float] = []

    try:
        while True:
            if len(samples) >= target_samples:
                print(f"[info] reached requested samples: {target_samples}")
                break

            key = input(f"[capture {len(samples)+1}/{target_samples}] ENTER/r/q: ").strip().lower()
            if key == "q":
                break
            if key == "r":
                samples.clear()
                print("[info] samples reset")
                continue
            if key != "":
                print("[warn] unknown input, use ENTER/r/q")
                continue

            umsg = latest["uav"]["msg"]
            omsg = latest["obj"]["msg"]
            ux, uy, _, yaw_raw = _extract_xyz_yaw(umsg)
            ox, oy, _, _ = _extract_xyz_yaw(omsg)

            desired_cam_yaw = math.atan2(oy - uy, ox - ux)
            yaw_ctrl = _wrap_pi(yaw_raw + yaw_offset)
            bias_sample = _wrap_pi(desired_cam_yaw - yaw_ctrl)
            samples.append(bias_sample)

            print(
                "[ok] sample "
                f"{len(samples)}: uav=({ux:.2f},{uy:.2f}) obj=({ox:.2f},{oy:.2f}) "
                f"yaw_raw={_deg(yaw_raw):.1f} desired_cam={_deg(desired_cam_yaw):.1f} "
                f"bias_sample={_deg(bias_sample):.1f} deg"
            )
    except KeyboardInterrupt:
        print("\n[info] interrupted by user")

    if len(samples) < 2:
        print("[err] not enough samples (need at least 2).", file=sys.stderr)
        return 2

    bias_mean = _circular_mean(samples)
    abs_errs = [abs(_wrap_pi(s - bias_mean)) for s in samples]
    mae = sum(abs_errs) / float(len(abs_errs))

    print("")
    print("[result]")
    print(f"  samples={len(samples)}")
    print(f"  suggested camera_yaw_bias_deg={_deg(bias_mean):.2f}")
    print(f"  fit_mae_deg={_deg(mae):.2f}")
    print(f"  equivalent yaw_offset_deg if camera_yaw_bias_deg=0 => {_deg(yaw_offset + bias_mean):.2f}")

    out_path = args.write_config or ""
    if not out_path and args.config:
        out_path = args.config
    if out_path:
        try:
            out_cfg = _load_json(out_path)
        except Exception:
            out_cfg = {}
        out_cfg["camera_yaw_bias_deg"] = round(_deg(bias_mean), 3)
        out_cfg["camera_bias_fit_mae_deg"] = round(_deg(mae), 3)
        out_cfg["camera_bias_num_samples"] = int(len(samples))
        _save_json(out_path, out_cfg)
        print(f"[info] wrote camera_yaw_bias_deg to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
