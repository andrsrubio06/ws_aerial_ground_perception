#!/usr/bin/env python3
"""Fuse UAV/UGV detections into a world estimate using OptiTrack poses."""
import os
import time
import math
from pathlib import Path

import numpy as np
import rospy
from std_msgs.msg import Bool
from geometry_msgs.msg import PoseStamped

from common import env_default, get_param, open_csv


def parse_vec(s, n):
    vals = [float(v) for v in s.split(",")]
    if len(vals) != n:
        raise ValueError(f"expected {n} values, got {len(vals)}")
    return np.array(vals, dtype=float)


def quat_to_mat(q):
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], dtype=float)


def pose_to_mat(pose: PoseStamped):
    p = pose.pose.position
    q = pose.pose.orientation
    R = quat_to_mat((q.x, q.y, q.z, q.w))
    t = np.array([p.x, p.y, p.z], dtype=float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def transform_point(T, pt):
    p = np.array([pt[0], pt[1], pt[2], 1.0], dtype=float)
    out = T @ p
    return out[:3]


def transform_dir(R, d):
    return R @ d


def closest_point_between_rays(o1, d1, o2, d2):
    d1 = d1 / (np.linalg.norm(d1) + 1e-9)
    d2 = d2 / (np.linalg.norm(d2) + 1e-9)
    r = o1 - o2
    d1d1 = np.dot(d1, d1)
    d2d2 = np.dot(d2, d2)
    d1d2 = np.dot(d1, d2)
    d1r = np.dot(d1, r)
    d2r = np.dot(d2, r)
    denom = d1d1 * d2d2 - d1d2 * d1d2
    if abs(denom) < 1e-6:
        return None, None
    t1 = (d1d2 * d2r - d2d2 * d1r) / denom
    t2 = (d1d1 * d2r - d1d2 * d1r) / denom
    p1 = o1 + t1 * d1
    p2 = o2 + t2 * d2
    return (p1 + p2) / 2.0, np.linalg.norm(p1 - p2)


def main():
    rospy.init_node("fusion")

    uav_pose_topic = env_default("UAV_POSE_TOPIC", "/optitrack/uav/pose")
    ugv_pose_topic = env_default("UGV_POSE_TOPIC", "/optitrack/ugv/pose")
    uav_det_topic = env_default("UAV_DET_TOPIC", "/uav/detection_pose")
    ugv_det_topic = env_default("UGV_DET_TOPIC", "/ugv/detection_pose")
    out_topic = env_default("FUSION_OUT_TOPIC", "/object/pose")
    csv_path = env_default("FUSION_OUT_CSV", "test/output/fusion.csv")
    success_topic = env_default("FUSION_SUCCESS_TOPIC", "/fusion/success")
    gt_topic = env_default("FUSION_GT_POSE_TOPIC", "")

    uav_pose_topic = get_param(rospy, "~uav_pose_topic", uav_pose_topic)
    ugv_pose_topic = get_param(rospy, "~ugv_pose_topic", ugv_pose_topic)
    uav_det_topic = get_param(rospy, "~uav_det_topic", uav_det_topic)
    ugv_det_topic = get_param(rospy, "~ugv_det_topic", ugv_det_topic)
    out_topic = get_param(rospy, "~out_topic", out_topic)
    csv_path = get_param(rospy, "~out_csv", csv_path)
    success_topic = get_param(rospy, "~success_topic", success_topic)
    gt_topic = get_param(rospy, "~gt_pose_topic", gt_topic)

    unit_depth = float(env_default("DET_UNIT_DEPTH", "1.0"))
    max_age = float(env_default("FUSION_MAX_AGE", "0.5"))
    gt_thresh = float(env_default("FUSION_GT_THRESH", "0.2"))
    err_thresh = float(env_default("FUSION_ERR_THRESH", "0.2"))
    success_streak = int(env_default("FUSION_SUCCESS_STREAK", "5"))
    ugv_filter_radius = float(env_default("FUSION_UGV_FILTER_RADIUS", "0.0"))

    # Camera->body transforms (defaults identity)
    uav_t = parse_vec(env_default("UAV_T_BODY_CAM", "0,0,0"), 3)
    uav_q = parse_vec(env_default("UAV_Q_BODY_CAM", "0,0,0,1"), 4)
    ugv_t = parse_vec(env_default("UGV_T_BODY_CAM", "0,0,0"), 3)
    ugv_q = parse_vec(env_default("UGV_Q_BODY_CAM", "0,0,0,1"), 4)

    uav_T_body_cam = np.eye(4)
    uav_T_body_cam[:3, :3] = quat_to_mat(uav_q)
    uav_T_body_cam[:3, 3] = uav_t
    ugv_T_body_cam = np.eye(4)
    ugv_T_body_cam[:3, :3] = quat_to_mat(ugv_q)
    ugv_T_body_cam[:3, 3] = ugv_t

    latest = {
        "uav_pose": None,
        "ugv_pose": None,
        "uav_det": None,
        "ugv_det": None,
        "gt_pose": None,
    }

    def cb_uav_pose(msg):
        latest["uav_pose"] = msg

    def cb_ugv_pose(msg):
        latest["ugv_pose"] = msg

    def cb_uav_det(msg):
        latest["uav_det"] = msg

    def cb_ugv_det(msg):
        latest["ugv_det"] = msg

    def cb_gt_pose(msg):
        latest["gt_pose"] = msg

    pub = rospy.Publisher(out_topic, PoseStamped, queue_size=5)
    success_pub = rospy.Publisher(success_topic, Bool, queue_size=1, latch=True)
    csv_f, csv_w = open_csv(csv_path, ["t", "x", "y", "z", "method", "err"])
    streak = {"count": 0}

    def tick(event):
        now = rospy.Time.now().to_sec()
        uav_pose = latest["uav_pose"]
        ugv_pose = latest["ugv_pose"]
        uav_det = latest["uav_det"]
        ugv_det = latest["ugv_det"]
        if not (uav_pose and ugv_pose and uav_det and ugv_det):
            return
        if now - uav_det.header.stamp.to_sec() > max_age:
            return
        if now - ugv_det.header.stamp.to_sec() > max_age:
            return

        uav_T_world = pose_to_mat(uav_pose)
        ugv_T_world = pose_to_mat(ugv_pose)

        # detection points in camera frame
        uav_cam = np.array([
            uav_det.pose.position.x,
            uav_det.pose.position.y,
            uav_det.pose.position.z,
        ])
        ugv_cam = np.array([
            ugv_det.pose.position.x,
            ugv_det.pose.position.y,
            ugv_det.pose.position.z,
        ])

        uav_has_depth = abs(uav_cam[2] - unit_depth) > 1e-3
        ugv_has_depth = abs(ugv_cam[2] - unit_depth) > 1e-3

        method = ""
        err = 0.0
        world_pt = None

        if uav_has_depth:
            uav_world = transform_point(uav_T_world @ uav_T_body_cam, uav_cam)
        if ugv_has_depth:
            ugv_world = transform_point(ugv_T_world @ ugv_T_body_cam, ugv_cam)

        if uav_has_depth and ugv_has_depth:
            world_pt = (uav_world + ugv_world) / 2.0
            err = np.linalg.norm(uav_world - ugv_world)
            method = "avg_depth"
        elif uav_has_depth:
            world_pt = uav_world
            method = "uav_depth"
        elif ugv_has_depth:
            world_pt = ugv_world
            method = "ugv_depth"
        else:
            # triangulate rays
            uav_origin = uav_T_world[:3, 3]
            ugv_origin = ugv_T_world[:3, 3]
            uav_dir = uav_cam / (np.linalg.norm(uav_cam) + 1e-9)
            ugv_dir = ugv_cam / (np.linalg.norm(ugv_cam) + 1e-9)
            uav_dir = transform_dir(uav_T_world[:3, :3] @ uav_T_body_cam[:3, :3], uav_dir)
            ugv_dir = transform_dir(ugv_T_world[:3, :3] @ ugv_T_body_cam[:3, :3], ugv_dir)
            world_pt, err = closest_point_between_rays(uav_origin, uav_dir, ugv_origin, ugv_dir)
            method = "triangulated"

        if world_pt is None:
            return

        if ugv_filter_radius > 0.0:
            ugv_pos = ugv_pose.pose.position
            d_ugv = math.sqrt(
                (world_pt[0] - ugv_pos.x) ** 2 +
                (world_pt[1] - ugv_pos.y) ** 2 +
                (world_pt[2] - ugv_pos.z) ** 2
            )
            if d_ugv < ugv_filter_radius:
                return

        out = PoseStamped()
        out.header.stamp = rospy.Time.now()
        out.header.frame_id = "world"
        out.pose.position.x = float(world_pt[0])
        out.pose.position.y = float(world_pt[1])
        out.pose.position.z = float(world_pt[2])
        out.pose.orientation.w = 1.0
        pub.publish(out)
        csv_w.writerow([out.header.stamp.to_sec(), f"{world_pt[0]:.4f}", f"{world_pt[1]:.4f}", f"{world_pt[2]:.4f}", method, f"{err:.4f}"])
        csv_f.flush()

        # success criteria (prefer GT if available)
        success = False
        gt_pose = latest["gt_pose"]
        if gt_pose is not None:
            gt = gt_pose.pose.position
            gt_err = math.sqrt(
                (world_pt[0] - gt.x) ** 2 +
                (world_pt[1] - gt.y) ** 2 +
                (world_pt[2] - gt.z) ** 2
            )
            success = gt_err <= gt_thresh
        else:
            success = err <= err_thresh

        if success:
            streak["count"] += 1
        else:
            streak["count"] = 0

        success_pub.publish(Bool(streak["count"] >= success_streak))

    rospy.Subscriber(uav_pose_topic, PoseStamped, cb_uav_pose, queue_size=1)
    rospy.Subscriber(ugv_pose_topic, PoseStamped, cb_ugv_pose, queue_size=1)
    rospy.Subscriber(uav_det_topic, PoseStamped, cb_uav_det, queue_size=1)
    rospy.Subscriber(ugv_det_topic, PoseStamped, cb_ugv_det, queue_size=1)
    if gt_topic:
        rospy.Subscriber(gt_topic, PoseStamped, cb_gt_pose, queue_size=1)

    rate_hz = float(env_default("FUSION_RATE", "10"))
    rospy.Timer(rospy.Duration(1.0 / rate_hz), tick)
    rospy.loginfo("Fusion node running")
    rospy.spin()


if __name__ == "__main__":
    main()
