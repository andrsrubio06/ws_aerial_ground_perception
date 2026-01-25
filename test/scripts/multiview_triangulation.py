#!/usr/bin/env python3
"""Multi-view triangulation from repeated detections over time.

Accumulates rays from UAV/UGV detections + OptiTrack poses, then solves
least-squares point that best fits all rays.
"""
import math
import time
from collections import deque

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool

from common import env_default, get_param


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


def ray_point_ls(rays):
    """Least squares closest point to rays.

    Each ray: (origin, direction unit)
    """
    A = np.zeros((3, 3))
    b = np.zeros((3,))
    for o, d in rays:
        d = d / (np.linalg.norm(d) + 1e-9)
        I = np.eye(3)
        M = I - np.outer(d, d)
        A += M
        b += M @ o
    if np.linalg.cond(A) > 1e8:
        p, *_ = np.linalg.lstsq(A, b, rcond=None)
    else:
        p = np.linalg.solve(A, b)
    return p


def mean_ray_error(p, rays):
    errs = []
    for o, d in rays:
        d = d / (np.linalg.norm(d) + 1e-9)
        # distance from point to ray
        v = p - o
        proj = np.dot(v, d) * d
        perp = v - proj
        errs.append(np.linalg.norm(perp))
    return float(np.mean(errs)) if errs else 0.0


def main():
    rospy.init_node("multiview_triangulation")

    # Topics (optional)
    uav_pose_topic = env_default("TRI_UAV_POSE_TOPIC", "/optitrack/uav/pose")
    uav_det_topic = env_default("TRI_UAV_DET_TOPIC", "/uav/detection_pose")
    ugv_pose_topic = env_default("TRI_UGV_POSE_TOPIC", "/optitrack/ugv/pose")
    ugv_det_topic = env_default("TRI_UGV_DET_TOPIC", "/ugv/detection_pose")

    out_topic = env_default("TRI_OUT_TOPIC", "/object/pose")
    csv_path = env_default("TRI_OUT_CSV", "test/output/triangulation.csv")
    success_topic = env_default("TRI_SUCCESS_TOPIC", "/triangulation/success")
    gt_topic = env_default("TRI_GT_POSE_TOPIC", "")

    # override via ROS params
    uav_pose_topic = get_param(rospy, "~uav_pose_topic", uav_pose_topic)
    uav_det_topic = get_param(rospy, "~uav_det_topic", uav_det_topic)
    ugv_pose_topic = get_param(rospy, "~ugv_pose_topic", ugv_pose_topic)
    ugv_det_topic = get_param(rospy, "~ugv_det_topic", ugv_det_topic)
    out_topic = get_param(rospy, "~out_topic", out_topic)
    csv_path = get_param(rospy, "~out_csv", csv_path)
    success_topic = get_param(rospy, "~success_topic", success_topic)
    gt_topic = get_param(rospy, "~gt_pose_topic", gt_topic)

    # parameters
    max_age = float(env_default("TRI_MAX_AGE", "0.5"))
    window_s = float(env_default("TRI_WINDOW_S", "5.0"))
    min_rays = int(env_default("TRI_MIN_RAYS", "4"))
    min_sep = float(env_default("TRI_MIN_POSE_SEP", "0.1"))
    rate_hz = float(env_default("TRI_RATE", "10"))

    gt_thresh = float(env_default("TRI_GT_THRESH", "0.2"))
    err_thresh = float(env_default("TRI_ERR_THRESH", "0.2"))
    success_streak = int(env_default("TRI_SUCCESS_STREAK", "5"))

    # Camera->body transforms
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
        "gt_pose": None,
    }

    rays = deque()

    def add_ray(pose_msg, det_msg, T_body_cam, source):
        if pose_msg is None:
            return
        now = rospy.Time.now().to_sec()
        if now - det_msg.header.stamp.to_sec() > max_age:
            return

        T_world = pose_to_mat(pose_msg) @ T_body_cam
        origin = T_world[:3, 3]
        v = np.array([
            det_msg.pose.position.x,
            det_msg.pose.position.y,
            det_msg.pose.position.z,
        ], dtype=float)
        if np.linalg.norm(v) < 1e-6:
            return
        d = T_world[:3, :3] @ (v / (np.linalg.norm(v) + 1e-9))

        rays.append({
            "t": now,
            "o": origin,
            "d": d,
            "src": source,
            "pose": np.array([pose_msg.pose.position.x,
                               pose_msg.pose.position.y,
                               pose_msg.pose.position.z], dtype=float),
        })

    def cb_uav_pose(msg):
        latest["uav_pose"] = msg

    def cb_ugv_pose(msg):
        latest["ugv_pose"] = msg

    def cb_gt_pose(msg):
        latest["gt_pose"] = msg

    def cb_uav_det(msg):
        add_ray(latest["uav_pose"], msg, uav_T_body_cam, "uav")

    def cb_ugv_det(msg):
        add_ray(latest["ugv_pose"], msg, ugv_T_body_cam, "ugv")

    pub = rospy.Publisher(out_topic, PoseStamped, queue_size=5)
    success_pub = rospy.Publisher(success_topic, Bool, queue_size=1, latch=True)

    # CSV
    from pathlib import Path
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    csv_f = open(csv_path, "a")
    if csv_f.tell() == 0:
        csv_f.write("t,x,y,z,err,n_rays\n")
        csv_f.flush()

    streak = 0

    def tick(event):
        nonlocal streak
        now = rospy.Time.now().to_sec()
        # prune old
        while rays and (now - rays[0]["t"]) > window_s:
            rays.popleft()

        # enforce pose separation
        selected = []
        last_pose = None
        for r in list(rays):
            if last_pose is None or np.linalg.norm(r["pose"] - last_pose) >= min_sep:
                selected.append((r["o"], r["d"]))
                last_pose = r["pose"]

        if len(selected) < min_rays:
            return

        p = ray_point_ls(selected)
        err = mean_ray_error(p, selected)

        out = PoseStamped()
        out.header.stamp = rospy.Time.now()
        out.header.frame_id = "world"
        out.pose.position.x = float(p[0])
        out.pose.position.y = float(p[1])
        out.pose.position.z = float(p[2])
        out.pose.orientation.w = 1.0
        pub.publish(out)

        csv_f.write(f"{out.header.stamp.to_sec():.3f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{err:.4f},{len(selected)}\n")
        csv_f.flush()

        # success logic
        success = False
        gt = latest["gt_pose"]
        if gt is not None:
            g = gt.pose.position
            gt_err = math.sqrt((p[0]-g.x)**2 + (p[1]-g.y)**2 + (p[2]-g.z)**2)
            success = gt_err <= gt_thresh
        else:
            success = err <= err_thresh

        if success:
            streak += 1
        else:
            streak = 0
        success_pub.publish(Bool(streak >= success_streak))

    rospy.Subscriber(uav_pose_topic, PoseStamped, cb_uav_pose, queue_size=1)
    rospy.Subscriber(ugv_pose_topic, PoseStamped, cb_ugv_pose, queue_size=1)
    rospy.Subscriber(uav_det_topic, PoseStamped, cb_uav_det, queue_size=1)
    rospy.Subscriber(ugv_det_topic, PoseStamped, cb_ugv_det, queue_size=1)
    if gt_topic:
        rospy.Subscriber(gt_topic, PoseStamped, cb_gt_pose, queue_size=1)

    rospy.Timer(rospy.Duration(1.0 / rate_hz), tick)
    rospy.loginfo("Multiview triangulation running")
    rospy.spin()


if __name__ == "__main__":
    main()
