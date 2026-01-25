#!/usr/bin/env python3
"""Estimate camera-to-body extrinsics using depth-based detections.

Requires:
- Body pose from OptiTrack (PoseStamped)
- Object pose from OptiTrack (PoseStamped)
- Detection pose from camera (PoseStamped, camera frame, with depth)

It solves for T_body_cam (R,t) that best maps camera points to body frame.
"""
import math
import time
from pathlib import Path

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped

from common import env_default, get_param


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


def mat_to_quat(R):
    # returns (x,y,z,w)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    return (x, y, z, w)


def pose_to_mat(pose: PoseStamped):
    p = pose.pose.position
    q = pose.pose.orientation
    R = quat_to_mat((q.x, q.y, q.z, q.w))
    t = np.array([p.x, p.y, p.z], dtype=float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def estimate_rigid_transform(A, B):
    # A,B: Nx3 (A->B)
    ca = np.mean(A, axis=0)
    cb = np.mean(B, axis=0)
    AA = A - ca
    BB = B - cb
    H = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    t = cb - R @ ca
    return R, t


def main():
    rospy.init_node("calib_extrinsics_depth")

    body_pose_topic = env_default("CALIB_BODY_POSE_TOPIC", "/optitrack/ugv/pose")
    obj_pose_topic = env_default("CALIB_OBJ_POSE_TOPIC", "/optitrack/object/pose")
    det_topic = env_default("CALIB_DET_TOPIC", "/ugv/detection_pose")
    out_path = env_default("CALIB_OUT_FILE", "test/output/extrinsics_ugv.txt")

    body_pose_topic = get_param(rospy, "~body_pose_topic", body_pose_topic)
    obj_pose_topic = get_param(rospy, "~obj_pose_topic", obj_pose_topic)
    det_topic = get_param(rospy, "~det_topic", det_topic)
    out_path = get_param(rospy, "~out_file", out_path)

    max_age = float(env_default("CALIB_MAX_AGE", "0.2"))
    min_samples = int(env_default("CALIB_MIN_SAMPLES", "30"))
    min_dist = float(env_default("CALIB_MIN_DIST", "0.2"))

    latest = {"body": None, "obj": None}
    samples_cam = []
    samples_body = []

    def cb_body(msg):
        latest["body"] = msg

    def cb_obj(msg):
        latest["obj"] = msg

    def cb_det(msg):
        now = rospy.Time.now().to_sec()
        if not latest["body"] or not latest["obj"]:
            return
        if now - msg.header.stamp.to_sec() > max_age:
            return

        T_world_body = pose_to_mat(latest["body"])
        T_body_world = np.linalg.inv(T_world_body)

        p_obj_world = np.array([
            latest["obj"].pose.position.x,
            latest["obj"].pose.position.y,
            latest["obj"].pose.position.z,
            1.0,
        ])
        p_obj_body = (T_body_world @ p_obj_world)[:3]

        # skip too-close configurations
        if np.linalg.norm(p_obj_body) < min_dist:
            return

        p_cam = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
        ])

        samples_cam.append(p_cam)
        samples_body.append(p_obj_body)
        rospy.loginfo_throttle(1.0, "Samples: %d", len(samples_cam))

        if len(samples_cam) >= min_samples:
            A = np.array(samples_cam)
            B = np.array(samples_body)
            R, t = estimate_rigid_transform(A, B)
            q = mat_to_quat(R)

            # RMS error
            A2 = (R @ A.T).T + t
            rms = np.sqrt(np.mean(np.sum((A2 - B) ** 2, axis=1)))

            out = (
                f"Estimated T_BODY_CAM\n"
                f"t = [{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}]\n"
                f"q = [{q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f}]\n"
                f"RMS error = {rms:.4f} m\n"
                f"ENV:\n"
                f"UGV_T_BODY_CAM={t[0]:.4f},{t[1]:.4f},{t[2]:.4f}\n"
                f"UGV_Q_BODY_CAM={q[0]:.6f},{q[1]:.6f},{q[2]:.6f},{q[3]:.6f}\n"
            )

            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(out)
            rospy.loginfo("%s", out)
            rospy.signal_shutdown("Calibration complete")

    rospy.Subscriber(body_pose_topic, PoseStamped, cb_body, queue_size=1)
    rospy.Subscriber(obj_pose_topic, PoseStamped, cb_obj, queue_size=1)
    rospy.Subscriber(det_topic, PoseStamped, cb_det, queue_size=1)

    rospy.loginfo("Calib extrinsics: body=%s obj=%s det=%s", body_pose_topic, obj_pose_topic, det_topic)
    rospy.spin()


if __name__ == "__main__":
    main()
