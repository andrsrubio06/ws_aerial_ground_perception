#!/usr/bin/env python3
"""UGV detector: YOLO -> PoseStamped (camera frame) + CSV."""
import os
import time

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped

from common import (
    env_default,
    get_param,
    parse_class_names,
    open_csv,
    depth_at,
    depth_to_meters,
    bbox_center,
    camera_xyz,
)


def main():
    rospy.init_node("ugv_detect")

    rgb_topic = env_default("UGV_RGB_TOPIC", "/rgb/image")
    depth_topic = env_default("UGV_DEPTH_TOPIC", "/depth/image")
    cam_info_topic = env_default("UGV_CAMERA_INFO", "/rgb/camera_info")
    out_topic = env_default("UGV_OUT_TOPIC", "/ugv/detection_pose")
    csv_path = env_default("UGV_OUT_CSV", "test/output/ugv_detect.csv")
    weights = env_default("UGV_WEIGHTS", "tools/yolo_cpu/runs/detect/train/weights/best.pt")
    conf = float(env_default("UGV_CONF", "0.3"))
    imgsz = int(env_default("UGV_IMGSZ", "320"))
    stride = int(env_default("UGV_STRIDE", "2"))
    class_names = parse_class_names(env_default("UGV_CLASSES", "cup"))
    exclude_names = parse_class_names(env_default("UGV_EXCLUDE_CLASSES", ""))
    unit_depth = float(env_default("UGV_UNIT_DEPTH", "1.0"))
    camera_frame = env_default("UGV_CAMERA_FRAME", "")

    rgb_topic = get_param(rospy, "~rgb_topic", rgb_topic)
    depth_topic = get_param(rospy, "~depth_topic", depth_topic)
    cam_info_topic = get_param(rospy, "~camera_info", cam_info_topic)
    out_topic = get_param(rospy, "~out_topic", out_topic)
    csv_path = get_param(rospy, "~out_csv", csv_path)
    weights = get_param(rospy, "~weights", weights)
    conf = float(get_param(rospy, "~conf", conf))
    imgsz = int(get_param(rospy, "~imgsz", imgsz))
    stride = int(get_param(rospy, "~stride", stride))

    from ultralytics import YOLO
    model = YOLO(weights)

    bridge = CvBridge()
    depth_img = None
    depth_encoding = None
    fx = fy = cx = cy = None

    pub = rospy.Publisher(out_topic, PoseStamped, queue_size=5)
    csv_f, csv_w = open_csv(csv_path, [
        "t", "u", "v", "conf", "cls", "x", "y", "z", "frame_id"
    ])

    def caminfo_cb(msg: CameraInfo):
        nonlocal fx, fy, cx, cy
        fx = msg.K[0]
        fy = msg.K[4]
        cx = msg.K[2]
        cy = msg.K[5]

    def depth_cb(msg: Image):
        nonlocal depth_img, depth_encoding
        depth_encoding = msg.encoding
        depth_img = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")

    frame_count = 0

    def rgb_cb(msg: Image):
        nonlocal frame_count
        frame_count += 1
        if frame_count % stride != 0:
            return

        frame = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        results = model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)
        if not results:
            return

        r0 = results[0]
        boxes = r0.boxes
        if boxes is None or boxes.xyxy is None:
            return

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else None
        clss = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else None

        dets = []
        for i in range(xyxy.shape[0]):
            c = int(clss[i]) if clss is not None else -1
            score = float(confs[i]) if confs is not None else 0.0
            dets.append((xyxy[i].tolist(), score, c))

        name_map = r0.names if hasattr(r0, "names") else {}
        if isinstance(name_map, list):
            name_map = {i: n for i, n in enumerate(name_map)}

        if class_names:
            include_set = {n.lower() for n in class_names}
            dets = [d for d in dets if str(name_map.get(d[2], d[2])).lower() in include_set]
        if exclude_names:
            exclude_set = {n.lower() for n in exclude_names}
            dets = [d for d in dets if str(name_map.get(d[2], d[2])).lower() not in exclude_set]
        if not dets:
            return

        dets.sort(key=lambda d: d[1], reverse=True)
        (x1, y1, x2, y2), score, c = dets[0]
        u, v = bbox_center((x1, y1, x2, y2))

        z = unit_depth
        if depth_img is not None and fx and fy:
            d = depth_at(depth_img, u, v, window=3)
            d = depth_to_meters(d, depth_encoding)
            if d is not None and d > 0:
                z = float(d)

        if fx and fy and cx is not None and cy is not None:
            x, y, z = camera_xyz(u, v, z, fx, fy, cx, cy)
        else:
            x, y = 0.0, 0.0

        pose = PoseStamped()
        pose.header = msg.header
        if camera_frame:
            pose.header.frame_id = camera_frame
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        pose.pose.orientation.w = 1.0
        pub.publish(pose)

        csv_w.writerow([
            msg.header.stamp.to_sec(), f"{u:.1f}", f"{v:.1f}", f"{score:.3f}", c,
            f"{x:.4f}", f"{y:.4f}", f"{z:.4f}", pose.header.frame_id
        ])
        csv_f.flush()

    rospy.Subscriber(cam_info_topic, CameraInfo, caminfo_cb, queue_size=1)
    rospy.Subscriber(rgb_topic, Image, rgb_cb, queue_size=1)
    if depth_topic:
        rospy.Subscriber(depth_topic, Image, depth_cb, queue_size=1)

    rospy.loginfo(f"UGV detector running: {rgb_topic} -> {out_topic}")
    rospy.spin()


if __name__ == "__main__":
    main()
