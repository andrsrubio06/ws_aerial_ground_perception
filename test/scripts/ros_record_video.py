#!/usr/bin/env python3
"""Record ROS image topic to video file.

Example:
  python3 test/scripts/ros_record_video.py --topic /rgb/image --out test/output/ugv_xtion.mp4 --seconds 20 --fps 30
"""
import argparse
import time
from pathlib import Path

import cv2
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="/rgb/image")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--encoding", default="bgr8")
    args = parser.parse_args()

    rospy.init_node("ros_record_video", anonymous=True)
    bridge = CvBridge()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    start = None
    frame_count = 0

    def cb(msg):
        nonlocal writer, start, frame_count
        if start is None:
            start = time.time()

        if time.time() - start > args.seconds:
            rospy.signal_shutdown("done")
            return

        frame = bridge.imgmsg_to_cv2(msg, desired_encoding=args.encoding)
        if args.width and args.height:
            frame = cv2.resize(frame, (args.width, args.height))
        h, w = frame.shape[:2]

        if writer is None:
            writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (w, h))
            if not writer.isOpened():
                rospy.logerr("Failed to open video writer: %s", out_path)
                rospy.signal_shutdown("writer failed")
                return

        writer.write(frame)
        frame_count += 1

    rospy.Subscriber(args.topic, Image, cb, queue_size=1)
    rospy.loginfo("Recording %s -> %s", args.topic, out_path)
    rospy.spin()

    if writer is not None:
        writer.release()
    rospy.loginfo("Saved %s (%d frames)", out_path, frame_count)


if __name__ == "__main__":
    main()
