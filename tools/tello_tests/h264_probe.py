#!/usr/bin/env python3
"""Probe /tello/image_raw/h264 without decoding; optionally dump raw bytes."""
import argparse
import time
import rospy
from sensor_msgs.msg import CompressedImage

def main():
    parser = argparse.ArgumentParser(description="Probe H264 packets on a ROS topic.")
    parser.add_argument("--topic", default="/tello/image_raw/h264")
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="How long to listen before reporting.")
    parser.add_argument("--out", default="",
                        help="Optional path to dump raw H264 bytes.")
    args = parser.parse_args()

    rospy.init_node("tello_h264_probe", anonymous=True)

    stats = {"count": 0, "bytes": 0}
    start = time.time()
    out_fh = None
    if args.out:
        out_fh = open(args.out, "wb")

    def cb(msg: CompressedImage):
        stats["count"] += 1
        stats["bytes"] += len(msg.data)
        if out_fh:
            out_fh.write(msg.data)

    sub = rospy.Subscriber(args.topic, CompressedImage, cb, queue_size=100)
    rospy.loginfo("listening on %s for %.1fs", args.topic, args.seconds)

    rate = rospy.Rate(10)
    while not rospy.is_shutdown() and (time.time() - start) < args.seconds:
        rate.sleep()

    if out_fh:
        out_fh.close()

    duration = max(time.time() - start, 1e-6)
    hz = stats["count"] / duration
    kbps = (stats["bytes"] * 8) / duration / 1000.0
    rospy.loginfo("received %d msgs, %.1f Hz, %.1f kbps", stats["count"], hz, kbps)

if __name__ == "__main__":
    main()
