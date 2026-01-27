#!/usr/bin/env python3
import argparse
import queue

import rospy
from sensor_msgs.msg import CompressedImage

import av
import cv2


def main():
    parser = argparse.ArgumentParser(description='View /tello/image_raw/h264 via PyAV decoder')
    parser.add_argument('--topic', default='/tello/image_raw/h264', help='H264 CompressedImage topic')
    args = parser.parse_args()

    rospy.init_node('tello_h264_view', anonymous=True)

    q = queue.Queue(maxsize=60)
    codec = av.CodecContext.create('h264', 'r')

    def cb(msg):
        try:
            q.put_nowait(msg.data)
        except queue.Full:
            pass

    rospy.Subscriber(args.topic, CompressedImage, cb, queue_size=10)
    rospy.loginfo('listening on %s', args.topic)

    while not rospy.is_shutdown():
        try:
            data = q.get(timeout=1.0)
        except queue.Empty:
            continue
        try:
            packet = av.packet.Packet(data)
            frames = codec.decode(packet)
        except Exception:
            # Likely missing SPS/PPS or invalid packet; keep reading
            continue
        for frame in frames:
            img = frame.to_ndarray(format='bgr24')
            cv2.imshow('Tello H264', img)
            cv2.waitKey(1)


if __name__ == '__main__':
    try:
        main()
    finally:
        cv2.destroyAllWindows()
