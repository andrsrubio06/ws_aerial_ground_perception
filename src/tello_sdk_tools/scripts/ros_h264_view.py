#!/usr/bin/env python3
import argparse
import os
import queue
import time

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
    if not os.environ.get('DISPLAY'):
        rospy.logwarn('DISPLAY is not set; GUI window may not open')

    def cb(msg):
        try:
            q.put_nowait(msg.data)
        except queue.Full:
            pass

    rospy.Subscriber(args.topic, CompressedImage, cb, queue_size=10)
    rospy.loginfo('listening on %s', args.topic)

    last_packet = time.time()
    pkt_count = 0
    frame_count = 0

    while not rospy.is_shutdown():
        try:
            data = q.get(timeout=1.0)
        except queue.Empty:
            if time.time() - last_packet > 2.0:
                rospy.logwarn_throttle(2.0, 'No H264 packets received yet')
            continue
        last_packet = time.time()
        pkt_count += 1
        try:
            packet = av.packet.Packet(data)
            frames = codec.decode(packet)
        except Exception:
            # Likely missing SPS/PPS or invalid packet; keep reading
            continue
        for frame in frames:
            frame_count += 1
            img = frame.to_ndarray(format='bgr24')
            cv2.imshow('Tello H264', img)
            cv2.waitKey(1)
        if pkt_count and pkt_count % 50 == 0:
            rospy.loginfo('H264 packets=%d decoded_frames=%d', pkt_count, frame_count)


if __name__ == '__main__':
    try:
        main()
    finally:
        cv2.destroyAllWindows()
