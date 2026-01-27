#!/usr/bin/env python3
import argparse
import socket
import time

import rospy
from sensor_msgs.msg import CompressedImage


def send_sdk(cmd_sock, tello_addr, cmd, wait=True):
    cmd_sock.sendto(cmd.encode('utf-8'), tello_addr)
    if not wait:
        return None
    try:
        data, _ = cmd_sock.recvfrom(1024)
        return data
    except socket.timeout:
        return None


def main():
    parser = argparse.ArgumentParser(description='Publish Tello H264 stream to ROS from UDP 11111')
    parser.add_argument('--tello-ip', default='192.168.10.1', help='Tello IP address')
    parser.add_argument('--tello-port', type=int, default=8889, help='Tello command port')
    parser.add_argument('--local-cmd-port', type=int, default=8890, help='Local UDP port for command responses')
    parser.add_argument('--video-port', type=int, default=11111, help='Local UDP port for video stream')
    parser.add_argument('--topic', default='/tello/image_raw/h264', help='ROS topic for H264 CompressedImage')
    parser.add_argument('--no-command', action='store_true', help='Do not send command/streamon')
    parser.add_argument('--no-streamon', action='store_true', help='Do not send streamon')
    args, _ = parser.parse_known_args()

    rospy.init_node('tello_h264_pub', anonymous=True)
    pub = rospy.Publisher(args.topic, CompressedImage, queue_size=10)

    tello_addr = (args.tello_ip, args.tello_port)

    cmd_sock = None
    if not (args.no_command and args.no_streamon):
        cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cmd_sock.bind(('', args.local_cmd_port))
        cmd_sock.settimeout(1.0)

        if not args.no_command:
            resp = send_sdk(cmd_sock, tello_addr, 'command', wait=True)
            rospy.loginfo('command resp: %s', resp)
        if not args.no_streamon:
            resp = send_sdk(cmd_sock, tello_addr, 'streamon', wait=True)
            rospy.loginfo('streamon resp: %s', resp)

    if cmd_sock is not None:
        cmd_sock.close()

    vid_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # Allow binding when another process also listens on the same UDP port
    vid_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        vid_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    except AttributeError:
        pass
    vid_sock.bind(('', args.video_port))
    vid_sock.settimeout(1.0)

    # Optionally publish raw UDP chunks if frame reassembly yields nothing
    last_pub = time.time()
    raw_only = True

    # Reassemble frames from Tello H264 packets
    prev_seq_id = None
    frame_pkts = [None] * 128

    while not rospy.is_shutdown():
        try:
            data, _ = vid_sock.recvfrom(2048)
        except socket.timeout:
            continue

        if len(data) < 3:
            continue

        seq_id = data[0]
        sub_id = data[1]
        sub_last = False
        if sub_id >= 128:
            sub_id -= 128
            sub_last = True

        if prev_seq_id is None or prev_seq_id != seq_id:
            frame_pkts = [None] * 128
            prev_seq_id = seq_id

        frame_pkts[sub_id] = data[2:]

        if sub_last and all(frame_pkts[:sub_id + 1]):
            frame = b''.join(frame_pkts[:sub_id + 1])
            msg = CompressedImage()
            msg.header.stamp = rospy.Time.now()
            msg.format = 'h264'
            msg.data = frame
            pub.publish(msg)
            last_pub = time.time()
            raw_only = False

        # If reassembly never completes, fall back to publishing raw chunks
        if raw_only and (time.time() - last_pub) > 1.0:
            msg = CompressedImage()
            msg.header.stamp = rospy.Time.now()
            msg.format = 'h264'
            msg.data = data
            pub.publish(msg)


if __name__ == '__main__':
    main()
