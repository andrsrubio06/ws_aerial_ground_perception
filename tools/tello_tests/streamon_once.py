#!/usr/bin/env python3
"""Send SDK `command` + `streamon` once to a Tello in station mode.

This does NOT start ROS; it just enables video streaming.
"""
import argparse
import socket
import time


def send_cmd(sock, addr, cmd, timeout):
    sock.settimeout(timeout)
    sock.sendto(cmd.encode("utf-8"), addr)
    try:
        data, _ = sock.recvfrom(1024)
        return data.decode(errors="ignore")
    except socket.timeout:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", required=True, help="Tello IP (station or AP)")
    parser.add_argument("--cmd-port", type=int, default=8889)
    parser.add_argument("--local-ip", default="", help="Optional local bind IP")
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    addr = (args.ip, args.cmd_port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if args.local_ip:
        sock.bind((args.local_ip, 0))

    for _ in range(max(args.retries, 1)):
        resp = send_cmd(sock, addr, "command", args.timeout)
        print(f"command: {resp}")
        if resp:
            break
        time.sleep(0.2)

    resp = send_cmd(sock, addr, "streamon", args.timeout)
    print(f"streamon: {resp}")
    sock.close()


if __name__ == "__main__":
    main()
