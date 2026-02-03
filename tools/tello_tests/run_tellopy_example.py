#!/usr/bin/env python3
"""Run TelloPy example/tests with an IP override (station or AP).

Usage examples:
  python3 run_tellopy_example.py --ip 10.42.0.235 --example test
  python3 run_tellopy_example.py --ip 10.42.0.235 --example keyboard_and_video
"""
import argparse
import importlib
import os
import socket
import sys
import time


def patch_tello_ip(ip):
    import tellopy  # after sys.path tweaks
    orig_init = tellopy.Tello.__init__

    def _init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.tello_addr = (ip, 8889)

    tellopy.Tello.__init__ = _init


def sdk_streamon(ip, local_ip, timeout):
    addr = (ip, 8889)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if local_ip:
        sock.bind((local_ip, 0))
    sock.settimeout(timeout)
    try:
        sock.sendto(b"command", addr)
        try:
            resp, _ = sock.recvfrom(1024)
        except socket.timeout:
            resp = None
        print(f"sdk command resp: {resp}")
        sock.sendto(b"streamon", addr)
        try:
            resp, _ = sock.recvfrom(1024)
        except socket.timeout:
            resp = None
        print(f"sdk streamon resp: {resp}")
    finally:
        sock.close()


def patch_connect_wait(wait_connect, timeout, hold_seconds, streamon, ip, local_ip, sdk_timeout):
    import tellopy
    orig_connect = tellopy.Tello.connect
    orig_quit = tellopy.Tello.quit

    def _connect(self, *args, **kwargs):
        orig_connect(self, *args, **kwargs)
        if wait_connect:
            try:
                self.wait_for_connection(timeout)
            except Exception as ex:
                print(f"connect failed: {ex}")
                raise
        if streamon:
            sdk_streamon(ip, local_ip, sdk_timeout)

    def _quit(self, *args, **kwargs):
        if hold_seconds and hold_seconds > 0:
            time.sleep(hold_seconds)
        return orig_quit(self, *args, **kwargs)

    tellopy.Tello.connect = _connect
    tellopy.Tello.quit = _quit


def resolve_module(example):
    mapping = {
        "test": ("tests.test", "test"),
        "keyboard_and_video": ("tellopy.examples.keyboard_and_video", "main"),
        "joystick_and_video": ("tellopy.examples.joystick_and_video", "main"),
        "video_effect": ("tellopy.examples.video_effect", "main"),
    }
    if example not in mapping:
        raise SystemExit(f"unknown example: {example}")
    return mapping[example]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default=os.environ.get("TELLO_IP", "192.168.10.1"))
    parser.add_argument("--example", default="test",
                        choices=["test", "keyboard_and_video", "joystick_and_video", "video_effect"])
    parser.add_argument("--connect-timeout", type=float, default=10.0)
    parser.add_argument("--hold", type=float, default=0.0,
                        help="Seconds to wait before quitting (useful for short tests).")
    parser.add_argument("--sdk-streamon", action="store_true",
                        help="Send SDK streamon after connect (station mode).")
    parser.add_argument("--local-ip", default="",
                        help="Optional local bind IP for SDK streamon.")
    parser.add_argument("--sdk-timeout", type=float, default=3.0)
    wait_group = parser.add_mutually_exclusive_group()
    wait_group.add_argument("--wait-connect", action="store_true", default=True,
                            help="Wait for connection after connect() (default).")
    wait_group.add_argument("--no-wait-connect", action="store_true",
                            help="Do not wait for connection.")
    args = parser.parse_args()

    # ensure TelloPy repo path is in sys.path
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tellopy_root = os.path.join(repo_root, "src", "tello_driver", "src", "TelloPy")
    if tellopy_root not in sys.path:
        sys.path.insert(0, tellopy_root)

    patch_tello_ip(args.ip)
    patch_connect_wait(wait_connect=not args.no_wait_connect,
                       timeout=args.connect_timeout,
                       hold_seconds=args.hold,
                       streamon=args.sdk_streamon,
                       ip=args.ip,
                       local_ip=args.local_ip,
                       sdk_timeout=args.sdk_timeout)

    module_name, entry = resolve_module(args.example)
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as ex:
        if ex.name == "pygame":
            print("Missing dependency: pygame")
            print("Install with: sudo apt install python3-pygame")
        raise
    if not hasattr(mod, entry):
        raise SystemExit(f"{module_name} has no {entry}()")
    getattr(mod, entry)()


if __name__ == "__main__":
    main()
