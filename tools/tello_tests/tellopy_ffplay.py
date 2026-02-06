#!/usr/bin/env python3
"""Launch SDK streamon + ffplay viewer (no bridge) and stop cleanly on Ctrl+C."""
import argparse
import signal
import subprocess
import sys
import time

from tellopy._internal import tello
from tellopy._internal import logger


def main():
    parser = argparse.ArgumentParser(description="Tello SDK streamon + ffplay viewer.")
    parser.add_argument("--ip", default="192.168.10.1",
                        help="Tello IP address (station or AP).")
    parser.add_argument("--local-ip", default="",
                        help="Bind SDK UDP socket to this local IP (e.g., hotspot IP).")
    parser.add_argument("--local-port", type=int, default=0,
                        help="Bind SDK UDP socket to this local port (0 = auto).")
    parser.add_argument("--video-port", type=int, default=11111,
                        help="UDP port where ffplay listens (SDK stream).")
    parser.add_argument("--ffplay", default="ffplay",
                        help="Path to ffplay binary.")
    parser.add_argument("--timeout", type=float, default=10.0,
                        help="Seconds to wait for low-level connection.")
    parser.add_argument("--loglevel", default="warn",
                        choices=["error", "warn", "info", "debug", "all"])
    args = parser.parse_args()

    level_map = {
        "error": logger.LOG_ERROR,
        "warn": logger.LOG_WARN,
        "info": logger.LOG_INFO,
        "debug": logger.LOG_DEBUG,
        "all": logger.LOG_ALL,
    }

    drone = tello.Tello()
    drone.tello_addr = (args.ip, 8889)
    drone._sdk_streamon_enabled = True
    drone._bridge_enabled = False  # ffplay listens directly on 11111
    drone._sdk_local_ip = args.local_ip
    drone._sdk_local_port = int(args.local_port or 0)
    drone._sdk_streamon_sent = False
    drone.set_loglevel(level_map[args.loglevel])

    ffplay_cmd = [
        args.ffplay,
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-f", "h264",
        f"udp://0.0.0.0:{args.video_port}",
    ]
    print("ffplay:", " ".join(ffplay_cmd))

    proc = None
    try:
        drone.connect()
        drone.wait_for_connection(args.timeout)
        drone.start_video()
        proc = subprocess.Popen(ffplay_cmd)
        while proc.poll() is None:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            drone.stop_video()
        except Exception:
            pass
        try:
            drone.quit()
        except Exception:
            pass
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()
