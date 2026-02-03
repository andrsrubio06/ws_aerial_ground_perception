#!/usr/bin/env python3
"""Probe TelloPy start_video() without decoding (no SDK direct calls).

Counts raw video packets emitted by TelloPy after start_video().
"""
import argparse
import time
from tellopy._internal import tello
from tellopy._internal import logger


def main():
    parser = argparse.ArgumentParser(description="TelloPy video probe (no decode).")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--ip", default="192.168.10.1",
                        help="Tello IP address (station mode or AP).")
    parser.add_argument("--loglevel", default="info",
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
    drone.set_loglevel(level_map[args.loglevel])

    stats = {"count": 0, "bytes": 0}

    def on_video_data(event, sender, data, **_):
        stats["count"] += 1
        stats["bytes"] += len(data)

    try:
        drone.connect()
        drone.wait_for_connection(10.0)
        drone.start_video()
        drone.subscribe(drone.EVENT_VIDEO_DATA, on_video_data)
        start = time.time()
        while (time.time() - start) < args.seconds:
            time.sleep(0.1)
    finally:
        drone.quit()

    duration = max(args.seconds, 1e-6)
    hz = stats["count"] / duration
    kbps = (stats["bytes"] * 8) / duration / 1000.0
    print(f"video packets: {stats['count']}  rate: {hz:.2f} Hz  bitrate: {kbps:.1f} kbps")


if __name__ == "__main__":
    main()
