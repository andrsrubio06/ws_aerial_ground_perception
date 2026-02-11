#!/usr/bin/env python3
"""Low-level flight + video (SDK streamon + bridge) smoke test.

Starts TelloPy low-level connection, enables video via SDK+bridge,
then performs a small, safe flight pattern (optional) and lands.
"""
import argparse
import socket
import time
from tellopy._internal import tello
from tellopy._internal import logger


def _sleep(seconds):
    end = time.time() + seconds
    while time.time() < end:
        time.sleep(0.05)


def _pulse(cmd_fn, val, seconds):
    cmd_fn(val)
    _sleep(seconds)
    cmd_fn(0)


def main():
    parser = argparse.ArgumentParser(description="Low-level flight + video smoke test.")
    parser.add_argument("--ip", default="192.168.10.1", help="Tello IP (AP or station).")
    parser.add_argument("--local-ip", default="", help="Bind SDK UDP socket to this local IP.")
    parser.add_argument("--local-port", type=int, default=0, help="Bind SDK UDP port (0 = auto).")
    parser.add_argument("--loglevel", default="info",
                        choices=["error", "warn", "info", "debug", "all"])

    # Video settings
    parser.add_argument("--video-warmup", type=float, default=2.0,
                        help="Seconds to wait after start_video().")
    parser.add_argument("--udp-out", type=int, default=0,
                        help="Optional UDP port to mirror raw H264 (e.g. 6039).")
    parser.add_argument("--udp-out-ip", default="127.0.0.1",
                        help="Destination IP for --udp-out.")
    parser.add_argument("--strip-header", action="store_true",
                        help="Strip 2-byte seq header before UDP output.")
    parser.add_argument("--fix-startcode", action="store_true",
                        help="If payload starts with 0x0001, prepend 0x00.")

    # Flight settings
    parser.add_argument("--takeoff", action="store_true",
                        help="Perform takeoff/flight/land sequence.")
    parser.add_argument("--hover-seconds", type=float, default=2.0,
                        help="Hover time before/after movement.")
    parser.add_argument("--move-speed", type=int, default=20,
                        help="Movement speed (0-100).")
    parser.add_argument("--move-seconds", type=float, default=1.0,
                        help="Seconds per movement segment.")
    parser.add_argument("--pattern", default="yaw",
                        choices=["yaw", "square", "line", "none"],
                        help="Flight pattern to execute.")
    parser.add_argument("--yaw-speed", type=int, default=20,
                        help="Yaw speed (0-100) for pattern=yaw.")
    parser.add_argument("--yaw-seconds", type=float, default=4.0,
                        help="Seconds to yaw for pattern=yaw.")
    parser.add_argument("--yaw-deg", type=int, default=360,
                        help="SDK yaw degrees for pattern=yaw when SDK is enabled.")
    parser.add_argument("--yaw-wait", type=float, default=5.0,
                        help="Seconds to wait after SDK yaw command.")
    parser.add_argument("--takeoff-timeout", type=float, default=8.0,
                        help="Seconds to wait for takeoff to be detected.")
    parser.add_argument("--min-height", type=int, default=20,
                        help="Min height (cm) to consider takeoff successful.")
    parser.add_argument("--print-flight", action="store_true",
                        help="Print flight data (height/battery/mode).")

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
    # Enable SDK streamon + bridge in station mode.
    if args.ip != "192.168.10.1":
        drone._sdk_streamon_enabled = True
        drone._bridge_enabled = True
    drone._sdk_local_ip = args.local_ip
    drone._sdk_local_port = int(args.local_port or 0)
    drone.set_loglevel(level_map[args.loglevel])

    def _do_pattern():
        if args.pattern == "none":
            return
        if args.pattern == "yaw":
            # In station/SDK mode, use SDK yaw command for reliability.
            if getattr(drone, "_sdk_streamon_enabled", False):
                drone._sdk_send(f"cw {args.yaw_deg}")
                _sleep(args.yaw_wait)
            else:
                _pulse(drone.clockwise, args.yaw_speed, args.yaw_seconds)
            return
        if args.pattern == "line":
            _pulse(drone.forward, args.move_speed, args.move_seconds)
            _pulse(drone.backward, args.move_speed, args.move_seconds)
            return
        # square
        _pulse(drone.forward, args.move_speed, args.move_seconds)
        _pulse(drone.right, args.move_speed, args.move_seconds)
        _pulse(drone.backward, args.move_speed, args.move_seconds)
        _pulse(drone.left, args.move_speed, args.move_seconds)

    out_sock = None
    if args.udp_out:
        out_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def on_video_data(event, sender, data, **_):
        payload = data[2:] if args.strip_header and len(data) > 2 else data
        if args.fix_startcode and payload.startswith(b"\x00\x01"):
            payload = b"\x00" + payload
        if out_sock:
            out_sock.sendto(payload, (args.udp_out_ip, args.udp_out))

    last_flight = {"t": 0.0}
    flight_state = {"height": 0, "battery": 0, "fly_mode": 0, "hover": 0}

    def on_flight_data(event, sender, data, **_):
        flight_state["height"] = data.height
        flight_state["battery"] = data.battery_percentage
        flight_state["fly_mode"] = data.fly_mode
        flight_state["hover"] = data.drone_hover
        if args.print_flight and (time.time() - last_flight["t"] > 1.0):
            last_flight["t"] = time.time()
            print(f"[flight] h={data.height}cm bat={data.battery_percentage}% mode={data.fly_mode} hover={data.drone_hover}")

    try:
        drone.connect()
        drone.wait_for_connection(10.0)
        if out_sock:
            drone.subscribe(drone.EVENT_VIDEO_DATA, on_video_data)

        if args.takeoff:
            # Ensure SDK control is enabled before takeoff (station mode).
            if getattr(drone, "_sdk_streamon_enabled", False):
                drone._sdk_send("command")
                _sleep(0.3)
            drone.subscribe(drone.EVENT_FLIGHT_DATA, on_flight_data)
            drone.takeoff()
            _sleep(args.hover_seconds)
            # Wait for actual liftoff (height or hover flag).
            t0 = time.time()
            while (time.time() - t0) < args.takeoff_timeout:
                if flight_state["height"] >= args.min_height or flight_state["hover"] == 1:
                    break
                time.sleep(0.1)
            else:
                print("[warn] takeoff not detected (height/hover). Continuing cautiously.")
            # Start video only once stable.
            drone.start_video()
            _sleep(args.video_warmup)
            _do_pattern()
            _sleep(args.hover_seconds)
            if hasattr(drone, "stop_video"):
                drone.stop_video()
            _sleep(0.5)
            drone.land()
            _sleep(2.0)
        else:
            # Video-only mode.
            drone.start_video()
            _sleep(args.video_warmup)
            _do_pattern()
            _sleep(args.hover_seconds)
    finally:
        try:
            if hasattr(drone, "stop_video"):
                drone.stop_video()
        except Exception:
            pass
        drone.quit()
        if out_sock:
            out_sock.close()


if __name__ == "__main__":
    main()
