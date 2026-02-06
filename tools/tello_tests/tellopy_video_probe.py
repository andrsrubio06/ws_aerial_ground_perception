#!/usr/bin/env python3
"""Probe TelloPy start_video() without decoding (optional SDK stream control).

Counts raw video packets emitted by TelloPy after start_video().
"""
import argparse
import socket
import time
from tellopy._internal import tello
from tellopy._internal import logger


def _send_sdk_cmd(ip, cmd, timeout, local_ip="", local_port=0, sock=None):
    owned = False
    if sock is None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if local_ip or local_port:
            sock.bind((local_ip or "0.0.0.0", int(local_port or 0)))
        owned = True
    sock.settimeout(timeout)
    sock.sendto(cmd.encode("utf-8"), (ip, 8889))
    try:
        data, _ = sock.recvfrom(1024)
        return data.decode(errors="ignore")
    except socket.timeout:
        return None
    finally:
        if owned:
            sock.close()


def main():
    parser = argparse.ArgumentParser(description="TelloPy video probe (no decode).")
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="Total seconds when not toggling.")
    parser.add_argument("--ip", default="192.168.10.1",
                        help="Tello IP address (station mode or AP).")
    parser.add_argument("--on-seconds", type=float, default=None,
                        help="Seconds to keep video enabled (per cycle).")
    parser.add_argument("--off-seconds", type=float, default=None,
                        help="Seconds to keep video disabled (per cycle).")
    parser.add_argument("--cycles", type=int, default=1,
                        help="Number of on/off cycles when toggling.")
    parser.add_argument("--sdk-streamon", action="store_true",
                        help="Send SDK streamon at start of each ON cycle.")
    parser.add_argument("--sdk-streamoff", action="store_true",
                        help="Send SDK streamoff at start of each OFF cycle.")
    parser.add_argument("--sdk-command", action="store_true",
                        help="Send SDK 'command' before other SDK commands.")
    parser.add_argument("--sdk-timeout", type=float, default=3.0,
                        help="Timeout for SDK streamon/streamoff.")
    parser.add_argument("--sdk-bitrate", default="",
                        help="Send SDK setbitrate command before streamon (e.g. 1..5 or auto).")
    parser.add_argument("--sdk-fps", default="",
                        help="Send SDK setfps command before streamon (e.g. 5, 10, 15, 30).")
    parser.add_argument("--sdk-resolution", default="",
                        help="Send SDK setresolution command before streamon (e.g. low/high).")
    parser.add_argument("--local-ip", default="",
                        help="Bind SDK UDP socket to this local IP (e.g., hotspot IP).")
    parser.add_argument("--local-port", type=int, default=0,
                        help="Bind SDK UDP socket to this local port (0 = auto).")
    parser.add_argument("--dump", default="",
                        help="Write raw video stream to this file (optional).")
    parser.add_argument("--strip-header", action="store_true",
                        help="Strip 2-byte seq header from each packet when dumping.")
    parser.add_argument("--fix-startcode", action="store_true",
                        help="If payload starts with 0x0001, prepend 0x00 to form 0x000001.")
    parser.add_argument("--udp-out", type=int, default=0,
                        help="Optional UDP port to mirror payload for live viewing (e.g. 6039).")
    parser.add_argument("--udp-out-ip", default="127.0.0.1",
                        help="Destination IP for --udp-out (default: 127.0.0.1).")
    parser.add_argument("--skip-seconds", type=float, default=0.0,
                        help="Skip initial seconds of each ON cycle before counting/dumping.")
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
    # Ensure SDK streamon + bridge follow the actual IP passed in.
    if args.ip != "192.168.10.1":
        drone._sdk_streamon_enabled = True
        drone._bridge_enabled = True
    drone._sdk_local_ip = args.local_ip
    drone._sdk_local_port = int(args.local_port or 0)
    drone._sdk_streamon_sent = False
    drone.set_loglevel(level_map[args.loglevel])

    stats = {"count": 0, "bytes": 0}
    capture_start = {"t": None}
    dump_fh = open(args.dump, "wb") if args.dump else None
    out_sock = None
    if args.udp_out:
        out_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def on_video_data(event, sender, data, **_):
        if capture_start["t"] is not None and args.skip_seconds > 0:
            if (time.time() - capture_start["t"]) < args.skip_seconds:
                return
        stats["count"] += 1
        stats["bytes"] += len(data)
        payload = data[2:] if args.strip_header and len(data) > 2 else data
        if args.fix_startcode and payload.startswith(b"\x00\x01"):
            payload = b"\x00" + payload
        if dump_fh:
            dump_fh.write(payload)
        if out_sock:
            out_sock.sendto(payload, (args.udp_out_ip, args.udp_out))

    def set_video(enabled):
        if enabled:
            capture_start["t"] = time.time()
            drone.start_video()
        else:
            if hasattr(drone, "stop_video"):
                drone.stop_video()
            else:
                drone.video_enabled = False

    sdk_sock = None
    need_sdk = bool(args.sdk_streamon or args.sdk_streamoff or args.sdk_bitrate
                    or args.sdk_fps or args.sdk_resolution or args.sdk_command)
    if need_sdk:
        sdk_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if args.local_ip or args.local_port:
            sdk_sock.bind((args.local_ip or "0.0.0.0", int(args.local_port or 0)))
        sdk_sock.settimeout(args.sdk_timeout)

    try:
        drone.connect()
        drone.wait_for_connection(10.0)
        drone.subscribe(drone.EVENT_VIDEO_DATA, on_video_data)

        if args.on_seconds is None and args.off_seconds is None:
            # Simple mode: single ON window
            if need_sdk:
                resp = _send_sdk_cmd(args.ip, "command", args.sdk_timeout,
                                     args.local_ip, args.local_port, sdk_sock)
                print(f"sdk command: {resp}")
            if args.sdk_bitrate:
                resp = _send_sdk_cmd(args.ip, f"setbitrate {args.sdk_bitrate}",
                                     args.sdk_timeout, args.local_ip, args.local_port, sdk_sock)
                print(f"sdk setbitrate {args.sdk_bitrate}: {resp}")
            if args.sdk_fps:
                resp = _send_sdk_cmd(args.ip, f"setfps {args.sdk_fps}",
                                     args.sdk_timeout, args.local_ip, args.local_port, sdk_sock)
                print(f"sdk setfps {args.sdk_fps}: {resp}")
            if args.sdk_resolution:
                resp = _send_sdk_cmd(args.ip, f"setresolution {args.sdk_resolution}",
                                     args.sdk_timeout, args.local_ip, args.local_port, sdk_sock)
                print(f"sdk setresolution {args.sdk_resolution}: {resp}")
            if args.sdk_streamon:
                resp = _send_sdk_cmd(args.ip, "streamon", args.sdk_timeout,
                                     args.local_ip, args.local_port, sdk_sock)
                print(f"sdk streamon: {resp}")
            set_video(True)
            start = time.time()
            while (time.time() - start) < args.seconds:
                time.sleep(0.1)
        else:
            on_s = args.on_seconds if args.on_seconds is not None else args.seconds
            off_s = args.off_seconds if args.off_seconds is not None else 0.0
            for idx in range(args.cycles):
                if need_sdk:
                    resp = _send_sdk_cmd(args.ip, "command", args.sdk_timeout,
                                         args.local_ip, args.local_port, sdk_sock)
                    print(f"[cycle {idx+1}] sdk command: {resp}")
                if args.sdk_bitrate:
                    resp = _send_sdk_cmd(args.ip, f"setbitrate {args.sdk_bitrate}",
                                         args.sdk_timeout, args.local_ip, args.local_port, sdk_sock)
                    print(f"[cycle {idx+1}] sdk setbitrate {args.sdk_bitrate}: {resp}")
                if args.sdk_fps:
                    resp = _send_sdk_cmd(args.ip, f"setfps {args.sdk_fps}",
                                         args.sdk_timeout, args.local_ip, args.local_port, sdk_sock)
                    print(f"[cycle {idx+1}] sdk setfps {args.sdk_fps}: {resp}")
                if args.sdk_resolution:
                    resp = _send_sdk_cmd(args.ip, f"setresolution {args.sdk_resolution}",
                                         args.sdk_timeout, args.local_ip, args.local_port, sdk_sock)
                    print(f"[cycle {idx+1}] sdk setresolution {args.sdk_resolution}: {resp}")
                if args.sdk_streamon:
                    resp = _send_sdk_cmd(args.ip, "streamon", args.sdk_timeout,
                                         args.local_ip, args.local_port, sdk_sock)
                    print(f"[cycle {idx+1}] sdk streamon: {resp}")
                set_video(True)
                t0 = time.time()
                while (time.time() - t0) < on_s:
                    time.sleep(0.1)

                if off_s > 0:
                    if args.sdk_streamoff:
                        resp = _send_sdk_cmd(args.ip, "streamoff", args.sdk_timeout,
                                             args.local_ip, args.local_port, sdk_sock)
                        print(f"[cycle {idx+1}] sdk streamoff: {resp}")
                    set_video(False)
                    t1 = time.time()
                    while (time.time() - t1) < off_s:
                        time.sleep(0.1)
    finally:
        drone.quit()
        if sdk_sock:
            sdk_sock.close()
        if dump_fh:
            dump_fh.flush()
            dump_fh.close()
        if out_sock:
            out_sock.close()

    if args.on_seconds is None and args.off_seconds is None:
        effective = max(args.seconds - args.skip_seconds, 0.0)
        duration = max(effective, 1e-6)
    else:
        on_s = args.on_seconds or args.seconds
        effective = max(on_s - args.skip_seconds, 0.0) * args.cycles
        duration = max(effective, 1e-6)

    hz = stats["count"] / duration
    kbps = (stats["bytes"] * 8) / duration / 1000.0
    print(f"video packets: {stats['count']}  rate: {hz:.2f} Hz  bitrate: {kbps:.1f} kbps")


if __name__ == "__main__":
    main()
