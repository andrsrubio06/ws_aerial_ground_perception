#!/usr/bin/env python3
import argparse
import socket
import sys
import time


def parse_args():
    p = argparse.ArgumentParser(
        description="Capture raw UDP packets from port 6038 and optionally save to a file.")
    p.add_argument("--bind-ip", default="0.0.0.0",
                   help="Local IP/interface to bind (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=6038,
                   help="UDP port to listen on (default: 6038)")
    p.add_argument("--seconds", type=float, default=10.0,
                   help="Capture duration in seconds (default: 10)")
    p.add_argument("--out", default="",
                   help="Output file for raw data (optional)")
    p.add_argument("--strip-header", action="store_true",
                   help="Strip 2-byte sequence header (more compatible with ffplay)")
    p.add_argument("--stats-every", type=float, default=2.0,
                   help="Print stats every N seconds (default: 2)")
    return p.parse_args()


def main():
    args = parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    try:
        sock.bind((args.bind_ip, args.port))
    except OSError as exc:
        print(f"[ERROR] bind failed on {args.bind_ip}:{args.port}: {exc}", file=sys.stderr)
        print("Hint: make sure no other process (tellopy, ros node) is using port 6038.", file=sys.stderr)
        return 1

    outfile = None
    if args.out:
        outfile = open(args.out, "wb")

    start = time.time()
    last_stats = start
    pkt_count = 0
    byte_count = 0
    loss_count = 0
    prev_seq = None

    print(f"[INFO] listening on udp://{args.bind_ip}:{args.port} for {args.seconds:.1f}s")
    print(f"[INFO] strip_header={args.strip_header} out={args.out or '(none)'}")

    try:
        while True:
            now = time.time()
            if now - start >= args.seconds:
                break
            try:
                data, _addr = sock.recvfrom(4096)
            except socket.timeout:
                continue

            if len(data) < 2:
                continue

            seq = (data[0] << 8) | data[1]
            if prev_seq is not None:
                gap = (seq - prev_seq - 1) & 0xFFFF
                # Count gap as loss if it's small-ish; huge gaps are likely wrap/stream reset.
                if 0 < gap < 2000:
                    loss_count += gap
            prev_seq = seq

            payload = data[2:] if args.strip_header else data
            if outfile:
                outfile.write(payload)

            pkt_count += 1
            byte_count += len(payload)

            if now - last_stats >= args.stats_every:
                dur = now - start
                rate = pkt_count / dur if dur > 0 else 0.0
                kbps = (byte_count * 8 / 1000.0) / dur if dur > 0 else 0.0
                print(f"[INFO] pkts={pkt_count} rate={rate:.2f}Hz kbps={kbps:.1f} loss~{loss_count}")
                last_stats = now
    finally:
        if outfile:
            outfile.flush()
            outfile.close()
        sock.close()

    dur = max(time.time() - start, 1e-6)
    rate = pkt_count / dur
    kbps = (byte_count * 8 / 1000.0) / dur
    print(f"[DONE] pkts={pkt_count} rate={rate:.2f}Hz kbps={kbps:.1f} loss~{loss_count}")
    if args.out:
        print(f"[DONE] wrote {args.out}")
        if args.strip_header:
            print("[TIP] ffplay -fflags nobuffer -flags low_delay -f h264 " + args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
