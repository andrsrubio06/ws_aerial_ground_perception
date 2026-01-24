#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
import statistics as stats

def read_rows(path: Path):
    with path.open(newline='') as f:
        r = csv.DictReader(f)
        rows = list(r)
    if not rows:
        raise SystemExit(f"no rows in {path}")
    # Convert numeric fields
    out = []
    for row in rows:
        out.append({
            "frame": int(row["frame"]),
            "t_ms": float(row["t_ms"]),
            "pre_ms": float(row["pre_ms"]),
            "infer_ms": float(row["infer_ms"]),
            "nms_ms": float(row["nms_ms"]),
            "latency_ms": float(row["latency_ms"]),
            "fps_inst": float(row["fps_inst"]),
            "fps_avg": float(row["fps_avg"]),
        })
    return out

def pct(vals, p):
    if not vals:
        return 0.0
    vals = sorted(vals)
    k = int(round((p / 100.0) * (len(vals) - 1)))
    return vals[k]

def summarize(rows):
    lat = [r["latency_ms"] for r in rows]
    fps = [r["fps_inst"] for r in rows]
    pre = [r["pre_ms"] for r in rows]
    inf = [r["infer_ms"] for r in rows]
    nms = [r["nms_ms"] for r in rows]

    return {
        "frames": len(rows),
        "fps_avg": rows[-1]["fps_avg"],
        "fps_mean": stats.mean(fps),
        "lat_ms_mean": stats.mean(lat),
        "lat_ms_p50": pct(lat, 50),
        "lat_ms_p90": pct(lat, 90),
        "lat_ms_p95": pct(lat, 95),
        "lat_ms_p99": pct(lat, 99),
        "pre_ms_mean": stats.mean(pre),
        "infer_ms_mean": stats.mean(inf),
        "nms_ms_mean": stats.mean(nms),
    }

def print_summary(name, s):
    print(f"=== {name} ===")
    print(f"frames: {s['frames']}")
    print(f"fps_avg (from csv): {s['fps_avg']:.2f}")
    print(f"fps_mean: {s['fps_mean']:.2f}")
    print(f"latency_ms mean: {s['lat_ms_mean']:.2f}")
    print(f"latency_ms p50/p90/p95/p99: {s['lat_ms_p50']:.2f} / {s['lat_ms_p90']:.2f} / {s['lat_ms_p95']:.2f} / {s['lat_ms_p99']:.2f}")
    print(f"pre_ms mean: {s['pre_ms_mean']:.2f}")
    print(f"infer_ms mean: {s['infer_ms_mean']:.2f}")
    print(f"nms_ms mean: {s['nms_ms_mean']:.2f}")
    print()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="One or more CSV files")
    args = ap.parse_args()

    for p in args.csv:
        path = Path(p)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        rows = read_rows(path)
        s = summarize(rows)
        print_summary(path.name, s)

if __name__ == "__main__":
    main()
