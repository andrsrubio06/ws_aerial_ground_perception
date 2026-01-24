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
    # Convert numeric fields (support both yolov7 and yolov8 CSV formats)
    def f(row, key):
        if key not in row or row[key] == "":
            return None
        return float(row[key])

    out = []
    for row in rows:
        out.append({
            "frame": int(row["frame"]),
            "t_ms": float(row["t_ms"]),
            "pre_ms": f(row, "pre_ms"),
            "infer_ms": f(row, "infer_ms"),
            "nms_ms": f(row, "nms_ms"),
            "post_ms": f(row, "post_ms"),
            "latency_ms": f(row, "latency_ms"),
            "fps_inst": f(row, "fps_inst"),
            "fps_avg": f(row, "fps_avg"),
            "det_count": f(row, "det_count"),
            "det_mean_conf": f(row, "det_mean_conf"),
            "match_ratio": f(row, "match_ratio"),
            "cpu_pct": f(row, "cpu_pct"),
        })
    return out

def pct(vals, p):
    if not vals:
        return 0.0
    vals = sorted(vals)
    k = int(round((p / 100.0) * (len(vals) - 1)))
    return vals[k]

def summarize(rows):
    lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    fps = [r["fps_inst"] for r in rows if r["fps_inst"] is not None]
    pre = [r["pre_ms"] for r in rows if r["pre_ms"] is not None]
    inf = [r["infer_ms"] for r in rows if r["infer_ms"] is not None]
    post = [r["post_ms"] for r in rows if r["post_ms"] is not None]
    nms = [r["nms_ms"] for r in rows if r["nms_ms"] is not None]
    post_or_nms = post if post else nms
    det = [r["det_count"] for r in rows if r["det_count"] is not None]
    conf = [r["det_mean_conf"] for r in rows if r["det_mean_conf"] is not None]
    match = [r["match_ratio"] for r in rows if r["match_ratio"] is not None]
    cpu = [r["cpu_pct"] for r in rows if r["cpu_pct"] is not None]
    fps_avg = rows[-1]["fps_avg"]
    if fps_avg is None and fps:
        fps_avg = stats.mean(fps)

    return {
        "frames": len(rows),
        "fps_avg": fps_avg,
        "fps_mean": stats.mean(fps) if fps else None,
        "lat_ms_mean": stats.mean(lat) if lat else None,
        "lat_ms_p50": pct(lat, 50) if lat else None,
        "lat_ms_p90": pct(lat, 90) if lat else None,
        "lat_ms_p95": pct(lat, 95) if lat else None,
        "lat_ms_p99": pct(lat, 99) if lat else None,
        "pre_ms_mean": stats.mean(pre) if pre else None,
        "infer_ms_mean": stats.mean(inf) if inf else None,
        "post_ms_mean": stats.mean(post_or_nms) if post_or_nms else None,
        "det_mean": stats.mean(det) if det else None,
        "conf_mean": stats.mean(conf) if conf else None,
        "match_mean": stats.mean(match) if match else None,
        "cpu_mean": stats.mean(cpu) if cpu else None,
    }

def print_summary(name, s):
    def fmt(v):
        return "n/a" if v is None else f"{v:.2f}"

    print(f"=== {name} ===")
    print(f"frames: {s['frames']}")
    print(f"fps_avg (from csv): {fmt(s['fps_avg'])}")
    print(f"fps_mean: {fmt(s['fps_mean'])}")
    print(f"latency_ms mean: {fmt(s['lat_ms_mean'])}")
    print(f"latency_ms p50/p90/p95/p99: {fmt(s['lat_ms_p50'])} / {fmt(s['lat_ms_p90'])} / {fmt(s['lat_ms_p95'])} / {fmt(s['lat_ms_p99'])}")
    print(f"pre_ms mean: {fmt(s['pre_ms_mean'])}")
    print(f"infer_ms mean: {fmt(s['infer_ms_mean'])}")
    print(f"post_ms mean: {fmt(s['post_ms_mean'])}")
    print(f"det_count mean: {fmt(s['det_mean'])}")
    print(f"det_mean_conf: {fmt(s['conf_mean'])}")
    print(f"match_ratio mean: {fmt(s['match_mean'])}")
    print(f"cpu_pct mean: {fmt(s['cpu_mean'])}")
    print()

def model_name_from_file(name: str):
    n = name.lower()
    if "yolov7" in n:
        return "yolov7"
    if "yolov8" in n:
        return "yolov8"
    return name

def print_table(rows):
    # rows: list of (name, summary)
    headers = [
        "model",
        "fps_mean",
        "lat_p50_ms",
        "lat_p95_ms",
        "cpu_pct",
        "det_count",
        "det_conf",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for name, s in rows:
        def fmt(v):
            return "n/a" if v is None else f"{v:.2f}"
        print(
            "| "
            + " | ".join(
                [
                    model_name_from_file(name),
                    fmt(s["fps_mean"]),
                    fmt(s["lat_ms_p50"]),
                    fmt(s["lat_ms_p95"]),
                    fmt(s["cpu_mean"]),
                    fmt(s["det_mean"]),
                    fmt(s["conf_mean"]),
                ]
            )
            + " |"
        )
    print()

def maybe_plot(rows, out_path: Path, title: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print(f"[warn] matplotlib no disponible; omitiendo plot: {out_path}")
        print("       instala python3-matplotlib o usa un venv con matplotlib")
        return

    frames = [r["frame"] for r in rows]
    def series(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return vals if len(vals) == len(frames) else None

    lat = series("latency_ms")
    fps = series("fps_inst")
    det = series("det_count")
    match = series("match_ratio")
    cpu = series("cpu_pct")
    conf = series("det_mean_conf")

    labels = [
        ("latency (ms)", lat),
        ("fps_inst", fps),
        ("det_count", det),
        ("match_ratio", match),
        ("cpu_pct", cpu),
        ("det_mean_conf", conf),
    ]
    labels = [(name, data) for name, data in labels if data is not None]
    rows_n = max(2, len(labels))
    fig, ax = plt.subplots(rows_n, 1, figsize=(10, 3 * rows_n), sharex=True)
    if rows_n == 1:
        ax = [ax]
    for idx, (name, data) in enumerate(labels):
        ax[idx].plot(frames, data, linewidth=1)
        ax[idx].set_ylabel(name)
    ax[-1].set_xlabel("frame")
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def maybe_plot_compare(rows_a, label_a, rows_b, label_b, out_path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print(f"[warn] matplotlib no disponible; omitiendo plot: {out_path}")
        print("       instala python3-matplotlib o usa un venv con matplotlib")
        return

    def series(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        return vals if vals else None

    metrics = [
        ("latency (ms)", "latency_ms", "ms"),
        ("fps_inst", "fps_inst", "fps"),
        ("det_count", "det_count", "count"),
        ("match_ratio", "match_ratio", ""),
        ("cpu_pct", "cpu_pct", "%"),
        ("det_mean_conf", "det_mean_conf", ""),
    ]

    series_a = {}
    series_b = {}
    for label, key, _ in metrics:
        series_a[label] = series(rows_a, key)
        series_b[label] = series(rows_b, key)

    usable = []
    for label, key, unit in metrics:
        a = series_a[label]
        b = series_b[label]
        if a and b:
            n = min(len(a), len(b))
            usable.append((label, unit, a[:n], b[:n], n))

    if not usable:
        print(f"[warn] no comparable metrics for: {label_a}, {label_b}")
        return

    def avg(vals):
        return stats.mean(vals) if vals else 0.0

    rows_n = len(usable)
    fig, ax = plt.subplots(rows_n, 1, figsize=(10, 3 * rows_n), sharex=True)
    if rows_n == 1:
        ax = [ax]
    for i, (label, unit, a, b, n) in enumerate(usable):
        x = list(range(n))
        ax[i].plot(x, a, linewidth=1, label=f"{label_a} (mean {avg(a):.2f}{unit})")
        ax[i].plot(x, b, linewidth=1, label=f"{label_b} (mean {avg(b):.2f}{unit})")
        ax[i].set_ylabel(label)
        ax[i].legend()
    ax[-1].set_xlabel("frame")

    fig.suptitle("YOLOv7 vs YOLOv8 (CPU) - comparative metrics")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def plot_summary_bars(summaries, out_path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print(f"[warn] matplotlib no disponible; omitiendo plot: {out_path}")
        print("       instala python3-matplotlib o usa un venv con matplotlib")
        return

    models = [model_name_from_file(name) for name, _ in summaries]
    metrics = [
        ("fps_mean", "FPS (mean)", True),
        ("lat_ms_p95", "Latency p95 (ms)", False),
        ("cpu_mean", "CPU % (mean)", False),
        ("det_mean", "Detections (mean)", True),
        ("conf_mean", "Conf. (mean)", True),
        ("post_ms_mean", "Post/NMS (ms)", False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for ax, (key, label, higher_better) in zip(axes, metrics):
        vals = []
        for _, s in summaries:
            v = s.get(key, None)
            vals.append(0.0 if v is None else v)
        x = list(range(len(models)))
        ax.bar(x, vals, color=["#4C72B0", "#55A868", "#C44E52"][: len(models)])
        ax.set_title(label)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15)
        if not higher_better:
            ax.invert_yaxis()
    fig.suptitle("YOLO CPU summary (higher is better unless axis inverted)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="One or more CSV files")
    ap.add_argument("--plot-dir", default="plots", help="Output dir for plots (relative to this script)")
    ap.add_argument("--compare-out", default="plots/compare_yolo7_vs_yolo8.png", help="Output PNG for compare plot")
    ap.add_argument("--summary-out", default="plots/summary_bars.png", help="Output PNG for summary bars")
    args = ap.parse_args()

    rows_by_name = []
    summaries = []
    for p in args.csv:
        path = Path(p)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        rows = read_rows(path)
        s = summarize(rows)
        rows_by_name.append((path.name, rows))
        summaries.append((path.name, s))
        plot_dir = Path(args.plot_dir)
        if not plot_dir.is_absolute():
            plot_dir = Path(__file__).resolve().parent / plot_dir
        out_png = plot_dir / f"{path.stem}.png"
        maybe_plot(rows, out_png, path.name)

    if len(rows_by_name) >= 2:
        (name_a, rows_a), (name_b, rows_b) = rows_by_name[0], rows_by_name[1]
        out_png = Path(args.compare_out)
        if not out_png.is_absolute():
            out_png = Path(__file__).resolve().parent / out_png
        maybe_plot_compare(rows_a, name_a, rows_b, name_b, out_png)

    out_summary = Path(args.summary_out)
    if not out_summary.is_absolute():
        out_summary = Path(__file__).resolve().parent / out_summary
    plot_summary_bars(summaries, out_summary)

if __name__ == "__main__":
    main()
