# YOLO CPU Bench (webcam)

This folder is a self-contained place to compare YOLOv7 vs YOLOv8 on CPU.

## What is here
- `bench_yolov8.py`: runs Ultralytics YOLOv8/11 on CPU and logs FPS/latency.
- `bench_yolov7.py`: runs YOLOv7 (from `./yolov7/`) on CPU and logs FPS/latency.
- `weights/`: model weights (`.pt`)
- `logs/`: CSV results
- `.venv_*`: local Python environments

## Important note about "YOLOv7n"
YOLOv7 does not officially have an "n" (nano) model. The closest common model is
`yolov7-tiny.pt`. Use that as the v7 "small" baseline.

## Quick start
From `tools/yolo_cpu`:

YOLOv8 (CPU):
```
source .venv_yolo8/bin/activate
python bench_yolov8.py --source 0 --imgsz 320 --weights weights/yolov8n.pt --csv logs/yolov8_cpu.csv
```

YOLOv7 (CPU):
```
source .venv_yolo7/bin/activate
python bench_yolov7.py --source 0 --imgsz 320 --weights weights/yolov7-tiny.pt --csv logs/yolov7_cpu.csv
```

If you prefer, you can also use `.venv_ultra` for YOLOv8/11.

