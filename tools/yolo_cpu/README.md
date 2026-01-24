# YOLO CPU Bench (webcam)

This folder is a self-contained place to compare YOLOv7 vs YOLOv8 on CPU.
The scripts are meant to be simple and reproducible: run, log CSV, compare.

## What is here
- `bench_yolov8.py`: runs Ultralytics YOLOv8/11 on CPU and logs FPS/latency.
- `bench_yolov7.py`: runs YOLOv7 (from `./yolov7/`) on CPU and logs FPS/latency.
- `weights/`: model weights (`.pt`)
- `logs/`: CSV results
- `.venv_*`: local Python environments

## Important note about "YOLOv7n"
YOLOv7 does not officially have an "n" (nano) model. The closest common model is
`yolov7-tiny.pt`. Use that as the v7 "small" baseline.

## How input is interpreted (important)
- If `--source` is a **number** (e.g. `0` or `1`), it is treated as a **camera index**.
- If `--source` is **text** (path or pipeline), it is treated as a **folder** or **GStreamer pipeline**.
- CSV paths are resolved **relative to this folder** (`tools/yolo_cpu`), so results always land in `logs/`.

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

If the camera opens but no frames are read, try a different index or backend:
```
python bench_yolov7.py --source 1 --backend any --imgsz 320 --weights weights/yolov7-tiny.pt --csv logs/yolov7_cpu.csv
```

## Using an image folder
Pass a folder path to `--source` and it will iterate over images.
```
python bench_yolov8.py --source datasets/office_images --imgsz 320 --csv logs/yolov8_cpu.csv
python bench_yolov7.py --source datasets/office_images --imgsz 320 --csv logs/yolov7_cpu.csv
```
Add `--loop` if you want to repeat the folder.

## What the CSV contains
YOLOv8 CSV columns:
- `latency_ms`: total time per frame
- `fps_inst`: instantaneous FPS
- `fps_avg`: running average FPS

YOLOv7 CSV columns:
- `pre_ms`: preprocessing
- `infer_ms`: model inference
- `nms_ms`: postprocessing (NMS)
- `latency_ms`: total time per frame
- `fps_inst`, `fps_avg`

## Debugging
Add `--debug` to print capture diagnostics (backend, size, FPS) and confirm frames are written:
```
python bench_yolov7.py --source 0 --backend any --debug --imgsz 320 --weights weights/yolov7-tiny.pt --csv logs/yolov7_cpu.csv --frames 3
```

If you prefer, you can also use `.venv_ultra` for YOLOv8/11.
