# ColabObj YOLO dataset (local)

This folder is meant to store the **local** dataset for the OptiTrack `ColabObj`
target. The big files (images/labels/videos) are ignored by git.

## 1) Put your video somewhere (ignored by git)

Example:
- `tools/yolo_cpu/videos/colab_obj.mp4`

## 2) Extract frames + create dataset skeleton

From repo root:

```bash
python3 tools/yolo_cpu/video_to_yolo_dataset.py \
  --video tools/yolo_cpu/videos/colab_obj.mp4 \
  --out-dir tools/yolo_cpu/data_colab_obj \
  --fps 2 --val-ratio 0.1 \
  --class-name colab_obj \
  --force
```

This creates:
- `tools/yolo_cpu/data_colab_obj/images/{train,val}/*.jpg`
- `tools/yolo_cpu/data_colab_obj/labels/{train,val}/*.txt` (empty placeholders)
- `tools/yolo_cpu/data_colab_obj/data.yaml`

## 3) Label the frames

Use any labeling tool that can export YOLO format (one class: `colab_obj`).

## 4) Train YOLOv8n (CPU)

Example (adjust epochs/batch/imgsz):

```bash
source tools/yolo_cpu/.venv_ultra/bin/activate
yolo detect train \
  model=yolov8n.pt \
  data=tools/yolo_cpu/data_colab_obj/data.yaml \
  imgsz=640 epochs=50 batch=8 device=cpu
```

