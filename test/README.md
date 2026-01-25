# Test branch scripts (UAV/UGV + fusion)

These scripts are **experimental** and live only in the `test` branch.
They are meant to:

- Detect a target object from UAV and UGV RGB images (YOLOv8) and publish `PoseStamped`
- Save simple CSV logs
- Fuse UAV/UGV detections using OptiTrack poses

## 1) Configure topics and weights

Copy the example env file and edit it:

```bash
cp test/.env.example test/.env
```

If you want the scripts to read the env vars automatically:

```bash
set -a
source test/.env
set +a
```

You can also override parameters via ROS params (e.g. `~rgb_topic`).

## 2) Run the detectors

Terminal A (UAV):

```bash
source /opt/ros/noetic/setup.bash
source ~/ws_aerial_ground_perception/tools/yolo_cpu/.venv_yolo8/bin/activate
set -a; source test/.env; set +a
python3 test/scripts/uav_detect.py
```

Terminal B (UGV):

```bash
source /opt/ros/noetic/setup.bash
source ~/ws_aerial_ground_perception/tools/yolo_cpu/.venv_yolo8/bin/activate
set -a; source test/.env; set +a
python3 test/scripts/ugv_detect.py
```

Both publish `PoseStamped` to `/uav/detection_pose` and `/ugv/detection_pose` (configurable in env).

## 3) Run fusion

Terminal C (fusion):

```bash
source /opt/ros/noetic/setup.bash
set -a; source test/.env; set +a
python3 test/scripts/fusion.py
```

This outputs `/object/pose` and writes CSV to `test/output/fusion.csv`.

## Notes

- `*_T_BODY_CAM` and `*_Q_BODY_CAM` should be updated once you measure camera offsets.
- If depth is available, set `UAV_DEPTH_TOPIC` / `UGV_DEPTH_TOPIC`.
- If no depth, `DET_UNIT_DEPTH` defines the assumed distance for the ray (default 1.0 m).
