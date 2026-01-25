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

## 2b) One‑command launcher

```bash
source /opt/ros/noetic/setup.bash
source ~/ws_aerial_ground_perception/tools/yolo_cpu/.venv_yolo8/bin/activate
set -a; source test/.env; set +a
python3 test/scripts/run_perception.py
```

Use env toggles to enable/disable nodes (see `PERCEPT_RUN_*` in `.env`).

## 3) Run fusion

Terminal C (fusion):

```bash
source /opt/ros/noetic/setup.bash
set -a; source test/.env; set +a
python3 test/scripts/fusion.py
```

This outputs `/object/pose` and writes CSV to `test/output/fusion.csv`.

## 3b) Multi‑view triangulation (recommended)

If the UGV moves around the object, you can estimate XYZ from multiple views
over time (even if UAV detections are sparse).

Terminal C2 (triangulation):

```bash
source /opt/ros/noetic/setup.bash
set -a; source test/.env; set +a
python3 test/scripts/multiview_triangulation.py
```

This publishes `/object/pose` and writes `test/output/triangulation.csv`.

## 3c) Calibrate camera extrinsics (depth‑based)

If you have a depth camera (Xtion) and the object has an OptiTrack rigid body,
you can estimate `UGV_T_BODY_CAM` and `UGV_Q_BODY_CAM` automatically.

Terminal C3 (calibration):

```bash
source /opt/ros/noetic/setup.bash
set -a; source test/.env; set +a
python3 test/scripts/calib_extrinsics_depth.py
```

It writes results to `test/output/extrinsics_ugv.txt`.

## 6) Record video from Xtion (ROS topic)

```bash
source /opt/ros/noetic/setup.bash
python3 test/scripts/ros_record_video.py --topic /rgb/image --out test/output/ugv_xtion.mp4 --seconds 20 --fps 30
```

## 7) Train on GPU machine

```bash
python3 test/scripts/train_yolo.py --data /path/to/data.yaml --weights yolov8n.pt --epochs 50 --imgsz 640 --device 0
```

## 4) UGV viewpoints (autonomous orbit)

Terminal D (UGV orbit):

```bash
source /opt/ros/noetic/setup.bash
set -a; source test/.env; set +a
python3 test/scripts/ugv_viewpoint_orbit.py
```

This publishes to `/kobuki_node_KobukiNodelet/commands/velocity` by default, and orbits the object\n+to collect multiple viewpoints (not go-to-goal).

## 5) UAV follow UGV (autonomous)

Terminal E (UAV follow):

```bash
source /opt/ros/noetic/setup.bash
set -a; source test/.env; set +a
python3 test/scripts/uav_follow_ugv.py
```

This publishes to `/tello/cmd_vel` by default. Change `UAV_CMD_VEL_TOPIC` if needed.

## Notes

- `*_T_BODY_CAM` and `*_Q_BODY_CAM` should be updated once you measure camera offsets.
- If depth is available, set `UAV_DEPTH_TOPIC` / `UGV_DEPTH_TOPIC`.
- If no depth, `DET_UNIT_DEPTH` defines the assumed distance for the ray (default 1.0 m).
- To avoid confusing the Turtlebot with the object, you can:
  - Filter by class with `UAV_EXCLUDE_CLASSES` / `UGV_EXCLUDE_CLASSES`
  - Or enable distance filter in fusion with `FUSION_UGV_FILTER_RADIUS` (meters).
- Auto takeoff/land:
  - Set `UAV_AUTO_TAKEOFF=true` to send `/tello/takeoff` once.
  - Set `UAV_LAND_ON_SUCCESS=true` to land on `/fusion/success`.
