# tools/ros_lab

Quick ROS lab scripts I use to test the plumbing (OptiTrack + Turtlebot + Tello).

They help me:
- find pose topics fast,
- capture 4 corner points to define a workspace rectangle,
- log distances between rigid bodies (CSV).

Generated outputs should go to `tools/ros_lab/out/` (gitignored).

Run these commands from:

```bash
cd ~/ws_aerial_ground_perception
```

## Setup (every terminal)

```bash
source /opt/ros/noetic/setup.bash
source ~/ws_aerial_ground_perception/devel/setup.bash
```

## Typical workflow (OptiTrack via NatNet)

1) `roscore` on the laptop:

```bash
roscore
```

2) OptiTrack/NatNet (on the laptop):

```bash
roslaunch natnet_ros_cpp natnet_ros.launch \
  serverIP:=<MOTIVE_PC_IP> \
  clientIP:=<THIS_PC_IP_ON_MOTIVE_NETWORK> \
  serverType:=multicast
```

3) List pose topics:

```bash
python3 tools/ros_lab/list_pose_topics.py --filter natnet_ros
```

4) Capture rectangle corners (example: Turtlebot barycenter):

```bash
python3 tools/ros_lab/capture_rectangle.py \
  --topic /natnet_ros/ColabTurtle/pose \
  --out tools/ros_lab/out/colab_rect.json \
  --points 4 \
  --samples 30 \
  --margin 0.20
```

5) Optional: log distance (ground-truth reference):

```bash
python3 tools/ros_lab/distance_monitor.py \
  --a /natnet_ros/ColabTurtle/pose \
  --b /natnet_ros/ColabObj/pose \
  --rate 10 \
  --out tools/ros_lab/out/dist_colabobj.csv
```

6) Safety kill-switch (geofence)

If UGV or UAV goes outside the rectangle, stop Kobuki and land Tello:

```bash
python3 tools/ros_lab/geofence_stop.py \
  --rect tools/ros_lab/out/colab_rect.json \
  --ugv-pose /natnet_ros/ColabTurtle/pose \
  --uav-pose /natnet_ros/ColabTello/pose
```

7) UGV ellipse follower (Kobuki)

Default config file:

```bash
cat tools/ros_lab/config/ugv_ellipse_default.json
```

Run with config (direction is random 50/50 each run):

```bash
python3 tools/ros_lab/ugv_ellipse_follow.py \
  --config tools/ros_lab/config/ugv_ellipse_default.json
```

If the rigid body yaw is flipped (robot drives wrong direction), try:

```bash
python3 tools/ros_lab/ugv_ellipse_follow.py \
  --config tools/ros_lab/config/ugv_ellipse_default.json \
  --yaw-offset-deg 180
```

8) UAV ellipse follower (Tello via `/tello/cmd_vel`)

Default config file:

```bash
cat tools/ros_lab/config/uav_ellipse_default.json
```

Run with config:

```bash
python3 tools/ros_lab/uav_ellipse_follow.py \
  --config tools/ros_lab/config/uav_ellipse_default.json
```

Emergency stop from another terminal:

```bash
rostopic pub -1 /ros_lab/uav_ellipse_stop std_msgs/Bool "data: true"
```

Hard stop fallback:

```bash
rostopic pub -1 /tello/land std_msgs/Empty "{}"
pkill -f uav_ellipse_follow.py
```

If the rigid body forward axis is not aligned with drone forward, calibrate the command map first:

```bash
python3 tools/ros_lab/calibrate_uav_cmd_map.py \
  --config tools/ros_lab/config/uav_ellipse_default.json \
  --auto-takeoff \
  --repeats 2 --max-attempts 3 \
  --write-config tools/ros_lab/config/uav_ellipse_default.json
```

This writes calibrated values for:
- `cmd_swap_xy`
- `cmd_sign_x`
- `cmd_sign_y`
- `yaw_offset_deg`

If translation is correct but camera is not centered on object, tune `camera_yaw_bias_deg` manually in:

- `tools/ros_lab/config/uav_ellipse_default.json`

Quick iteration pattern:

```bash
python3 tools/ros_lab/uav_ellipse_follow.py \
  --config tools/ros_lab/config/uav_ellipse_default.json \
  --yaw-mode face_center
```

Then adjust:
- object appears to the left -> decrease `camera_yaw_bias_deg`
- object appears to the right -> increase `camera_yaw_bias_deg`

Default config publishes takeoff automatically (`/tello/takeoff`) and waits 3s.

Common override example (change altitude each run):

```bash
python3 tools/ros_lab/uav_ellipse_follow.py \
  --config tools/ros_lab/config/uav_ellipse_default.json \
  --z-target 1.50
```

If camera does not stay centered, prioritize yaw before translation:

```bash
python3 tools/ros_lab/uav_ellipse_follow.py \
  --config tools/ros_lab/config/uav_ellipse_default.json \
  --yaw-priority-deg 25 \
  --xy-min-scale-when-yaw 0.0
```

Dry-run without takeoff:

```bash
python3 tools/ros_lab/uav_ellipse_follow.py \
  --config tools/ros_lab/config/uav_ellipse_default.json \
  --no-auto-takeoff
```

## Calibration test: hover at Turtlebot, face object

This is a simple sanity check using OptiTrack poses:
- UAV moves to the Turtlebot XY position and holds.
- UAV yaw faces the object pose.

Default config:

```bash
cat tools/ros_lab/config/uav_hover_face_object_default.json
```

Run:

```bash
python3 tools/ros_lab/uav_hover_face_object.py \
  --config tools/ros_lab/config/uav_hover_face_object_default.json
```

Emergency stop:

```bash
rostopic pub -1 /ros_lab/uav_hover_stop std_msgs/Bool "data: true"
```

## Notes

- These scripts do not assume fixed topic names: you pass them via CLI.
- If you use VRPN instead of NatNet, `list_pose_topics.py` still works (PoseStamped/Odometry).
