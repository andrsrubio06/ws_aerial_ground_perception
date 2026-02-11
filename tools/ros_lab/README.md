# tools/ros_lab

Quick ROS lab scripts I use to test the plumbing (OptiTrack + Turtlebot + Tello).

They help me:
- find pose topics fast,
- capture 4 corner points to define a workspace rectangle,
- log distances between rigid bodies (CSV).

Generated outputs should go to `tools/ros_lab/out/` (gitignored).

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

## Notes

- These scripts do not assume fixed topic names: you pass them via CLI.
- If you use VRPN instead of NatNet, `list_pose_topics.py` still works (PoseStamped/Odometry).
