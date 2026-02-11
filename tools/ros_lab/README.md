# tools/ros_lab

Small lab scripts I use to test ROS plumbing (OptiTrack/VRPN + Turtlebot + Tello).

What I use them for:
- quickly find pose topics,
- capture 4 corner points to define a simple workspace rectangle,
- monitor distance between two rigid bodies and log a CSV.

## Setup (every terminal)

```bash
source /opt/ros/noetic/setup.bash
source ~/ws_aerial_ground_perception/devel/setup.bash
```

## 1) List pose topics (OptiTrack / VRPN)

With `roscore` and VRPN already running:

```bash
python3 tools/ros_lab/list_pose_topics.py
python3 tools/ros_lab/list_pose_topics.py --filter vrpn
```

## 2) Capture a reference rectangle (4 corners)

Physically place the Turtlebot at 4 corner positions and capture samples:

```bash
python3 tools/ros_lab/capture_rectangle.py \
  --topic /vrpn_client_node/TURTLEBOT/pose \
  --out /tmp/tb_rect.json \
  --samples 30 \
  --margin 0.20
```

This saves the raw samples + a simple axis-aligned bounding box (min/max).

## 3) Monitor distance and save CSV

```bash
python3 tools/ros_lab/distance_monitor.py \
  --a /vrpn_client_node/TURTLEBOT/pose \
  --b /vrpn_client_node/OBJECT/pose \
  --rate 10 \
  --out /tmp/dist.csv
```

## Notes

- These scripts do not assume fixed topic names: you pass them via CLI.
