#!/usr/bin/env python3
"""List published pose-like topics (PoseStamped / Odometry).

Small helper to quickly discover OptiTrack/VRPN topics in the lab.
"""

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="List pose-like ROS topics.")
    parser.add_argument("--filter", default="", help="Substring filter (optional).")
    parser.add_argument(
        "--types",
        default="geometry_msgs/PoseStamped,nav_msgs/Odometry",
        help="Comma-separated ROS message types to include.",
    )
    args = parser.parse_args()

    try:
        import rospy
    except Exception as e:
        print(f"[err] failed to import rospy: {e}", file=sys.stderr)
        return 2

    types = {t.strip() for t in args.types.split(",") if t.strip()}

    try:
        rospy.init_node("list_pose_topics", anonymous=True, disable_signals=True)
        topics = rospy.get_published_topics()
    except Exception as e:
        print(f"[err] ROS master not reachable? {e}", file=sys.stderr)
        return 2

    rows = []
    for name, msg_type in topics:
        if types and msg_type not in types:
            continue
        if args.filter and args.filter not in name:
            continue
        rows.append((msg_type, name))

    if not rows:
        print("[warn] no matching topics found.")
        return 1

    w = max(len(t) for t, _ in rows)
    for msg_type, name in sorted(rows, key=lambda r: (r[0], r[1])):
        print(f"{msg_type:<{w}}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

