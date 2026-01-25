#!/usr/bin/env python3
"""UAV follow UGV using OptiTrack poses.

Publishes cmd_vel for the Tello to hover above the UGV at a target height.
"""
import math
import rospy
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import Empty, Bool

from common import env_default, get_param


def yaw_from_quat(qx, qy, qz, qw):
    # yaw from quaternion (Z axis)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def clamp(x, m):
    return max(-m, min(m, x))


class UavFollower:
    def __init__(self):
        self.uav_pose_topic = env_default("UAV_POSE_TOPIC", "/optitrack/uav/pose")
        self.ugv_pose_topic = env_default("UGV_POSE_TOPIC", "/optitrack/ugv/pose")
        self.cmd_topic = env_default("UAV_CMD_VEL_TOPIC", "/tello/cmd_vel")
        self.takeoff_topic = env_default("UAV_TAKEOFF_TOPIC", "/tello/takeoff")
        self.land_topic = env_default("UAV_LAND_TOPIC", "/tello/land")
        self.success_topic = env_default("UAV_SUCCESS_TOPIC", "/fusion/success")

        self.uav_pose_topic = get_param(rospy, "~uav_pose_topic", self.uav_pose_topic)
        self.ugv_pose_topic = get_param(rospy, "~ugv_pose_topic", self.ugv_pose_topic)
        self.cmd_topic = get_param(rospy, "~cmd_topic", self.cmd_topic)
        self.takeoff_topic = get_param(rospy, "~takeoff_topic", self.takeoff_topic)
        self.land_topic = get_param(rospy, "~land_topic", self.land_topic)
        self.success_topic = get_param(rospy, "~success_topic", self.success_topic)

        self.height = float(env_default("UAV_FOLLOW_Z", "1.0"))
        self.kp_xy = float(env_default("UAV_FOLLOW_KP_XY", "0.6"))
        self.kp_z = float(env_default("UAV_FOLLOW_KP_Z", "0.8"))
        self.kp_yaw = float(env_default("UAV_FOLLOW_KP_YAW", "0.5"))
        self.max_vxy = float(env_default("UAV_FOLLOW_MAX_VXY", "0.4"))
        self.max_vz = float(env_default("UAV_FOLLOW_MAX_VZ", "0.3"))
        self.max_wz = float(env_default("UAV_FOLLOW_MAX_WZ", "0.5"))
        self.offset_x = float(env_default("UAV_FOLLOW_OFFSET_X", "0.0"))
        self.offset_y = float(env_default("UAV_FOLLOW_OFFSET_Y", "0.0"))
        self.enable = env_default("UAV_FOLLOW_ENABLE", "true").lower() in ("1", "true", "yes")
        self.auto_takeoff = env_default("UAV_AUTO_TAKEOFF", "false").lower() in ("1", "true", "yes")
        self.land_on_success = env_default("UAV_LAND_ON_SUCCESS", "false").lower() in ("1", "true", "yes")
        self.takeoff_delay = float(env_default("UAV_TAKEOFF_DELAY", "1.0"))
        self.max_age = float(env_default("UAV_FOLLOW_MAX_AGE", "0.5"))
        self.rate_hz = float(env_default("UAV_FOLLOW_RATE", "20"))

        self.uav_pose = None
        self.ugv_pose = None
        self.t_uav = 0.0
        self.t_ugv = 0.0
        self.success = False
        self.takeoff_sent = False
        self.land_sent = False
        self.start_time = rospy.get_time()

        self.pub = rospy.Publisher(self.cmd_topic, Twist, queue_size=5)
        self.pub_takeoff = rospy.Publisher(self.takeoff_topic, Empty, queue_size=1, latch=False)
        self.pub_land = rospy.Publisher(self.land_topic, Empty, queue_size=1, latch=False)
        rospy.Subscriber(self.uav_pose_topic, PoseStamped, self.cb_uav, queue_size=1)
        rospy.Subscriber(self.ugv_pose_topic, PoseStamped, self.cb_ugv, queue_size=1)
        rospy.Subscriber(self.success_topic, Bool, self.cb_success, queue_size=1)

        rospy.loginfo("UAV follow: uav=%s ugv=%s -> %s", self.uav_pose_topic, self.ugv_pose_topic, self.cmd_topic)

    def cb_uav(self, msg: PoseStamped):
        self.uav_pose = msg
        self.t_uav = rospy.get_time()

    def cb_ugv(self, msg: PoseStamped):
        self.ugv_pose = msg
        self.t_ugv = rospy.get_time()

    def cb_success(self, msg: Bool):
        self.success = bool(msg.data)

    def run(self):
        r = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            now = rospy.get_time()
            if self.auto_takeoff and not self.takeoff_sent:
                if (now - self.start_time) >= self.takeoff_delay:
                    self.pub_takeoff.publish(Empty())
                    self.takeoff_sent = True

            if self.land_on_success and self.success and not self.land_sent:
                self.pub_land.publish(Empty())
                self.land_sent = True
                self.enable = False

            if not self.enable:
                self.pub.publish(Twist())
                r.sleep()
                continue

            if not self.uav_pose or not self.ugv_pose:
                r.sleep()
                continue
            if (now - self.t_uav) > self.max_age or (now - self.t_ugv) > self.max_age:
                self.pub.publish(Twist())
                r.sleep()
                continue

            u = self.uav_pose.pose.position
            g = self.ugv_pose.pose.position

            # desired world position: above UGV + offsets
            dx = (g.x + self.offset_x) - u.x
            dy = (g.y + self.offset_y) - u.y
            dz = (g.z + self.height) - u.z

            vx_w = clamp(self.kp_xy * dx, self.max_vxy)
            vy_w = clamp(self.kp_xy * dy, self.max_vxy)
            vz_w = clamp(self.kp_z * dz, self.max_vz)

            q = self.uav_pose.pose.orientation
            yaw = yaw_from_quat(q.x, q.y, q.z, q.w)

            # world -> body
            cy = math.cos(yaw)
            sy = math.sin(yaw)
            vx_b = cy * vx_w + sy * vy_w
            vy_b = -sy * vx_w + cy * vy_w

            # yaw control: face UGV
            desired_yaw = math.atan2(dy, dx)
            yaw_err = (desired_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
            wz = clamp(self.kp_yaw * yaw_err, self.max_wz)

            cmd = Twist()
            cmd.linear.x = vx_b
            cmd.linear.y = vy_b
            cmd.linear.z = vz_w
            cmd.angular.z = wz
            self.pub.publish(cmd)
            r.sleep()


def main():
    rospy.init_node("uav_follow_ugv")
    node = UavFollower()
    node.run()


if __name__ == "__main__":
    main()
