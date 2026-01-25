#!/usr/bin/env python3
"""UGV viewpoint controller (orbit) using OptiTrack + fused object pose.

Goal: move around the object to collect multiple viewpoints (not go-to-goal).
Publishes Twist to the UGV cmd_vel topic.
"""
import math
import rospy
from geometry_msgs.msg import PoseStamped, Twist

from common import env_default, get_param


def yaw_from_quat(qx, qy, qz, qw):
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def rot2d(x, y, ang):
    c, s = math.cos(ang), math.sin(ang)
    return c * x - s * y, s * x + c * y


def clamp(x, m):
    return max(-m, min(m, x))


class UGVOrbit:
    def __init__(self):
        self.robot_pose_topic = env_default("UGV_ROBOT_POSE_TOPIC", "/optitrack/ugv/pose")
        self.obj_pose_topic = env_default("UGV_GOAL_POSE_TOPIC", "/object/pose")
        self.vel_topic = env_default("UGV_CMD_VEL_TOPIC", "/kobuki_node_KobukiNodelet/commands/velocity")

        self.robot_pose_topic = get_param(rospy, "~robot_pose_topic", self.robot_pose_topic)
        self.obj_pose_topic = get_param(rospy, "~object_pose_topic", self.obj_pose_topic)
        self.vel_topic = get_param(rospy, "~vel_topic", self.vel_topic)

        # Plane and offsets
        self.plane = get_param(rospy, "~plane", "xy").lower()  # xy or xz
        self.flip_x = bool(get_param(rospy, "~flip_x", False))
        self.flip_y = bool(get_param(rospy, "~flip_y", False))
        self.yaw_offset = math.radians(float(get_param(rospy, "~yaw_offset_deg", 0.0)))

        # Orbit parameters
        self.radius = float(env_default("UGV_ORBIT_RADIUS", "0.8"))
        self.orbit_speed = float(env_default("UGV_ORBIT_SPEED", "0.10"))  # m/s tangential
        self.radial_kp = float(env_default("UGV_ORBIT_RADIAL_KP", "0.6"))
        self.max_v = float(env_default("UGV_ORBIT_MAX_V", "0.20"))
        self.max_w = float(env_default("UGV_ORBIT_MAX_W", "0.8"))
        self.yaw_kp = float(env_default("UGV_ORBIT_YAW_KP", "1.2"))
        self.orbit_dir = int(env_default("UGV_ORBIT_DIR", "1"))  # 1=CCW, -1=CW
        self.face_mode = env_default("UGV_ORBIT_FACE", "object")  # object|tangent

        # Search behavior if object missing
        self.search_mode = env_default("UGV_SEARCH_MODE", "spin")  # spin|idle
        self.search_w = float(env_default("UGV_SEARCH_W", "0.4"))

        # Timing
        self.stale_s = float(env_default("UGV_STALE_S", "0.5"))
        self.rate_hz = float(env_default("UGV_RATE", "20"))

        self.robot_pose = None
        self.obj_pose = None
        self.t_robot = 0.0
        self.t_obj = 0.0

        self.pub = rospy.Publisher(self.vel_topic, Twist, queue_size=10)
        rospy.Subscriber(self.robot_pose_topic, PoseStamped, self.cb_robot, queue_size=1)
        rospy.Subscriber(self.obj_pose_topic, PoseStamped, self.cb_obj, queue_size=1)

        rospy.loginfo("UGV orbit: robot=%s obj=%s -> %s", self.robot_pose_topic, self.obj_pose_topic, self.vel_topic)

    def proj_plane(self, pos):
        if self.plane == "xy":
            x, y = pos.x, pos.y
        else:
            x, y = pos.x, pos.z
        if self.flip_x:
            x = -x
        if self.flip_y:
            y = -y
        return x, y

    def cb_robot(self, msg: PoseStamped):
        self.robot_pose = msg
        self.t_robot = rospy.get_time()

    def cb_obj(self, msg: PoseStamped):
        self.obj_pose = msg
        self.t_obj = rospy.get_time()

    def run(self):
        r = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            now = rospy.get_time()
            if not self.robot_pose or (now - self.t_robot) > self.stale_s:
                self.pub.publish(Twist())
                r.sleep()
                continue

            if not self.obj_pose or (now - self.t_obj) > self.stale_s:
                if self.search_mode == "spin":
                    cmd = Twist()
                    cmd.angular.z = clamp(self.search_w, self.max_w)
                    self.pub.publish(cmd)
                else:
                    self.pub.publish(Twist())
                r.sleep()
                continue

            rx, ry = self.proj_plane(self.robot_pose.pose.position)
            ox, oy = self.proj_plane(self.obj_pose.pose.position)

            dx = rx - ox
            dy = ry - oy
            d = math.hypot(dx, dy)
            if d < 1e-3:
                self.pub.publish(Twist())
                r.sleep()
                continue

            r_hat_x = dx / d
            r_hat_y = dy / d
            t_hat_x = -r_hat_y * self.orbit_dir
            t_hat_y = r_hat_x * self.orbit_dir

            # radial correction (keep radius)
            v_rad = -self.radial_kp * (d - self.radius)
            vx_w = v_rad * r_hat_x + self.orbit_speed * t_hat_x
            vy_w = v_rad * r_hat_y + self.orbit_speed * t_hat_y

            # yaw and heading
            q = self.robot_pose.pose.orientation
            yaw = yaw_from_quat(q.x, q.y, q.z, q.w) + self.yaw_offset

            if self.face_mode == "tangent":
                desired = math.atan2(t_hat_y, t_hat_x)
            else:
                desired = math.atan2(-r_hat_y, -r_hat_x)  # face object
            yaw_err = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
            w = clamp(self.yaw_kp * yaw_err, self.max_w)

            # forward speed only (diff-drive)
            v_des = math.hypot(vx_w, vy_w)
            align = max(0.0, math.cos(yaw_err))
            v = clamp(v_des * align, self.max_v)

            cmd = Twist()
            cmd.linear.x = v
            cmd.angular.z = w
            self.pub.publish(cmd)
            r.sleep()


def main():
    rospy.init_node("ugv_viewpoint_orbit")
    node = UGVOrbit()
    node.run()


if __name__ == "__main__":
    main()
