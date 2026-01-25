#!/usr/bin/env python3
"""UGV navigation (potential field) using OptiTrack + fused object pose.

Publishes Twist to drive Turtlebot toward the object while avoiding an optional obstacle.
"""
import math
import rospy
from geometry_msgs.msg import PoseStamped, Twist

from common import env_default, get_param


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def forward_from_quat(qx, qy, qz, qw):
    fx = 1 - 2 * (qy * qy + qz * qz)
    fy = 2 * (qx * qy + qw * qz)
    fz = 2 * (qx * qz - qw * qy)
    return fx, fy, fz


def rot2d(x, y, ang):
    c, s = math.cos(ang), math.sin(ang)
    return c * x - s * y, s * x + c * y


class UGVPotentialField:
    def __init__(self):
        # Topics
        self.robot_pose_topic = env_default("UGV_ROBOT_POSE_TOPIC", "/optitrack/ugv/pose")
        self.goal_pose_topic = env_default("UGV_GOAL_POSE_TOPIC", "/object/pose")
        self.obs_pose_topic = env_default("UGV_OBS_POSE_TOPIC", "")
        self.vel_topic = env_default("UGV_CMD_VEL_TOPIC", "/kobuki_node_KobukiNodelet/commands/velocity")

        self.robot_pose_topic = get_param(rospy, "~robot_pose_topic", self.robot_pose_topic)
        self.goal_pose_topic = get_param(rospy, "~goal_pose_topic", self.goal_pose_topic)
        self.obs_pose_topic = get_param(rospy, "~obs_pose_topic", self.obs_pose_topic)
        self.vel_topic = get_param(rospy, "~vel_topic", self.vel_topic)

        # Plane
        self.plane = get_param(rospy, "~plane", "xy").lower()
        self.flip_x = bool(get_param(rospy, "~flip_x", False))
        self.flip_y = bool(get_param(rospy, "~flip_y", False))
        self.yaw_offset = math.radians(float(get_param(rospy, "~yaw_offset_deg", 0.0)))

        # Potential field params
        self.k_att = float(get_param(rospy, "~k_att", 1.0))
        self.k_rep = float(get_param(rospy, "~k_rep", 0.6))
        self.d0 = float(get_param(rospy, "~rep_range", 0.6))
        self.fmax = float(get_param(rospy, "~fmax", 1.5))

        # Control gains
        self.kv = float(get_param(rospy, "~kv", 0.6))
        self.kw = float(get_param(rospy, "~kw", 1.0))
        self.vmax = float(get_param(rospy, "~vmax", 0.25))
        self.wmax = float(get_param(rospy, "~wmax", 0.9))

        # Turn behavior
        self.yaw_stop = math.radians(float(get_param(rospy, "~yaw_stop_deg", 50.0)))
        self.yaw_go = math.radians(float(get_param(rospy, "~yaw_go_deg", 20.0)))
        self.w_turn = float(get_param(rospy, "~w_turn", 1.3))
        self.v_cos_p = float(get_param(rospy, "~v_cos_power", 2.0))
        self.w_min = float(get_param(rospy, "~w_min", 0.0))

        # Misc
        self.tol_pos = float(get_param(rospy, "~tol_pos", 0.05))
        self.stale_s = float(get_param(rospy, "~stale_pose_s", 0.5))
        self.rate_hz = float(get_param(rospy, "~rate", 20.0))

        # State
        self.r_px = self.r_py = 0.0
        self.fpx = 1.0
        self.fpy = 0.0
        self.t_robot = 0.0
        self.have_robot = False

        self.o_px = self.o_py = 0.0
        self.t_obs = 0.0
        self.have_obs = False

        self.g_px = self.g_py = 0.0
        self.t_goal = 0.0
        self.have_goal = False

        self.mode = "TURN"

        # IO
        self.pub = rospy.Publisher(self.vel_topic, Twist, queue_size=10)
        rospy.Subscriber(self.robot_pose_topic, PoseStamped, self.cb_robot, queue_size=1)
        if self.obs_pose_topic:
            rospy.Subscriber(self.obs_pose_topic, PoseStamped, self.cb_obs, queue_size=1)
        if self.goal_pose_topic:
            rospy.Subscriber(self.goal_pose_topic, PoseStamped, self.cb_goal, queue_size=1)

        rospy.loginfo(
            "UGV PF: robot=%s goal=%s obs=%s -> %s",
            self.robot_pose_topic,
            (self.goal_pose_topic or "<none>"),
            (self.obs_pose_topic or "<none>"),
            self.vel_topic,
        )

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
        self.r_px, self.r_py = self.proj_plane(msg.pose.position)
        fx, fy, fz = forward_from_quat(
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        )
        if self.plane == "xy":
            Fx, Fy = fx, fy
        else:
            Fx, Fy = fx, fz
        if self.flip_x:
            Fx = -Fx
        if self.flip_y:
            Fy = -Fy
        Fx, Fy = rot2d(Fx, Fy, self.yaw_offset)
        n = math.hypot(Fx, Fy) or 1.0
        self.fpx, self.fpy = Fx / n, Fy / n
        self.t_robot = rospy.get_time()
        self.have_robot = True

    def cb_obs(self, msg: PoseStamped):
        self.o_px, self.o_py = self.proj_plane(msg.pose.position)
        self.t_obs = rospy.get_time()
        self.have_obs = True

    def cb_goal(self, msg: PoseStamped):
        self.g_px, self.g_py = self.proj_plane(msg.pose.position)
        self.t_goal = rospy.get_time()
        self.have_goal = True

    @staticmethod
    def sat(x, m):
        return max(-m, min(m, x))

    def run(self):
        r = rospy.Rate(self.rate_hz)
        t0 = rospy.Time.now().to_sec()
        while not rospy.is_shutdown() and not self.have_robot and rospy.Time.now().to_sec() - t0 < 5.0:
            r.sleep()
        if not self.have_robot:
            rospy.logerr("No robot pose.")
            return

        while not rospy.is_shutdown():
            now = rospy.Time.now().to_sec()
            if (now - self.t_robot) > self.stale_s:
                rospy.logwarn_throttle(1.0, "Robot pose stale -> STOP")
                self.pub.publish(Twist())
                r.sleep()
                continue
            if not self.have_goal:
                rospy.logwarn_throttle(2.0, "No goal pose yet.")
                self.pub.publish(Twist())
                r.sleep()
                continue

            gx = self.g_px - self.r_px
            gy = self.g_py - self.r_py
            dist = math.hypot(gx, gy)
            Fatt_x = self.k_att * gx
            Fatt_y = self.k_att * gy

            Frep_x = 0.0
            Frep_y = 0.0
            if self.have_obs and (now - self.t_obs) <= 1.0:
                rx = self.r_px - self.o_px
                ry = self.r_py - self.o_py
                rr = math.hypot(rx, ry)
                if 1e-3 < rr < self.d0:
                    coeff = self.k_rep * (1.0 / rr - 1.0 / self.d0) * (1.0 / (rr * rr))
                    Frep_x = coeff * (rx / rr)
                    Frep_y = coeff * (ry / rr)

            Fx = Fatt_x + Frep_x
            Fy = Fatt_y + Frep_y
            Fnorm = math.hypot(Fx, Fy)
            if Fnorm > self.fmax:
                s = self.fmax / Fnorm
                Fx *= s
                Fy *= s
                Fnorm = self.fmax

            if Fnorm < 1e-3 and dist < self.tol_pos:
                self.pub.publish(Twist())
                rospy.loginfo("Goal reached.")
                r.sleep()
                continue

            if Fnorm < 1e-6:
                gxn, gyn = 1.0, 0.0
            else:
                gxn, gyn = Fx / Fnorm, Fy / Fnorm

            dot = self.fpx * gxn + self.fpy * gyn
            cross = self.fpx * gyn - self.fpy * gxn
            epsi = math.atan2(cross, dot)

            if self.mode == "TURN":
                v = 0.0
                w = self.sat(self.kw * epsi, self.w_turn)
                if self.w_min > 0.0 and abs(w) < self.w_min:
                    w = math.copysign(self.w_min, epsi)
                if abs(epsi) < self.yaw_go:
                    self.mode = "GO"
            else:
                align = max(0.0, dot) ** self.v_cos_p
                v = self.kv * Fnorm * align
                w = self.sat(self.kw * epsi, self.wmax)
                if abs(epsi) > self.yaw_stop:
                    self.mode = "TURN"
                    v = 0.0

            v = self.sat(v, self.vmax)
            w = self.sat(w, self.wmax if self.mode == "GO" else self.w_turn)

            cmd = Twist()
            cmd.linear.x = v
            cmd.angular.z = w
            self.pub.publish(cmd)
            r.sleep()


def main():
    rospy.init_node("ugv_nav_pf")
    node = UGVPotentialField()
    node.run()


if __name__ == "__main__":
    main()
