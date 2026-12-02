
#!/usr/bin/env python3
"""
Emulates MAVROS + PX4 for bilevel_mavros_node.py in simulation (topics, coordinates, OFFBOARD procedure, timing)
Subscribes  /mavros/setpoint_raw/local             (mavros_msgs/PositionTarget)  only type_mask = IGNORE_YAW_RATE is handled
                                                                           (position + velocity + acceleration + fixed yaw)
Publishes  /mavros/local_position/pose            (geometry_msgs/PoseStamped)   50 Hz, QoS as MAVROS (best effort)
      /mavros/local_position/velocity_local  (geometry_msgs/TwistStamped)  50 Hz
      /mavros/state                          (mavros_msgs/State)           5 Hz
      /fake_fcu/odom                         (nav_msgs/Odometry)           50 Hz, true state (no observation noise, velocity in the world frame),
                                                                           used by the control node only for display and evaluation
Plant: 3D double integrator with first-order acceleration lag acc_lag; position controller = acceleration feed-forward + PD (like the PX4 position loop), acceleration norm limited to a_max.
  No attitude dynamics. Ideal by default (almost identical to the MPPI internal model, flies very smoothly);
  with dr = true, disturbances as in the RL domain randomization (Cfg.DR_*): lag time constant random in DR_ACC_LAG, constant acceleration bias (wind, thrust estimation error),
  acceleration noise and position/velocity observation noise (seed sets the random numbers)
Emulated flight-controller behavior:
  - starts armed, hovering at init_pos (PX4 local ENU coordinates), mode POSCTL; the nose faces -x with yaw random within Cfg.YAW_START ± YAW_START_TOL
    (set by seed); init_yaw_deg (ENU, degrees) within [-360, 360] is used instead when given
  - switches to OFFBOARD after the setpoint stream has lasted offboard_after seconds
  - setpoints interrupted for more than 0.5 s in OFFBOARD: like the PX4 offboard failsafe, switch to AUTO.LOITER and hover in place
Simulated jump of the height estimate (fault injection): with glitch_at ≥ 0, from glitch_at seconds after switching to OFFBOARD the published height estimate shifts within 0.3 s
  to glitch_dz (m), stays for glitch_len seconds and recovers within 0.3 s; the true position and the velocity estimate are not affected
"""
import os
import signal
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import PositionTarget, State
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.config import Cfg  # noqa: E402

DT = 0.01          # integration step (s)
SP_TIMEOUT = 0.5   # setpoint interruption that triggers the failsafe (s)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class FakeFCU(Node):
    def __init__(self):
        super().__init__("fake_fcu")
        p = lambda name, default: self.declare_parameter(name, default).value   # noqa: E731
        self.p = np.array(p("init_pos", [0.0, 0.0, 1.0]), float)
        self.offboard_after = p("offboard_after", 3.0)
        self.kp, self.kd = p("kp", 6.0), p("kd", 4.0)
        self.acc_lag = p("acc_lag", 0.1)
        self.a_max = p("a_max", 4.0)
        self.pos_noise, self.vel_noise = p("pos_noise", 0.0), p("vel_noise", 0.0)
        self.acc_bias, self.acc_noise = np.zeros(3), 0.0
        self.rng = np.random.default_rng(p("seed", 0))
        if p("dr", False):
            self.acc_lag = self.rng.uniform(*Cfg.DR_ACC_LAG)
            self.acc_bias = self.rng.uniform(-Cfg.DR_ACC_BIAS, Cfg.DR_ACC_BIAS, 3)
            self.acc_noise, self.pos_noise, self.vel_noise = Cfg.DR_ACC_NOISE, Cfg.DR_POS_NOISE, Cfg.DR_VEL_NOISE
        ns = p("mavros_ns", "/mavros")
        self.v, self.a = np.zeros(3), np.zeros(3)
        self.yaw = wrap(Cfg.YAW_START + self.rng.uniform(-Cfg.YAW_START_TOL, Cfg.YAW_START_TOL))   # nose faces -x at takeoff
        init_yaw_deg = float(p("init_yaw_deg", 999.0))
        if abs(init_yaw_deg) <= 360.0:
            self.yaw = wrap(np.radians(init_yaw_deg))
        self.glitch_at, self.glitch_dz = float(p("glitch_at", -1.0)), float(p("glitch_dz", -0.7))
        self.glitch_len = float(p("glitch_len", 1.0))
        self.hold, self.hold_yaw = self.p.copy(), self.yaw
        self.mode = "POSCTL"
        self.t_offboard = None
        self.sp, self.t_sp, self.t_stream = None, None, None      # latest setpoint, time received, start time of the setpoint stream
        self.t = time.monotonic()
        self.k = 0

        self.pose_pub = self.create_publisher(PoseStamped, ns + "/local_position/pose", qos_profile_sensor_data)
        self.vel_pub = self.create_publisher(TwistStamped, ns + "/local_position/velocity_local", qos_profile_sensor_data)
        self.state_pub = self.create_publisher(State, ns + "/state", qos_profile_sensor_data)
        self.truth_pub = self.create_publisher(Odometry, "/fake_fcu/odom", qos_profile_sensor_data)
        self.create_subscription(PositionTarget, ns + "/setpoint_raw/local", self.sp_cb, 10)
        self.create_timer(DT, self.step)
        self.get_logger().info("[FakeFCU] hovering at %s, heading %.1f°, mode POSCTL; switching to OFFBOARD %.1f s after the setpoint stream starts"
                               % (np.round(self.p, 2).tolist(), np.degrees(self.yaw), self.offboard_after))
        self.get_logger().info("[FakeFCU] acceleration lag %.3f s, bias %s m/s^2, noise σ: acceleration %.2f m/s^2, position %.3f m, velocity %.2f m/s"
                               % (self.acc_lag, np.round(self.acc_bias, 3).tolist(), self.acc_noise, self.pos_noise,
                                  self.vel_noise))

    def sp_cb(self, msg):
        if msg.type_mask != PositionTarget.IGNORE_YAW_RATE:
            self.get_logger().warn("[FakeFCU] only type_mask = IGNORE_YAW_RATE (%d) is simulated, got %d"
                                   % (PositionTarget.IGNORE_YAW_RATE, msg.type_mask), throttle_duration_sec=5.0)
        q, v, a = msg.position, msg.velocity, msg.acceleration_or_force
        self.sp = (np.array([q.x, q.y, q.z]), np.array([v.x, v.y, v.z]), np.array([a.x, a.y, a.z]), msg.yaw)
        now = time.monotonic()
        if self.t_sp is None or now - self.t_sp > SP_TIMEOUT:
            self.t_stream = now
        self.t_sp = now

    def step(self):
        self.t = time.monotonic()                    # wall-clock timing (as the control node); fixed integration step DT
        streaming = self.t_sp is not None and self.t - self.t_sp <= SP_TIMEOUT
        if self.mode == "POSCTL" and streaming and self.t - self.t_stream >= self.offboard_after:
            self.mode, self.t_offboard = "OFFBOARD", self.t
            self.get_logger().info("[FakeFCU] switched to OFFBOARD")
        elif self.mode == "OFFBOARD" and not streaming:
            self.mode, self.hold, self.hold_yaw = "AUTO.LOITER", self.p.copy(), self.yaw
            self.get_logger().error("[FakeFCU] setpoints interrupted for more than %.1f s, failsafe: switching to AUTO.LOITER" % SP_TIMEOUT)

        if self.mode == "OFFBOARD":
            p_sp, v_sp, a_ff, yaw_sp = self.sp
        else:
            p_sp, v_sp, a_ff, yaw_sp = self.hold, np.zeros(3), np.zeros(3), self.hold_yaw
        a_des = a_ff + self.kp * (p_sp - self.p) + self.kd * (v_sp - self.v)
        a_des *= min(1.0, self.a_max / max(np.linalg.norm(a_des), 1e-9))
        self.a += (a_des - self.a) * min(1.0, DT / self.acc_lag)
        a_true = self.a + self.acc_bias + self.rng.normal(size=3) * self.acc_noise
        self.p += self.v * DT + 0.5 * a_true * DT ** 2
        self.v += a_true * DT
        self.yaw = wrap(self.yaw + float(np.clip(wrap(yaw_sp - self.yaw) / 0.3, -np.pi, np.pi)) * DT)

        self.k += 1
        stamp = self.get_clock().now().to_msg()
        if self.k % 2 == 0:                          # 50 Hz
            pose = PoseStamped()
            pose.header.stamp, pose.header.frame_id = stamp, "map"
            q = self.p + self.rng.normal(size=3) * self.pos_noise
            q[2] += self.glitch_offset()
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = (float(c) for c in q)
            pose.pose.orientation.z, pose.pose.orientation.w = float(np.sin(self.yaw / 2)), float(np.cos(self.yaw / 2))
            self.pose_pub.publish(pose)
            tw = TwistStamped()
            tw.header.stamp, tw.header.frame_id = stamp, "map"
            v = self.v + self.rng.normal(size=3) * self.vel_noise
            tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z = (float(c) for c in v)
            self.vel_pub.publish(tw)
            odom = Odometry()                        # ground truth: no observation noise
            odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, "map", "base_link"
            odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = (float(c) for c in self.p)
            odom.pose.pose.orientation = pose.pose.orientation
            odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = (float(c) for c in self.v)
            self.truth_pub.publish(odom)
        if self.k % 20 == 0:                         # 5 Hz
            st = State()
            st.header.stamp = stamp
            st.connected, st.armed, st.guided, st.mode = True, True, True, self.mode
            self.state_pub.publish(st)

    def glitch_offset(self):
        """Simulated offset of the height estimate (m): linear shift to glitch_dz within 0.3 s, held for glitch_len seconds, recovering within 0.3 s"""
        if self.glitch_at < 0 or self.t_offboard is None:
            return 0.0
        s = self.t - self.t_offboard - self.glitch_at
        ramp = 0.3
        level = min(max(s / ramp, 0.0), 1.0) - min(max((s - ramp - self.glitch_len) / ramp, 0.0), 1.0)
        return self.glitch_dz * level


def main():
    rclpy.init()
    node = FakeFCU()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # ros2 launch forwards SIGINT once more
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
