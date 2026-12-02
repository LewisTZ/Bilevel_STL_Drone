#!/usr/bin/env python3
"""
Bi-level controller ROS 2 node (RL high level 5 Hz + MPPI low level 50 Hz), commands a simulated quadrotor (fake_fcu.py) through the MAVROS / PX4 offboard interface
Subscribes  /mavros/local_position/pose            (geometry_msgs/PoseStamped)   ENU position, attitude (for yaw)
      /mavros/local_position/velocity_local  (geometry_msgs/TwistStamped)  ENU velocity in the world frame
                                             (not local_position/odom: its twist is in the body frame)
      /mavros/state                          (mavros_msgs/State)           armed or not, current mode
Publishes  /mavros/setpoint_raw/local             (mavros_msgs/PositionTarget)  position + velocity + acceleration feed-forward + fixed yaw (yaw rate ignored)
                                             No yaw control: the yaw setpoint is fixed to the actual heading when switching to OFFBOARD (the nose faces -x at takeoff,
                                             see "heading" in Cfg; a warning is given at task start when the deviation from -x exceeds YAW_START_TOL)
                                             (filled in ENU with coordinate_frame = FRAME_LOCAL_NED as MAVROS expects; MAVROS converts to NED)
      /bilevel/policy_action, /bilevel/rl_ref, /bilevel/mppi_traj, /bilevel/status   for display
      /bilevel/traj                          (nav_msgs/Path)                 trajectory flown since task start (for display)
      /bilevel/drone                         (visualization_msgs/MarkerArray) quadrotor sketch and safety-radius sphere (for display)
Also subscribes truth_topic (default /fake_fcu/odom, nav_msgs/Odometry, velocity in the world frame): ground truth of the simulation, used only for display (quadrotor, flown path,
  status text), logging (x_true) and the evaluation on exit, never by the controller (which only sees the noisy MAVROS-style estimate)
      /bilevel/scene_markers                 (visualization_msgs/MarkerArray) scene: obstacles, goals (moving goals drawn at the current task time)
      /room_task/start                       (builtin_interfaces/Time)       task start time
All display topics above are in the PX4 local frame (frame_id parameter, default map, as MAVROS).
Procedure (fake_fcu.py arms, hovers and switches to OFFBOARD by itself; the node sends no mode commands):
  1. not in OFFBOARD: publish "hover at the current position" at 50 Hz (PX4 requires a setpoint stream before switching to OFFBOARD; following the current position avoids a jump on switching)
  2. armed and in OFFBOARD: hover at the switching position, start the task after start_delay seconds (Critic + MCMC select arrival times), then ctrl.step every cycle
  3. leaving OFFBOARD / disarming / position or velocity not updated for odom_timeout seconds during the task: abort, hover at the current position, no automatic restart
scene coordinates = PX4 local coordinates + offset (translation only, no rotation: the scene x/y/z axes are east/north/up of the PX4 local ENU frame).
  align_start = true (default): at task start offset = scene.start − current position, i.e. the vehicle's current position becomes the scene start;
  false: offset = parameter scene_offset (scene at fixed PX4 local coordinates)
On exit (Ctrl+C) the trajectory (scene coordinates), commands, cycle times etc. are written to log_file (npz) and the evaluation of common/evaluation.py is printed.
Ctrl+C stops the node and fake_fcu; the run is saved and evaluated before the node exits
"""
import os
import signal
import sys
import time

import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Point, PoseStamped, TwistStamped, Vector3, Vector3Stamped
from mavros_msgs.msg import PositionTarget, State
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

PKG_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PKG_DIR)
from common.config import Cfg, MODEL_DIR, scene_for_model  # noqa: E402
from common.controller import BilevelController  # noqa: E402
from common.evaluation import evaluate_run  # noqa: E402
from common.scene import Scene, goal_center  # noqa: E402

DEFAULT_MODEL = os.path.join(MODEL_DIR, "gf1")


def pt(p):
    return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))


def vec(v):
    return Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def yaw_of(q):
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def drone_markers(header, pose, r_safe):
    """Quadrotor sketch (body + X-shaped arms + 4 rotors, rotors on the nose side in red) and a semi-transparent safety-radius sphere. pose: geometry_msgs/Pose (including tilt)"""
    q = pose.orientation
    w, x, y, z = q.w, q.x, q.y, q.z
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    p = np.array([pose.position.x, pose.position.y, pose.position.z])
    arr, L = MarkerArray(), 0.13       # x/y distance from arm tip to center of the drawn quadrotor (m)

    def mk(mid, mtype, color, pos, scale):
        m = Marker()
        m.header = header
        m.ns, m.id, m.type, m.action = "drone", mid, mtype, Marker.ADD
        m.pose.position, m.pose.orientation = pt(pos), q
        m.scale = vec(scale)
        m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
        arr.markers.append(m)
        return m

    mk(0, Marker.CUBE, (0.15, 0.15, 0.15, 1.0), p, (0.12, 0.12, 0.05))
    arms = mk(1, Marker.LINE_LIST, (0.2, 0.2, 0.2, 1.0), p, (0.025, 0.0, 0.0))
    arms.points = [pt(c) for c in [(L, L, 0), (-L, -L, 0), (L, -L, 0), (-L, L, 0)]]
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, -1), (-1, 1)]):
        color = (0.9, 0.2, 0.2, 0.8) if sx > 0 else (0.2, 0.5, 0.9, 0.8)      # red on the nose (+x) side
        mk(2 + i, Marker.CYLINDER, color, p + R @ [sx * L, sy * L, 0.02], (0.16, 0.16, 0.01))
    mk(6, Marker.SPHERE, (1.0, 1.0, 1.0, 0.12), p, [2 * r_safe] * 3)
    return arr


def scene_markers(sc, offset, t, frame, stamp, cur=None):
    """
    RViz markers of the scene (PX4 local coordinates = scene coordinates − offset); moving goals drawn at their position at task time t.
    After expanding the GF formula a region has several visits (G1.1, G1.2, ...); each region is drawn once (first visit), labeled with the region name;
    cur: index of the visit currently heading to; its region is highlighted in yellow and labeled with the visit name (e.g. G2.3)
    """
    arr, mid = MarkerArray(), [0]

    def mk(ns, mtype, color, pos=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
        m = Marker()
        m.header.frame_id, m.header.stamp = frame, stamp
        m.ns, m.id, m.type, m.action = ns, mid[0], mtype, Marker.ADD
        m.pose.position = pt(np.asarray(pos, float) - offset)
        m.pose.orientation.w = 1.0
        m.scale = vec(scale)
        m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
        mid[0] += 1
        arr.markers.append(m)
        return m

    grey, green, orange, white = (0.6, 0.6, 0.6, 0.9), (0.1, 0.8, 0.2, 0.45), (1.0, 0.5, 0.0, 0.45), (1.0, 1.0, 1.0, 1.0)
    for cx, cy, r, z0, z1 in sc.cyl:
        mk("obstacles", Marker.CYLINDER, grey, (cx, cy, (z0 + z1) / 2), (2 * r, 2 * r, z1 - z0))
    for cx, cy, cz, hx, hy, hz in sc.box:
        mk("obstacles", Marker.CUBE, grey, (cx, cy, cz), (2 * hx, 2 * hy, 2 * hz))
    yellow = (1.0, 0.85, 0.1, 0.6)
    region = np.asarray(sc.goal_region)
    cur_region = region[cur] if cur is not None and cur < sc.n_goals else None
    for k in range(sc.n_goals):
        if region[k] in region[:k]:             # later visits of the same region are not drawn again
            continue
        c = goal_center(k, t, sc)
        active = region[k] == cur_region
        color = yellow if active else (orange if k in sc.until_idx else green)
        if sc.goal_is_box[k]:
            mk("goals", Marker.CUBE, color, c, 2 * sc.goal_half[k])
            top = sc.goal_half[k, 2]
        else:
            mk("goals", Marker.SPHERE, color, c, [2 * sc.goal_r[k]] * 3)
            top = sc.goal_r[k]
        lab = mk("goal_labels", Marker.TEXT_VIEW_FACING, white, c + [0.0, 0.0, top + 0.15], (0.2, 0.2, 0.2))
        lab.text = sc.goal_names[cur] if active else "G%d" % (region[k] + 1)
        if sc.goal_moving[k]:
            orbit = mk("goal_orbits", Marker.LINE_STRIP, (0.1, 0.8, 0.2, 0.8), scale=(0.02, 0.0, 0.0))
            R = sc.goal_orbit[k, 0]
            orbit.points = [pt(sc.goals[k] + [R * np.cos(th), R * np.sin(th), 0.0] - offset)
                            for th in np.linspace(0, 2 * np.pi, 73)]
    room = mk("room", Marker.LINE_LIST, (0.2, 0.6, 1.0, 1.0), scale=(0.02, 0.0, 0.0))
    corners = [np.array([x, y, z]) for x in (sc.lo[0], sc.hi[0]) for y in (sc.lo[1], sc.hi[1]) for z in (sc.lo[2], sc.hi[2])]
    for a in range(8):
        for b in range(a + 1, 8):
            if np.sum(corners[a] != corners[b]) == 1:
                room.points += [pt(corners[a] ), pt(corners[b] )]
    return arr


class BilevelMavrosNode(Node):
    def __init__(self):
        super().__init__("bilevel_controller")
        p = lambda name, default: self.declare_parameter(name, default).value   # noqa: E731
        model_dir = p("model_dir", DEFAULT_MODEL)
        scene_file = p("scene_file", "auto")
        self.scene_file = scene_for_model(model_dir) if scene_file in ("", "auto") else scene_file
        self.ctrl_mode = p("ctrl_mode", "full")       # ablation: full / rl (high level only) / mppi (low level only)
        self.start_delay = p("start_delay", 2.0)      # hover time after switching to OFFBOARD before starting the task (s)
        self.align_start = p("align_start", True)
        self.fixed_offset = np.array(p("scene_offset", [0.0, 0.0, 0.0]), float)
        self.odom_timeout = p("odom_timeout", 0.2)    # abort when position or velocity is not updated for this long (s)
        self.frame_id = p("frame_id", "map")
        ns = p("mavros_ns", "/mavros")
        log_file = p("log_file", "auto")
        self.log_file = (os.path.join(PKG_DIR, "results", "ros2", "run_%s.npz" % time.strftime("%Y%m%d_%H%M%S"))
                         if log_file in ("", "auto") else log_file)

        self.scene = Scene(self.scene_file)
        self.ctrl = BilevelController(self.scene, model_dir, seed=p("seed", 0), mode=self.ctrl_mode)
        self.model_dir = model_dir
        self.warm_up()

        self.pos = self.vel = self.state = None
        self.t_pose = self.t_vel = -1e9
        self.yaw_now = 0.0
        self.phase = "idle"            # idle (waiting for OFFBOARD) / engaged (switched, hovering for start_delay) / running / aborted
        self.hold, self.hold_yaw = None, 0.0
        self.offset = self.fixed_offset.copy()
        self.t0 = None                 # time.monotonic() at task start
        self.abort_reason = ""
        self.reported_done = False
        self.tick = 0
        self.last_loop = None
        # x: state used by the controller (MAVROS estimate, scene coordinates); x_true: simulation ground truth (scene coordinates, NaN without ground truth)
        self.rec = {k: [] for k in ["t", "x", "x_true", "yaw", "cmd_pos", "cmd_vel", "cmd_acc", "goal",
                                    "latency_ms", "period_ms", "rl_ms", "mppi_ms"]}

        self.cmd_pub = self.create_publisher(PositionTarget, ns + "/setpoint_raw/local", 10)
        self.act_pub = self.create_publisher(Vector3Stamped, "/bilevel/policy_action", 10)
        self.ref_pub = self.create_publisher(Path, "/bilevel/rl_ref", 2)
        self.mppi_pub = self.create_publisher(Path, "/bilevel/mppi_traj", 2)
        self.traj_pub = self.create_publisher(Path, "/bilevel/traj", 2)
        self.drone_pub = self.create_publisher(MarkerArray, "/bilevel/drone", 2)
        self.n_pose = self.n_truth = 0
        self.truth, self.t_truth = None, -1e9
        self.status_pub = self.create_publisher(Marker, "/bilevel/status", 2)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(MarkerArray, "/bilevel/scene_markers", latched)
        self.start_pub = self.create_publisher(TimeMsg, "/room_task/start", latched)
        self.create_subscription(PoseStamped, ns + "/local_position/pose", self.pose_cb, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, ns + "/local_position/velocity_local", self.vel_cb, qos_profile_sensor_data)
        self.create_subscription(State, ns + "/state", self.state_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, p("truth_topic", "/fake_fcu/odom"), self.truth_cb, qos_profile_sensor_data)
        self.create_timer(Cfg.DT_MPPI, self.loop)
        self.create_timer(0.2, self.publish_scene)        # moving-goal positions refreshed at 5 Hz
        self.get_logger().info("[Bilevel] model %s, scene %s, mode %s; waiting for position and state from %s, the task starts %.1f s after switching to OFFBOARD"
                               % (model_dir, self.scene_file, self.ctrl_mode, ns, self.start_delay))

    def warm_up(self):
        """
        Run a few steps above the start so that JAX compiles every function used (the MPPI solver is compiled at construction; this adds the RL rollout etc.),
        avoiding a stall in the first step after task start and a gap in the setpoint stream; also measures the step time. The controller is reset afterwards
        """
        x0 = np.concatenate([self.scene.start, np.zeros(3)])
        self.ctrl.start(x0)
        lat = []
        for i in range(30):
            t0 = time.perf_counter()
            self.ctrl.step(x0, i * Cfg.DT_MPPI)
            lat.append((time.perf_counter() - t0) * 1000)
        self.ctrl.reset()
        self.ctrl.mppi.U = np.zeros_like(self.ctrl.mppi.U)
        lat = np.array(lat[5:])
        self.get_logger().info("[Bilevel] warm-up done: ctrl.step per control cycle median %.1f ms, max %.1f ms (cycle %.0f ms)"
                               % (np.median(lat), lat.max(), Cfg.DT_MPPI * 1000))

    # ------------------------------------------------------------ callbacks
    def pose_cb(self, msg):
        q = msg.pose.orientation
        self.pos = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        self.yaw_now = yaw_of(q)
        self.t_pose = time.monotonic()
        self.n_pose += 1
        if self.n_pose % 2 == 0 and not self.truth_fresh():      # without ground truth, draw the quadrotor at the estimated pose, about 25 Hz
            self.drone_pub.publish(drone_markers(msg.header, msg.pose, self.scene.robot_radius))

    def truth_cb(self, msg):
        """Simulation ground truth (/fake_fcu/odom of fake_fcu, velocity in the world frame): only for display and evaluation, never for the controller"""
        v = msg.twist.twist.linear
        self.truth = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z,
                               v.x, v.y, v.z])
        self.t_truth = time.monotonic()
        self.n_truth += 1
        if self.n_truth % 2 == 0:
            self.drone_pub.publish(drone_markers(msg.header, msg.pose.pose, self.scene.robot_radius))

    def truth_fresh(self):
        return time.monotonic() - self.t_truth <= 0.5

    def shown_pos(self):
        """Position for display (PX4 local coordinates): ground truth in simulation, otherwise the MAVROS estimate"""
        return self.truth[:3] if self.truth_fresh() else self.pos

    def vel_cb(self, msg):
        v = msg.twist.linear
        self.vel = np.array([v.x, v.y, v.z])
        self.t_vel = time.monotonic()

    def state_cb(self, msg):
        self.state = msg

    # ------------------------------------------------------------ main loop (50 Hz)
    def loop(self):
        if self.pos is None or self.vel is None:
            return
        now = time.monotonic()
        fresh = now - min(self.t_pose, self.t_vel) <= self.odom_timeout
        engaged = self.state is not None and self.state.armed and self.state.mode == "OFFBOARD"

        if self.phase in ("idle", "aborted"):
            if fresh:                                     # follow the current position so that switching to OFFBOARD does not jump
                self.hold, self.hold_yaw = self.pos.copy(), self.yaw_now
            self.publish_hold()
            if self.phase == "idle" and engaged and fresh:
                self.phase, self.t_engage = "engaged", now
                self.get_logger().info("[Bilevel] switched to OFFBOARD, the task starts after hovering %.1f s" % self.start_delay)
            return
        if self.phase == "engaged":                       # the yaw setpoint is fixed to hold_yaw from now on and does not change during the task
            self.publish_hold()
            if not (engaged and fresh):
                self.phase = "idle"
                self.get_logger().warn("[Bilevel] left OFFBOARD or odometry interrupted before task start, waiting again")
            elif now - self.t_engage >= self.start_delay:
                self.start_task()
            return

        # running
        if not (engaged and fresh):
            self.abort("odometry not updated for more than %.2f s" % self.odom_timeout if not fresh else
                       "left OFFBOARD (current mode %s, %s)" % (self.state.mode, "armed" if self.state.armed else "disarmed"))
            return
        t = now - self.t0
        x = np.concatenate([self.pos + self.offset, self.vel])         # scene coordinates
        wall = time.perf_counter()
        out = self.ctrl.step(x, t)
        self.publish_cmd(out["pos_cmd"] - self.offset, out["vel_cmd"], out["acc"], self.hold_yaw)
        lat = (time.perf_counter() - wall) * 1000
        r = self.rec
        r["t"].append(t)
        r["x"].append(x)
        r["x_true"].append(self.truth + np.r_[self.offset, 0.0, 0.0, 0.0] if self.truth_fresh() else np.full(6, np.nan))
        r["yaw"].append(self.yaw_now)
        r["cmd_pos"].append(out["pos_cmd"])
        r["cmd_vel"].append(out["vel_cmd"])
        r["cmd_acc"].append(out["acc"])
        r["goal"].append(out["goal"])
        r["latency_ms"].append(lat)
        r["period_ms"].append(np.nan if self.last_loop is None else (wall - self.last_loop) * 1000)
        r["rl_ms"].append(np.nan if out["rl_ms"] is None else out["rl_ms"])
        r["mppi_ms"].append(np.nan if out["mppi_ms"] is None else out["mppi_ms"])
        self.last_loop = wall
        if lat > Cfg.DT_MPPI * 1000:
            self.get_logger().warn("[Bilevel] control cycle took %.1f ms, exceeding %.0f ms" % (lat, Cfg.DT_MPPI * 1000),
                                   throttle_duration_sec=5.0)
        if out["goal"] >= self.scene.n_goals and not self.reported_done:
            self.reported_done = True
            self.get_logger().info("[Bilevel] all goals completed, completion times (s): %s; hovering at the last goal"
                                   % [None if d is None else round(d, 2) for d in self.ctrl.done_times])

        self.tick += 1
        if out["goal_changed"] or self.tick % int(round(Cfg.DT_RL / Cfg.DT_MPPI)) == 0:
            stamp = self.get_clock().now().to_msg()
            a = out["policy_action"] * Cfg.A_MAX
            msg = Vector3Stamped()
            msg.header.stamp, msg.header.frame_id = stamp, self.frame_id
            msg.vector = vec(a)
            self.act_pub.publish(msg)
            self.ref_pub.publish(self.make_path(out["rl_ref"], stamp))
            self.mppi_pub.publish(self.make_path(out["mppi_traj"], stamp))
            if self.traj_pub.get_subscription_count() > 0:
                flown = self.rec["x_true"] if self.truth_fresh() else self.rec["x"] 
                recent = flown[-int(30.0 / Cfg.DT_MPPI):]                             # only the last 30 s, otherwise the message grows and blocks the main loop
                self.traj_pub.publish(self.make_path([q for q in recent[::5] if np.isfinite(q[0])], stamp)) 

            self.publish_status(out, t, a, stamp)

    def start_task(self):
        if self.align_start:
            self.offset = self.scene.start - self.pos
        x = np.concatenate([self.pos + self.offset, self.vel])
        yaw_err = np.degrees(abs((self.yaw_now - Cfg.YAW_START + np.pi) % (2 * np.pi) - np.pi))
        if yaw_err > np.degrees(Cfg.YAW_START_TOL):
            self.get_logger().warn("[Bilevel] heading %.0f° deviates from -x (%.0f°) by %.0f°, more than ±%.0f°; no yaw control, the current heading is kept throughout"
                                   % (np.degrees(self.yaw_now), np.degrees(Cfg.YAW_START), yaw_err,
                                      np.degrees(Cfg.YAW_START_TOL)))
        t_vars = self.ctrl.start(x)
        self.t_vars_s, self.start_x = np.asarray(t_vars, float), x.copy()
        self.t0 = time.monotonic()
        self.phase = "running"
        self.start_pub.publish(self.get_clock().now().to_msg())
        self.publish_scene()
        self.get_logger().info("[Bilevel] task start: scene start %s (PX4 local %s, offset %s), arrival times selected by the RL (s): %s"
                               % (np.round(x[:3], 2).tolist(), np.round(self.pos, 2).tolist(),
                                  np.round(self.offset, 2).tolist(), np.round(t_vars, 2).tolist()))

    def abort(self, reason):
        self.phase, self.abort_reason = "aborted", reason
        self.hold = self.pos.copy()                               # the yaw setpoint stays unchanged
        self.publish_hold()
        self.get_logger().error("[Bilevel] task aborted: %s; hovering instead, no automatic restart (restart the node for a new task)" % reason)

    # ------------------------------------------------------------ publishing
    def publish_cmd(self, p, v, a, yaw):
        cmd = PositionTarget()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = self.frame_id
        cmd.coordinate_frame = PositionTarget.FRAME_LOCAL_NED   # MAVROS convention: fill in ENU, MAVROS converts to NED
        cmd.type_mask = PositionTarget.IGNORE_YAW_RATE           # position, velocity, acceleration, fixed yaw; no yaw rate
        cmd.position, cmd.velocity, cmd.acceleration_or_force = pt(p), vec(v), vec(a)
        cmd.yaw = float(yaw)
        self.cmd_pub.publish(cmd)

    def publish_hold(self):
        if self.hold is not None:
            self.publish_cmd(self.hold, np.zeros(3), np.zeros(3), self.hold_yaw)

    def preview_offset(self):
        """Offset for displaying the scene before task start: with align_start, preview as if the task started now"""
        if self.phase == "running" or self.t0 is not None or not self.align_start or self.pos is None:
            return self.offset
        return self.scene.start - self.pos

    def publish_scene(self):
        t = 0.0 if self.t0 is None else time.monotonic() - self.t0
        cur = self.ctrl.k if self.phase == "running" else None
        self.marker_pub.publish(scene_markers(self.scene, self.preview_offset(), t, self.frame_id,
                                              self.get_clock().now().to_msg(), cur))

    def make_path(self, points, stamp):
        path = Path()
        path.header.frame_id, path.header.stamp = self.frame_id, stamp
        for q in points:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position = pt(q[:3] - self.offset)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        return path

    def publish_status(self, out, t, a, stamp):
        sc, k = self.scene, out["goal"]
        m = Marker()
        m.header.frame_id, m.header.stamp = self.frame_id, stamp
        m.ns, m.id, m.type, m.action = "bilevel", 0, Marker.TEXT_VIEW_FACING, Marker.ADD
        m.pose.position = pt(self.shown_pos() + [0.0, 0.0, 0.4])
        m.pose.orientation.w = 1.0
        m.scale.z = 0.15
        m.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        if k < sc.n_goals:
            dwell = ("  dwell %.1f/%.1fs" % (out["dwell"], sc.goal_dwell[k])) if sc.goal_dwell[k] > 0 else ""
            m.text = "t=%.1fs  -> %s (t_k=%.1fs)%s  yaw=%.0fdeg\npolicy a=[%.2f %.2f %.2f]" % (
                t, sc.goal_names[k], self.ctrl.t_vars[k] * Cfg.DT_RL, dwell, np.degrees(self.yaw_now), a[0], a[1], a[2])
        else:
            m.text = "t=%.1fs  ALL GOALS DONE" % t
        self.status_pub.publish(m)

    # ------------------------------------------------------------ logging
    def save_log(self):
        r = self.rec
        if not r["t"]:
            return
        os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
        data = {k: np.asarray(v, float) for k, v in r.items()}
        done = np.array([np.nan if d is None else d for d in self.ctrl.done_times], float)
        np.savez_compressed(self.log_file, **data, t_vars_s=self.t_vars_s, done_times=done, offset=self.offset,
                            start=self.start_x, ctrl_mode=self.ctrl_mode, model_dir=self.model_dir,
                            scene_file=self.scene_file, abort_reason=self.abort_reason)
        print("[Bilevel] trajectory saved: %s (%d control cycles, %.1f s)" % (self.log_file, len(r["t"]), r["t"][-1]), flush=True)
        try:   # same check as the task manager and STL robustness (true sizes); the trajectory only lasts until the node exits
            with open(self.scene_file) as f:
                timeout = float(yaml.safe_load(f)["task"]["timeout"])
            truth = np.isfinite(data["x_true"]).all()       # evaluate the true trajectory when ground truth exists throughout, otherwise the MAVROS estimate
            x = data["x_true"] if truth else data["x"]
            ev = evaluate_run(data["t"], x[:, :3], x[:, 3:6], self.scene, timeout, self.scene.horizon)
            lat = data["latency_ms"]
            print("[Bilevel] evaluation (%s): %s  ρ=%.3f  completed %d/%d  collisions %d  min obstacle distance %.3f m; ctrl.step time median %.1f ms, "
                  "max %.1f ms" % ("true trajectory" if truth else "estimated trajectory", "SUCCESS" if ev["success"] else "FAILED", ev["rho"],
                                  ev["goals_reached"], self.scene.n_goals, ev["collisions"], ev["min_clear"],
                                  np.median(lat), lat.max()), flush=True)
        except Exception as e:      # the evaluation is extra and must not prevent saving
            print("[Bilevel] evaluation failed: %s" % e, flush=True)


def main():
    rclpy.init()
    node = BilevelMavrosNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl+C sends SIGINT from the terminal and ros2 launch forwards it again: ignore later SIGINTs so that the trajectory is saved completely
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.save_log()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
