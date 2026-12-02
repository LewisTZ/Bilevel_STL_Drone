"""
Bi-level controller in ROS 2 simulation (MAVROS interface, emulated by fake_fcu.py). The nodes are plain Python scripts and need no colcon build; the python argument selects an interpreter with JAX.
Usage (after source /opt/ros/humble/setup.bash, in Until_example/):
  ros2 launch ros2/bilevel_mavros.launch.py                       # simulation: fake_fcu.py emulates MAVROS + PX4
  ros2 launch ros2/bilevel_mavros.launch.py rviz:=false           # same, without RViz2
Arguments (passed with :=):
  model_dir     model directory under models/ (default until1); scene_file defaults to scene.yaml in the model directory
  ctrl_mode     full (default) / rl / mppi        seed  random seed of MPPI and MCMC (default 0)
  start_delay   hover time after switching to OFFBOARD before the task starts (s)
  align_start   true: the vehicle position at task start becomes the scene start; false: scene coordinates = PX4 local coordinates + scene_offset
  align_yaw     true (default): with align_start the scene is rotated with the heading at task start so that the nose points along the scene -x
  scene_offset  e.g. "[0.0, 0.0, -5.0]"        log_file  trajectory log (default results/ros2/run_<time>.npz)
  alt_guard     altitude guard (default false): abort the task when the scene height leaves [lowest start/goal height − z_margin, highest height + z_margin] or the commanded vertical speed exceeds
                vz_max. z_margin default 0.5 (m), vz_max default 0.3 (m/s)
  autosave_s    interval of background trajectory saving during the task (default 5.0 s; 0 = only on exit)
  auto_analyze  run scripts/analyze_run.py in the background on exit for plots and CSV (default true)
  python        Python interpreter for the nodes (default python3 in PATH; with conda, conda activate first)
  fake_init     initial position of fake_fcu (PX4 local coordinates)
  fake_dr       true: fake_fcu adds actuation lag, acceleration bias and noise, and observation noise as in the RL domain randomization (default false, ideal tracking)
  fake_seed     random seed of fake_fcu (determines lag and bias with fake_dr)
  fake_yaw      initial heading of fake_fcu (ENU, degrees, written as a decimal like -36.0; default 999.0 = random within -x ± 10°)
  fake_glitch_at  seconds after switching to OFFBOARD at which fake_fcu simulates a -0.7 m jump of the height estimate (default -1.0 = off)
  rviz          open RViz2 (default true, config in bilevel.rviz; set false on a computer without display)
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)

ARGS = {
    "model_dir": os.path.join(PKG_DIR, "models", "until1"),
    "scene_file": "auto",
    "ctrl_mode": "full",
    "seed": "0",
    "start_delay": "2.0",
    "align_start": "true",
    "align_yaw": "true",
    "scene_offset": "[0.0, 0.0, 0.0]",
    "log_file": "auto",
    "alt_guard": "false",
    "z_margin": "0.5",
    "vz_max": "0.3",
    "autosave_s": "5.0",
    "auto_analyze": "true",
    "python": "python3",
    "fake_fcu": "true",
    "fake_init": "[0.0, 0.0, 1.0]",
    "fake_dr": "false",
    "fake_seed": "0",
    "fake_yaw": "999.0",
    "fake_glitch_at": "-1.0",
    "rviz": "true",
}
NODE_PARAMS = ["model_dir", "scene_file", "ctrl_mode", "seed", "start_delay", "align_start", "align_yaw", "scene_offset",
               "log_file", "alt_guard", "z_margin", "vz_max", "autosave_s", "auto_analyze"]


def generate_launch_description():
    lc = LaunchConfiguration
    params = []
    for name in NODE_PARAMS:
        params += ["-p", [name + ":=", lc(name)]]
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] + [
            ExecuteProcess(cmd=[lc("python"), os.path.join(HERE, "bilevel_mavros_node.py"), "--ros-args"] + params,
                           output="screen", sigterm_timeout="10"),
            ExecuteProcess(cmd=[lc("python"), os.path.join(HERE, "fake_fcu.py"), "--ros-args",
                                "-p", ["init_pos:=", lc("fake_init")], "-p", ["dr:=", lc("fake_dr")],
                                "-p", ["seed:=", lc("fake_seed")], "-p", ["init_yaw_deg:=", lc("fake_yaw")],
                                "-p", ["glitch_at:=", lc("fake_glitch_at")]],
                           output="screen", condition=IfCondition(lc("fake_fcu"))),
            ExecuteProcess(cmd=["rviz2", "-d", os.path.join(HERE, "bilevel.rviz")],
                           output="log", condition=IfCondition(lc("rviz"))),
        ])
