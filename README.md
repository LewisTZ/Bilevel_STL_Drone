# Drone: Bi-Level RL + MPPI Control of a Quadrotor under Signal Temporal Logic Tasks

![Python](https://img.shields.io/badge/python-3.10-blue)
![JAX](https://img.shields.io/badge/JAX-0.6.2-orange)
![OS](https://img.shields.io/badge/OS-Ubuntu%2022.04-orange)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E)

This repository contains the code, pretrained models and plotting scripts of our bi-level controller for quadrotors
that have to satisfy **Signal Temporal Logic (STL)** specifications: visiting regions within time windows,
staying in them, following moving regions, recurring patrol tasks and *until* constraints, among static and
moving obstacles. Everything needed to reproduce the simulation results is included: training, simulation,
parameter tuning, statistics, ablation and trajectory figures.

## Overview

| Level | What it does | Rate |
|---|---|---|
| **High level: RL planner** | A PPO actor-critic. At task start the **Critic + MCMC** select the arrival time `t_k` of every sub-task (the time allocation); during the task the **Actor** is rolled out for 3 s to produce a reference trajectory. | 5 Hz |
| **Low level: MPPI controller** | Model Predictive Path Integral control in JAX (GPU), 256–512 samples over a 3 s horizon. It tracks the RL reference subject to a **time-varying CBF funnel** that forces arrival at the selected `t_k`, and to safety constraints (obstacles, walls, moving obstacles, until-regions). | 50 Hz |

Success of a run is judged by the STL robustness of the flown trajectory: **ρ > 0** means the specification is satisfied.

<table>
  <tr>
    <td align="center"><img src="assets/images/FG.gif" width="250"><br><b>FG</b></td>
    <td align="center"><img src="assets/images/Circle.gif" width="250"><br><b>Circle</b></td>
    <td align="center"><img src="assets/images/GF.gif" width="250"><br><b>GF</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/images/Until.gif" width="250"><br><b>Until</b></td>
    <td align="center"><img src="assets/images/RandA.gif" width="250"><br><b>RandA</b></td>
    <td align="center"><img src="assets/images/Maze.gif" width="250"><br><b>Maze</b></td>
  </tr>
</table>

*Global view of the Python simulation, seed 0 (3x speed). Full-resolution videos: [`assets/videos/`](assets/videos/).*

## Tasks

`safe` = clearance to obstacles / walls / floor / ceiling ≥ robot radius *r*. `in(G)` = inside goal region *G*.

| Task | Scene | Description | STL specification | Model |
|---|---|---|---|---|
| **FG** | 4 × 3 × 3 m room, *r* = 0.15 m | visit three regions and stay 3 s in each | G<sub>[0,30]</sub> safe ∧ ⋀<sub>k=1..3</sub> F<sub>[0,27]</sub> G<sub>[0,3]</sub> in(G<sub>k</sub>) | `fg1` |
| **Circle** | 4 × 3 × 3 m room, *r* = 0.16 m | reach G1, then follow a **moving** region G2 (circle, R = 0.5 m, ω = 0.5 rad/s) for 5 s | G<sub>[0,30]</sub> safe ∧ F<sub>[0,10]</sub> in(G1) ∧ F<sub>[10,20]</sub> G<sub>[0,5]</sub> in(G2(t)) | `circle1` |
| **GF** | 4 × 3 × 3 m room, *r* = 0.16 m | patrol: always within 8 s visit G1, and within 4 s after that G2 | G<sub>[0,50]</sub> safe ∧ G<sub>[0,30]</sub> F<sub>[0,8]</sub> ( in(G1) ∧ F<sub>[0,4]</sub> in(G2) ) | `gf1` |
| **Until** | 4 × 3 × 3 m room, *r* = 0.16 m | pick-up G1, deliver G2, then checkpoint G3, which must not be entered before G2 is done | G<sub>[0,40]</sub> safe ∧ F<sub>[0,12]</sub> G<sub>[0,2]</sub> in(G1) ∧ F<sub>[6,24]</sub> G<sub>[0,2]</sub> in(G2) ∧ F<sub>[12,38]</sub> G<sub>[0,2]</sub> in(G3) ∧ (¬in(G3)) U (G2 done) | `until1` |
| **RandA** | 10 × 10 × 10 m room, *r* = 0.2 m | visit G1 and G2 through gaps in pillars, then follow a **moving** region G3 (R = 1 m, ω = 0.5 rad/s) for 2 s; random start | G<sub>[0,47]</sub> safe ∧ F<sub>[0,20]</sub> in(G1) ∧ F<sub>[20,33]</sub> in(G2) ∧ F<sub>[33,45]</sub> G<sub>[0,2]</sub> in(G3(t)) | `randa1` |
| **Maze** | 10 × 10 × 10 m room, *r* = 0.2 m | visit G1 → G2 → G3 → G4 among walls, pillars and two **moving obstacles**; the passage G4 must not be entered before G3 is reached | G<sub>[0,85]</sub> safe(t) ∧ F<sub>[0,23]</sub> in(G1) ∧ F<sub>[23,51]</sub> in(G2) ∧ F<sub>[51,72]</sub> in(G3) ∧ F<sub>[72,86]</sub> in(G4) ∧ (¬in(G4)) U in(G3) | `maze1` |

- RandA: G3(t) has center (1, −3, −2.5) + 1.0 · (cos 0.5t, sin 0.5t, 0).
- Maze: safe(t) includes the two moving obstacles (vertical cylinders moving back and forth at 0.8 and 1.0 m/s with a
  random initial phase per seed). The high-level policy does not observe them; avoidance is done by MPPI.

The scene, goals, time windows, dwell times and robot radius of each task are defined in
`<Task>_example/config/env_room.yaml`.

## Results (simulation)

20 seeds per task (different starts / start perturbations and moving-obstacle phases), ideal double-integrator plant,
control cycles measured on an RTX 4080 Laptop GPU. Reference figures: [`results/stats/figures/`](results/stats/figures/).

| Task | Success (ρ > 0) | ρ min / mean ± std of successful runs (m) | Max. control cycle (ms) |
|---|---|---|---|
| FG | 20/20 | 0.027 / 0.045 ± 0.009 | 8.0 |
| Circle | 20/20 | 0.029 / 0.050 ± 0.015 | 18.2 |
| GF | 20/20 | 0.021 / 0.034 ± 0.007 | 22.5 (one cycle) |
| Until | 20/20 | 0.033 / 0.046 ± 0.008 | 6.7 |
| RandA | 20/20 | 0.024 / 0.028 ± 0.003 | 8.6 |
| Maze | 20/20 | 0.003 / 0.041 ± 0.027 | 25.4 (one cycle) |

**Ablation** (success rate over 20 seeds, for each curriculum configuration). Reference figures:
[`results/figures/ablation/`](results/figures/ablation/).

| Method | Maze: 0 / 1 / 2 moving obstacles | RandA: ω = 0 / 0.1 / 0.5 rad/s |
|---|---|---|
| High-level planner only (policy actions applied directly) | 100 / 75 / 55 % | 0 / 0 / 0 % |
| Low-level controller only (MPPI, fixed arrival times) | 0 / 0 / 0 % | 35 / 5 / 35 % |
| **Full framework** | **100 / 100 / 100 %** | **100 / 100 / 100 %** |

<p align="center"><img src="assets/images/success_rate.png" width="600"></p>

## Requirements

- Ubuntu 22.04 (tested), Python 3.10
- NVIDIA GPU with a CUDA 12 driver (tested on an RTX 4080 Laptop GPU). A CPU-only install works, but training is
  much slower and the control cycle exceeds 20 ms.
- Optional: ROS 2 Humble + `mavros_msgs` for the ROS 2 simulation; `pyvista` and `ffmpeg` for videos.

## Installation

```bash
git clone <this repository> Drone
cd Drone
conda create -n stl python=3.10 -y
conda activate stl
pip install -r requirements.txt
python -c "import jax; print(jax.devices())"      # should list a CUDA device
```

CPU only: replace `jax[cuda12]==0.6.2` in `requirements.txt` by `jax==0.6.2`.

## Quick start

Simulate one episode of a task with its pretrained model:

```bash
cd Until_example
python rlmppi.py --seed 0              # closed-loop Python simulation, plot: results/until1/rlmppi_seed0.png
python rlmppi.py --seed 3 --dr         # another start, with domain randomization (actuation lag, bias, noise)
python rlmppi.py --seed 0 --video      # also save an mp4
```

On the first run of a task, geodesic distance tables are computed with SciPy and cached in `models/geo_cache/`
(a few seconds for the small room, up to about a minute for the 10 m scenes).

## Reproduce the results

All scripts are run from the repository root; usage is written at the top of each file.

| Goal | Command | Output |
|---|---|---|
| Simulate seed 0 of all tasks and draw the per-run figures | `python record_sim_videos.py` | `results/data/<task>/`, `results/figures/<task>/` |
| Redraw figures from existing data | `python plot_script.py` | `results/figures/<task>/` |
| Training curves (six per task) | `python plot_script.py --figs train` | `results/figures/<task>/train_*.pdf` |
| 20-seed statistics | `python 20_task_statistic.py` | `results/stats/figures/` |
| Ablation (RandA, Maze; 3 methods × 3 configurations × 20 seeds) | `python record_sim_videos.py --ablation` | `results/data/ablation/<task>/` |
| Ablation figures | `python plot_script.py --tasks RandA Maze --figs ablation`<br>`python ablation_script.py` | `results/figures/ablation/<task>/` |
| Videos (global + chase view) | `python record_sim_videos.py --tasks GF --video-seeds 1` | `results/<task>_seed0_*.mp4` |

Figures of one run (`results/figures/<task>/seed<N>_*.pdf`):

- `robustness`: safety robustness (distance to obstacles − robot radius) over time;
- `goal_distance`: signed distance to each sub-task region over time, with a table of the arrival times `t_k`
  selected by the high level vs. the actual arrival and completion times;
- `realtime`: computation time of every control cycle against the 20 ms budget;
- `traj3d`: 3D flight path with its ground projection, obstacles and goal regions.

<p align="center">
  <img src="assets/images/Until_traj3d.png" width="380">
  <img src="assets/images/Maze_traj3d.png" width="380">
</p>

Every figure is drawn from CSV/JSON files in `results/data/`; `results/figures/README.md` lists which data file and
which function produce each figure. The raw data of the 20-seed statistics and of the ablation are not part of the
repository (about 200 MB); the scripts regenerate them (simulations that already have data are skipped, so
interrupted runs can be resumed).

## Train your own model

```bash
cd FG_example
python RLtrain/train.py --run my_fg              # model is written to models/my_fg/
python RLtrain/train.py --run my_fg --resume     # continue an interrupted run
python rlmppi.py --run my_fg                     # simulate it
cd .. && python record_sim_videos.py --tasks FG --run FG=my_fg
python plot_script.py --tasks FG --figs train    # training curves of the new model
```

Training uses the GPU through JAX (512 parallel episodes per iteration). For reference, RandA (6000 iterations)
trains in about one hour on an RTX 4080 Laptop GPU. Training copies `config/env_room.yaml` into `models/<run>/scene.yaml`;
simulation always uses the scene stored with the model.

Training iterations and curriculum of the released models:

| Task | Iterations | Curriculum (`CURRICULUM` in `common/config.py`) |
|---|---|---|
| FG, Circle, Until | 2500 | one stage |
| GF | 2000 | one stage |
| RandA | 6000 | ω = 0 / 0.1 / 0.5 rad/s (3000 / 2000 / 1000 iterations) |
| Maze | 2000 | 0 / 1 / 2 moving obstacles (1000 / 500 / 500 iterations) |

For RandA, `RL_GOAL_AT_CENTER = True` (released setting) trains the high level with G3 fixed at the center of its orbit,
and the low level follows the real motion of G3; set it to `False` to train the high level on the moving goal.

## Tuning

All parameters are in `<Task>_example/common/config.py` (class `Cfg`, every parameter is commented). Changes to the
**low level** take effect in the next simulation; changes to the **high level** require retraining.

| Group | Parameters | Notes |
|---|---|---|
| MPPI | `K_MPPI`, `NOISE_SIGMA`, `TEMPERATURE`, `RL_HORIZON` | samples, exploration noise, temperature, horizon (RL steps; MPPI horizon = `RL_HORIZON` × `DT_RL`). `RL_HORIZON` can also be set with the environment variable `BILEVEL_RL_HORIZON`. |
| MPPI costs | `Q_POS`, `Q_VEL`, `R_CTRL`, `W_SAFE`, `W_CBF` | tracking of the RL reference, control effort, safety and funnel penalties (`W_SAFE` > `W_CBF`: rather late than unsafe) |
| Funnel | `FUNNEL_SLOPE`, `GOAL_R_MARGIN`, `FUNNEL_NEAR`, `UNTIL_MARGIN` | shrinking rate of the time-varying funnel, margin inside the goal, switch from geodesic to straight-line distance, keep-out margin of until-regions |
| Time allocation | `N_MCMC`, `N_WARMUP`, `MCMC_STEP`, `MCMC_TEMP`, `V_PLAN` | Critic-guided Metropolis-Hastings over arrival times; `V_PLAN` is the speed used for the feasibility constraints |
| PPO | `LR`, `BATCH_SIZE`, `PPO_EPOCHS`, `N_MINIBATCH`, `GAMMA`, `GAE_LAMBDA`, `CLIP_EPS`, `ENT_COEF`, `LOG_STD_MIN`, `HIDDEN` | full-batch updates with a small learning rate were the most stable |
| Rewards | `LAMBDA_DIST`, `LAMBDA_PROG`, `LAMBDA_HOLD`, `LAMBDA_DWELL`, `LAMBDA_SUCC`, `LAMBDA_INV`, `REWARD_SCALE` | distance to the current goal, sub-task completion, dwelling, success bonus, penalty after a violation |
| Training | `CURRICULUM`, `GOAL_GROW_TRAIN`, `SAFE_TRAIN_SLACK`, `START_NOISE`, `DR_*` | curriculum stages, goal enlargement and safety slack during training, start perturbation, domain randomization |

The Maze code is an earlier version of the same framework; a few parameters differ (e.g. no separate dwell tasks).

**Changing the scene or the task.** Edit `config/env_room.yaml` and retrain:

- `room`, `start` / `start_range`, `obstacles` (boxes and vertical cylinders), `moving_obstacles` (Maze);
- `goals`: sphere (`center`, `radius`) or box (`center`, `size`), with optional `time_window`, `dwell`, `until`,
  and `motion` (moving goal on a circle: `radius`, `omega`, `phase`);
- `task`: default `dwell`, `horizon` of the specification, `timeout`, `robot_radius`; GF writes its recurring
  specification as a formula tree (`task.formula`).

The policy does not observe obstacle or goal positions, so a model only works in the scene it was trained in;
adding or removing goals changes the network input size.

## ROS 2 simulation

FG, Circle, GF, Until and RandA also run as a ROS 2 node with the MAVROS / PX4 offboard interface. The quadrotor and
the flight controller are emulated by `ros2/fake_fcu.py`.

```bash
sudo apt install ros-humble-desktop ros-humble-mavros-msgs
source /opt/ros/humble/setup.bash
conda activate stl
cd Circle_example
ros2 launch ros2/bilevel_mavros.launch.py                 # with RViz2
ros2 launch ros2/bilevel_mavros.launch.py fake_dr:=true    # with actuation lag, bias and noise
```

The node first warms up JAX, then the emulated flight controller switches to OFFBOARD and the task starts. Press
Ctrl+C to stop; the run is saved to `results/ros2/run_<time>.npz` and evaluated in the background (STL robustness,
time allocation, control cycle). All launch arguments are listed at the top of `ros2/bilevel_mavros.launch.py`.

## Repository structure

```
Drone/
├── record_sim_videos.py     # Python simulation of all tasks → results/data (raw CSV/JSON) → plot_script.py
├── plot_script.py           # figures (PDF) from results/data: robustness, goal distance + time table,
│                            #   control cycle, 3D trajectory, training curves, ablation curves
├── ablation_script.py       # ablation figures (success rate, ρ, completion time, clearance, paths)
├── 20_task_statistic.py     # multi-seed statistics (success rate, ρ, control cycle, time allocation)
├── requirements.txt
├── assets/                  # images and videos used in this README
├── results/                 # seed-0 data and figures, reference statistics and ablation figures
└── <Task>_example/          # FG, Circle, GF, Until, RandA, Maze (same structure)
    ├── config/env_room.yaml # scene and STL task
    ├── RLtrain/             # high level: PPO training (train.py), environment, networks,
    │                        #   time sampling (MCMC, elite buffer), STL evaluator
    ├── MPPI/mppi.py         # low level: MPPI (JAX)
    ├── common/              # config (Cfg), scene geometry, bi-level controller, evaluation, sensors
    ├── models/<run>/        # pretrained policy (policy.npz, meta.json, scene.yaml, history.json)
    ├── rlmppi.py            # Python closed-loop simulation + plots / video
    ├── ros2/                # ROS 2 node, emulated flight controller, launch file, RViz2 config (not in Maze)
    └── scripts/             # 3D plotting, run analysis, curriculum stages for the ablation
```

## Troubleshooting

- **JAX does not find the GPU**: check `nvidia-smi` and that the driver supports CUDA 12; `jax[cuda12]` brings its own
  CUDA libraries.
- **First control cycles are slow**: the first call compiles MPPI with `jit`; it is excluded from the timing statistics.
- **Videos fail**: `pip install pyvista` and install `ffmpeg`.

## Citation

If you use this code, please cite our paper (the BibTeX entry will be added after publication).

## Acknowledgements

The bi-level structure (RL time allocation + MPPI with time-varying constraints) builds on
[STL-BiNPI: A Bi-Level Neural-guided Path Integral Framework for Real-Time Full-Horizon Signal Temporal Logic](https://github.com/luoyushuang11/A-Bi-Level-Neural-guided-Path-Integral-Framework);
comments mentioning "STL-BiNPI maze_example" and "ra_example" refer to its examples.
