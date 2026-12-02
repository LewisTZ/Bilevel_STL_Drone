"""
Global parameters of the bi-level controller (shared by RL training, Python simulation and the ROS node)
Scene geometry (room, obstacles, goals, time windows, dwell times) is read from config/env_room.yaml, see scene.py
"""
import math
import os

# scene file (located relative to this file)
SCENE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "env_room.yaml")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")


def run_dir(run=None):
    return os.path.join(MODEL_DIR, run) if run else MODEL_DIR


def scene_for_model(model_dir):
    p = os.path.join(model_dir, "scene.yaml")
    return p if os.path.exists(p) else SCENE_FILE


class Cfg:
    # ---------------- high-level RL ----------------
    DT_RL = 0.2            # RL step (s), 5 Hz
    A_MAX = 1.5            # acceleration bound (m/s^2) corresponding to the action [-1,1]^3
    V_MAX = 1.0            # speed limit (m/s), the norm is clipped
    # Amount by which goal regions are enlarged during RL training (m): a spherical goal with r=0.15 counts as reached within 0.5 m during training. The vehicle must be inside the goal exactly at step t_k
    # for the task to count (time_match); with a too small region random exploration almost never hits it and the policy hovers ~0.5 m outside the goal;
    # precise arrival is guaranteed by the low-level MPPI funnel (which shrinks to the real region at t_k); deployment and STL evaluation still use the sizes in the yaml
    GOAL_GROW_TRAIN = 0.0
    # The high-level RL sees moving goals as static at the orbit center ((R, ω) = (0, 0) in every curriculum stage). The policy does not observe goal positions anyway (as in ra_example),
    # so it cannot know the phase or angular velocity of a moving goal, and the orbit center minimizes the expected distance; the true position is only given to the low level (MPPI funnel, dwell reference, arrival check),
    # just as the MPPI CBF uses the goal position directly in the examples. Stored in the model's meta.json; at deployment the RL reference rollout and arrival-time selection use the center (False for old models)
    RL_GOAL_AT_CENTER = True
    # Geodesic distance to moving goals: take GEO_PHASES phase points along the orbit and compute a geodesic distance table to each (goal region at that point);
    # queries interpolate linearly between the two tables adjacent to the goal's current phase (16 phases: about 0.39 m between neighboring points for R = 1 m).
    # Within GEO_NEAR of the goal surface the straight-line distance to the current goal is used (the orbit is 0.6 m from obstacles, so straight line = geodesic in this range)
    GEO_PHASES = 16
    GEO_NEAR = 0.3
    # Safety distance during RL training is derived from robot_radius in env_room.yaml (Scene.r_safe_train):
    #   to pillars > robot_radius - SAFE_TRAIN_SLACK, to walls / floor / ceiling additionally minus WALL_BONUS_TRAIN
    #   for robot_radius = 0.2 these are 0.15 m and 0.1 m. Training is slightly relaxed; final safety is guaranteed by MPPI with robot_radius
    SAFE_TRAIN_SLACK = 0.05
    WALL_BONUS_TRAIN = 0.05

    # Augmented state (as [phys, tau, p_prev, p, r, chi] in maze/ra/overtake_example):
    #   [px,py,pz, vx,vy,vz, tau, p_prev, p, r, chi]
    #   task sequence: one "reach Gk" task per goal (F, point constraint); a goal with dwell in the yaml is followed by a "stay in Gk" task
    #             (G_[0,dwell], only the distance to the goal matters, not the speed). E.g. with a dwell at G3: [reach G1, reach G2, reach G3, stay G3]
    #             (see Scene.n_tasks / task_goal / task_dwell)
    #   tau: RL time step; p: index of the current task (0..n_tasks, n_tasks = all done); p_prev: p of the previous step (= p - 1 right after completing a task);
    #   r: certificate of the current task (TGPO): 0 not satisfied, 1 dwell task being satisfied (staying, dwell not yet complete), 2 just completed (reset in the next step);
    #   chi: safety flag (permanently 0 after a collision or entering an until-goal too early)
    # note: IDX_P is the position (naming kept from this project); the task index is IDX_PROG
    IDX_P = slice(0, 3)
    IDX_V = slice(3, 6)
    IDX_PHYS = slice(0, 6)
    IDX_TAU = 6
    IDX_P_PREV = 7
    IDX_PROG = 8
    IDX_R = 9
    IDX_CHI = 10
    AUG_DIM = 11           # dimension of the augmented state
    ACT_DIM = 3            # action: 3D acceleration

    # observation normalization
    POS_SCALE = 5.0
    VEL_SCALE = 1.0

    # reward weights (as in STL-BiNPI maze_example/RLtrain/config.py)
    LAMBDA_DIST = 0.3     # cost because of distance to current goal
    LAMBDA_PROG = 150.0     # finish one reach task
    # The dwell-task reward is computed separately: LAMBDA_HOLD per consecutive step of dwelling (only obtainable within [t_k+1, t_k+dwell], at most dwell steps in total,
    # so it cannot be farmed), plus LAMBDA_DWELL when the dwell is complete. A dwell that breaks off can never be completed
    LAMBDA_HOLD = 2.0
    LAMBDA_DWELL = 20.0
    LAMBDA_SUCC = 20.0     # all done and safe
    LAMBDA_INV = -3.0      # chi = 0, then punish every step
    # Altitude keeping: -LAMBDA_ALT * max(0, |z - z_ref| - ALT_TOL) per step. z_ref = ALT_REF, or the height of the current task's goal center if None
    # (i.e. keep 1 m when all goals are at z = 1.0); no penalty within ALT_TOL, leaving room for obstacle avoidance / domain randomization. LAMBDA_ALT = 0 disables it
    LAMBDA_ALT = 1.0
    ALT_REF = None
    ALT_TOL = 0.1
    REWARD_SCALE = 0.01    # as in Maze: reward / 100 before computing GAE

    # PPO (as in ra_example: full-batch updates, small learning rate. Mini-batch multi-epoch updates + LR 3e-4 converged faster, but moved the parameters ~100x more per iteration than ra;
    # after learning (99% success) a single update pushed the actions into tanh saturation and the safety rate collapsed to 0%, see RA1)
    BATCH_SIZE = 512
    HIDDEN = (512, 512, 512)
    LR = 2e-4
    WEIGHT_DECAY = 0.1
    GRAD_NORM_CLIP = 0.5
    PPO_EPOCHS = 10
    N_MINIBATCH = 1        # full batch (512 episodes x T steps)
    GAMMA = 0.995
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    ENT_COEF = 0.001
    INIT_LOG_STD = -0.5
    # Lower bound of the action noise: log_std >= LOG_STD_MIN (std >= 0.08, about 0.12 m/s^2 after multiplying by A_MAX). With too small noise the PPO gradient w.r.t. the mean is ∝ 1/std^2
    # and one mini-batch update can break the policy (it once collapsed to 0% safety at 98% success). Only affects exploration in training; deployment uses the mean
    LOG_STD_MIN = -2.5

    # time-variable sampling (as in STL-BiNPI maze_example: uniform / MCMC / elite)
    N_MCMC = 500
    N_WARMUP = 200
    MCMC_STEP = 2.0        # proposal step (RL steps)
    MCMC_TEMP = 0.1       # temperature of the MH acceptance probability exp((V'-V)/T). Critic values differ by only ~0.1 over the feasible set;
                           # with T=1 (Maze's value) almost everything is accepted (close to a random walk); with T=0.02 the critic really guides the chain
    RATIO_UNI = 0.5
    RATIO_MCMC = 0.4
    START_NOISE = 0.1      # random perturbation of the start (m) (when the yaml has no start_range)
    START_CLEAR = 0.2      # random starts from start_range keep at least robot_radius + this value from obstacle surfaces (m)
    # Fraction of episodes starting from a mid-task state "just finished G1/G2". 0 = as in the examples, all start at the start: mid-task starts produce many "at G_k, leave immediately"
    # samples (p already incremented) that outweigh "at G_k, wait until t_k" (p not incremented), and the network learns to leave as soon as it reaches G_k (RA1: 0% arrival rate at G1)
    MIDSTART_RATIO = 0.0
    # Environment curriculum: each stage continues from the previous stage's network (network and optimizer kept, elite buffer cleared). Each entry:
    #   (number of leading curriculum obstacles in the yaml (those not marked fixed), (R, ω) of moving goals, iterations of this stage)
    #   (R, ω) overrides the orbit radius (m) and angular velocity (rad/s) of goals with motion in the yaml (the phase is taken from the yaml); R = 0 keeps the goal at the orbit center;
    #   None means use the yaml. Deployment (Python simulation, ROS) follows the yaml, so the last stage should be None
    #   the two-item form (n, iterations) is also accepted and equals following the yaml for moving goals
    # Previously: G3 on an R = 1 m orbit, three stages with ω = 0 / 0.1 / 0.5 rad/s (before: 0 / 0.05 / 0.1 from the yaml).
    # With RL_GOAL_AT_CENTER training does not use (R, ω) here (the RL sees G3 static at the center); they only serve as three scenes for batch evaluation
    CURRICULUM = [(0, (0.5, 0.5), 2500)]

    # Domain randomization: only applied to the RL training environment; the policy sees noisy observations, task/safety checks use the true state
    DR_ENABLE = True
    DR_ACC_LAG = (0.05, 0.2)   # range of the first-order lag time constant of the executed acceleration (s), random per episode (flight controller tracking delay)
    DR_ACC_BIAS = 0.2          # bound of the constant acceleration bias per episode (m/s^2) (wind, mass/thrust estimation error)
    DR_ACC_NOISE = 0.1         # acceleration noise σ per step (m/s^2) (air turbulence)
    DR_POS_NOISE = 0.02        # position observation noise σ (m)
    DR_VEL_NOISE = 0.05        # velocity observation noise σ (m/s)

    # ---------------- low-level MPPI ----------------
    DT_MPPI = 0.02         # 50 Hz
    # number of RL rollout steps (15 steps = 3 s); can be overridden with the environment variable BILEVEL_RL_HORIZON
    RL_HORIZON = int(os.environ.get("BILEVEL_RL_HORIZON", 15))
    N_MPPI = int(round(RL_HORIZON * DT_RL / DT_MPPI))   # MPPI prediction steps = RL rollout duration (150 steps, 3 s), as in STL-BiNPI maze_example
    K_MPPI = 512           # number of samples
    NOISE_SIGMA = 1.0      # acceleration noise (m/s^2)
    TEMPERATURE = 1.0      # lower bound of the temperature
    # Adaptive temperature λ = max(TEMPERATURE, TEMP_ADAPT × (cost of the TEMP_QUANTILE-best sample − minimum cost)). The cost is accumulated over the whole prediction,
    # so differences between samples grow with N (with fixed λ = 1 and N = 200 the softmax often keeps only 1-8 effective samples, the acceleration command jumps every cycle, 3/10 success in ROS);
    # setting the temperature from the cost gap among the ~10 best samples always gives them a noticeable weight, while samples violating safety cost orders of magnitude more and still get ~0 weight.
    # A quantile of 0.1 makes the temperature too soft: with N = 200 samples passing on both sides of an obstacle are averaged out and 3/10 stop halfway in Python simulation; 0.02 gives 10/10 for N = 50-200
    TEMP_ADAPT = 1.0       # 0 = fixed temperature TEMPERATURE (original approach)
    TEMP_QUANTILE = 0.02   # the 10th best of 512 samples
    R_CTRL = 0.1          # control cost
    Q_POS = 30.0           # position weight for tracking the RL reference
    Q_VEL = 3.0            # velocity weight
    W_CBF = 1e4            # penalty for violating the time-varying funnel (arrival-time constraint)
    W_SAFE = 1e5           # penalty for violating static safety (obstacles / walls), one order above the funnel: when they conflict, arrive late rather than collide
    FUNNEL_NEAR = 0.15     # closer than this to the goal surface the funnel uses the straight-line distance (accuracy), farther the geodesic distance (around obstacles)
    V_PLAN = 0.8           # average flight speed assumed when selecting arrival times (m/s), for the feasibility constraint
    # the vehicle safety radius is not set here: see task.robot_radius in config/env_room.yaml (Scene.robot_radius)
    FUNNEL_SLOPE = 1     # shrinking rate of the time-varying CBF funnel (m/s)
    GOAL_R_MARGIN = 0.03   # end of the funnel = goal region shrunk inwards by this margin
    UNTIL_MARGIN = 0.05    # until constraint: before an until-goal is due, the vehicle center keeps at least this distance from its surface (weight as W_SAFE)

    # ---------------- ablation ----------------
    # Controller mode (BilevelController(mode=...)): full = bi-level; rl = high level only: Critic + MCMC select arrival times, the policy's acceleration
    # is held for DT_RL and executed directly, without MPPI; mppi = low level only, like ra_example/MPPI: no network, no reference tracking,
    # only control cost + time-varying funnel + safety, with arrival times set by hand to end of time window − dwell − ABL_MPPI_MARGIN
    # (hovering on the goal during dwell and on the last goal after completion is the low level's own logic, kept in both modes).
    # In RL-only mode the controller advances tasks with the training check (goals enlarged by GOAL_GROW_TRAIN); all three modes are evaluated with true sizes, see common/evaluation.py
    ABL_MPPI_MARGIN = 1.0  # MPPI only: margin between the arrival time and the end of the time window (s), so that a dwell ending exactly at the window end is not judged late
    ABL_HOLD_KP = 2.0      # RL only: PD gain for hovering on the last goal after completion (the task has succeeded; just to stay put)
    ABL_HOLD_KD = 2.8

    # ---------------- yaw (heading psi) ----------------
    # An RGB-D camera is mounted at the nose (79° horizontal FOV). The yaw rate omega is the 4th control of MPPI, nominal and not sampled (the RL neither outputs nor considers yaw):
    #   psi_{i+1} = psi_i + omega_i * dt, |omega| <= YAW_RATE_MAX
    #   cost W_YAW * max(0, |v_xy| - V_FREE) * max(0, cos(YAW_DEADBAND) - cos(psi - theta_v)) + R_YAW * omega^2
    #   theta_v: direction of the horizontal velocity. Penalized only when the horizontal speed exceeds V_FREE (max speed allowed without looking) and the velocity deviates from the nose by more than YAW_DEADBAND:
    #   MPPI turns early and slows down if it cannot turn in time. The weight is far below W_SAFE / W_CBF, so heading never causes a collision or late arrival
    #   nominal yaw (same for all samples; sampling around it with YAW_NOISE_SIGMA = 1 rad/s only added command jitter and was removed):
    #   desired heading as in EGO-Planner traj_server::calculate_yaw (the point YAW_LOOKAHEAD s ahead on the nominal trajectory),
    #   proportional tracking (time constant YAW_TRACK_TAU, limited to YAW_RATE_MAX); heading is held when the nominal horizontal speed is below YAW_HOLD_SPEED, recovering linearly up to V_FREE.
    #   The former full-rate tracking flipped the yaw command between ±π rad/s while hovering, causing translational disturbances of several m/s^2 in ROS (SO3 simulation)
    YAW_LOOKAHEAD = 1.0    # look-ahead time (s), as traj_server/time_forward in EGO
    YAW_RATE_MAX = 3.1416  # maximum yaw rate (rad/s), as YAW_DOT_MAX_PER_SEC in EGO
    YAW_MIN_DIST = 0.1     # keep the current heading when the look-ahead point is closer than this horizontally (m)
    YAW_TRACK_TAU = 0.3    # time constant of the proportional tracking of the nominal yaw (s): omega = error / tau (YAW_RATE_MAX only for errors > 54°)
    YAW_HOLD_SPEED = 0.15  # hold the heading when the maximum horizontal speed of the nominal trajectory within YAW_LOOKAHEAD does not exceed this (m/s); linear transition to normal tracking up to V_FREE
    V_FREE = 0.3           # maximum horizontal speed allowed without looking (m/s)
    YAW_DEADBAND = math.radians(40.0)   # FOV dead band (half angle): no penalty when the velocity deviates from the nose by at most 40° (camera half FOV ≈ 39.5°)
    # heading cost weight (unit cost: flying backwards at 1 m/s 0.85, at 90° 0.35). Measured blind-flight time (nose backwards at takeoff): 0 -> 0.30 s,
    # 10 -> 0.30 s (too small, MPPI does not slow down for it), 300 -> 0.20 s, 1000 -> 0.14 s, arrival times unchanged; still more than 30x below W_CBF
    W_YAW = 300.0
    R_YAW = 0.05           # yaw-rate cost: about 0.5 at omega = π
    YAW_TAU = 0.1          # first-order time constant (s) of the actual yaw following the command in the Python simulation
