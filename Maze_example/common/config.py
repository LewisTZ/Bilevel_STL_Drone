"""
Global parameters of the bi-level controller (shared by RL training, Python simulation and the ROS node)
Scene geometry (room, obstacles, goals, time windows, dwell times) is read from config/env_room.yaml, see scene.py
"""
import os

# scene file (located relative to this file)
SCENE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "env_room.yaml")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")


def run_dir(run=None):
    """Model directory: models/ without run, models/<run>/ with run (one per scene / experiment, never overwritten)"""
    return os.path.join(MODEL_DIR, run) if run else MODEL_DIR


def scene_for_model(model_dir):
    """Scene of a model: scene.yaml copied into the model directory at training time; config/env_room.yaml if missing (old models)"""
    p = os.path.join(model_dir, "scene.yaml")
    return p if os.path.exists(p) else SCENE_FILE


class Cfg:
    # ---------------- high-level RL ----------------
    DT_RL = 0.2            # RL step (s), 5 Hz
    A_MAX = 1.5            # acceleration bound (m/s^2) corresponding to the action [-1,1]^3
    V_MAX = 1.0            # speed limit (m/s), the norm is clipped
    V_STOP = 0.05          # speed below this counts as "dwelling" (RL logic)
    # precise arrival is guaranteed by the low-level MPPI funnel (which shrinks to the real region at t_k); deployment and STL evaluation still use the sizes in the yaml
    GOAL_GROW_TRAIN = 0.0
    # Safety distance during RL training is derived from robot_radius in env_room.yaml (Scene.r_safe_train):
    #   to pillars > robot_radius - SAFE_TRAIN_SLACK, to walls / floor / ceiling additionally minus WALL_BONUS_TRAIN
    #   for robot_radius = 0.2 these are 0.15 m and 0.1 m. Training is slightly relaxed; final safety is guaranteed by MPPI with robot_radius
    SAFE_TRAIN_SLACK = 0.05
    WALL_BONUS_TRAIN = 0.05

    # Augmented state (as [phys, tau, p_prev, p, r, chi] in maze/ra/overtake_example):
    #   [px,py,pz, vx,vy,vz, tau, p_prev, p, r, chi]
    #   tau: RL time step; p: index of the current goal (0..G, G = all done), incremented only on arrival at the right time as in the example;
    #   p_prev: p of the previous step (= p - 1 right after a goal is completed); r: certificate, 2 = just completed (cleared next step), else 0;
    #   chi: safety flag (permanently 0 after a collision or entering an until-goal too early)
    # The augmented state contains no information about moving obstacles: the initial phases dyn_s0 of each episode are passed to the env as episode parameters (like the domain randomization parameters),
    # used only for collision checks (as DYN_OBS_PARAMS used directly by the logic in maze_example)
    # note: IDX_P is the position (naming of this project); the goal index is IDX_PROG
    IDX_P = slice(0, 3)
    IDX_V = slice(3, 6)
    IDX_PHYS = slice(0, 6)
    IDX_TAU = 6
    IDX_P_PREV = 7
    IDX_PROG = 8
    IDX_R = 9
    IDX_CHI = 10
    AUG_DIM = 11           # dimension of the augmented state
    ACT_DIM = 3

    # observation normalization
    POS_SCALE = 5.0
    VEL_SCALE = 1.0

    # reward weights (as in STL-BiNPI maze_example/RLtrain/config.py)
    LAMBDA_DIST = 0.2      # cost because of distance to current goal
    LAMBDA_PROG = 200.0     # finish one goal
    LAMBDA_SUCC = 20.0     # all done and safe
    LAMBDA_INV = -3.0      # chi = 0, then punish every step
    REWARD_SCALE = 0.01    # as in Maze: reward / 100 before computing GAE

    # PPO (structure as in STL-BiNPI maze_example; mini-batch updates for faster convergence)
    BATCH_SIZE = 512
    HIDDEN = (512, 512, 512)
    LR = 3e-4
    WEIGHT_DECAY = 1e-4
    GRAD_NORM_CLIP = 0.5
    PPO_EPOCHS = 4
    N_MINIBATCH = 8
    GAMMA = 0.998   
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    ENT_COEF = 0.001       # was 0.01: in a large room with long episodes the return signal is weak and the entropy bonus keeps increasing the action noise (std 0.6 -> 0.8+)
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
    START_NOISE = 0.1      # random start perturbation (m)
    MIDSTART_RATIO = 0.5   # fraction of episodes starting from the mid-task state "just completed G1/G2"
    # Environment curriculum (as noballs -> 1balls -> 2balls of STL-BiNPI maze_example): each stage continues from the network of the previous stage
    # (first static curriculum obstacles of the yaml, first moving obstacles, iterations of this stage); all static obstacles are marked fixed, so the first item is 0
    # 2000 iterations in total: no moving obstacle 1000 -> add M1 500 -> add M2 (all) 500
    CURRICULUM = [(0, 0, 1000), (0, 1, 500), (0, 2, 500)]

    # Domain randomization: only applied to the RL training environment; the policy sees noisy observations, task/safety checks use the true state
    DR_ENABLE = True
    DR_ACC_LAG = (0.05, 0.2)   # range of the first-order lag time constant of the executed acceleration (s), random per episode (flight controller tracking delay)
    DR_ACC_BIAS = 0.2          # bound of the constant acceleration bias per episode (m/s^2) (wind, mass/thrust estimation error)
    DR_ACC_NOISE = 0.1         # acceleration noise σ per step (m/s^2) (air turbulence)
    DR_POS_NOISE = 0.02        # position observation noise σ (m)
    DR_VEL_NOISE = 0.05        # velocity observation noise σ (m/s)

    # ---------------- low-level MPPI ----------------
    DT_MPPI = 0.02         # 50 Hz
    RL_HORIZON = 15        # RL rollout steps (3 s)
    N_MPPI = int(round(RL_HORIZON * DT_RL / DT_MPPI))   # MPPI prediction steps = RL rollout duration (150 steps, 3 s), as in STL-BiNPI maze_example
    K_MPPI = 512           # number of samples
    NOISE_SIGMA = 1.0      # acceleration noise (m/s^2)
    TEMPERATURE = 1.0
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
    # keep each action for DT_RL and apply it directly, without MPPI (the RL never sees the moving obstacles); mppi = low level only, as ra_example/MPPI: no network,
    # no reference tracking, only control cost + time-varying funnel + safety constraints (incl. moving obstacles); arrival times set by hand to window end - dwell - ABL_MPPI_MARGIN
    # (hovering on the goal during dwell and on the last goal after completion is the low level's own logic, kept in both modes).
    # In RL-only mode the controller advances tasks with the training check (goals enlarged by GOAL_GROW_TRAIN); all three modes are evaluated with true sizes, see common/evaluation.py
    ABL_MPPI_MARGIN = 1.0  # MPPI-only: margin (s) of the arrival time before the window end, so that a slightly late arrival is not judged a timeout
    ABL_HOLD_KP = 2.0      # RL only: PD gain for hovering on the last goal after completion (the task has succeeded; just to stay put)
    ABL_HOLD_KD = 2.8

    # ---------------- yaw (heading) ----------------
    # as EGO-Planner traj_server::calculate_yaw: the nose points at the reference point YAW_LOOKAHEAD seconds ahead,
    # so that a forward depth camera (horizontal FOV 79 deg) sees the direction of motion. Yaw does not affect translation; the policy does not output yaw.
    # Proportional tracking (time constant YAW_TRACK_TAU, rate limit YAW_RATE_MAX); when the maximum horizontal reference speed within YAW_LOOKAHEAD is below YAW_HOLD_SPEED
    # the heading is held, recovering linearly up to V_FREE (same as RandA)
    YAW_LOOKAHEAD = 1.0    # look-ahead time (s), as traj_server/time_forward in EGO
    YAW_RATE_MAX = 3.1416  # maximum yaw rate (rad/s), as YAW_DOT_MAX_PER_SEC in EGO
    YAW_MIN_DIST = 0.1     # keep the current heading when the look-ahead point is closer than this horizontally (m)
    YAW_TRACK_TAU = 0.3    # proportional tracking time constant (s): omega = error / tau (YAW_RATE_MAX only for errors > 54 deg)
    YAW_HOLD_SPEED = 0.15  # heading is held while the maximum horizontal reference speed within YAW_LOOKAHEAD does not exceed this (m/s)
    V_FREE = 0.3           # normal tracking resumes at this reference speed (m/s)
    YAW_TAU = 0.1          # first-order time constant (s) of the actual yaw following the command in the Python simulation
