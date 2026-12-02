# Maze (model maze1, 1 seed(s))

## Robustness

- success rate (STL ρ > 0): **100.0%** (1/1); by task-manager logic: 100.0%
- ρ: mean 0.054 ± 0.000, median 0.054, min 0.054, max 0.054 (nan 0 times)
- runs with collisions: 0; minimum obstacle distance over all runs 0.325 m (robot_radius 0.20 m)

| sub-formula | mean ρ | min ρ |
|---|---|---|
| safety | 0.054 | 0.054 |
| G1 | 0.196 | 0.196 |
| G2 | 0.199 | 0.199 |
| G3 | 0.193 | 0.193 |
| G4 | 0.300 | 0.300 |
| until_G4 | 0.193 | 0.193 |

## Control cycle (budget 20 ms, without step 0 (warm-up) of each run)

- 4349 steps: mean 3.96 ms, largest p99 over runs 5.21 ms, max 9.81 ms; above 20 ms: **0 steps (0.000%)**
- maximum per part: high-level RL rollout 1.45 ms, MPPI 9.08 ms
- Critic + MCMC time selection (once at task start, not inside the control cycle): mean 32.3 ms, max 32.3 ms
- step 0 of the first run (incl. JIT compilation): 135 ms

## Time allocation (Critic-selected times vs. actual dwell start / arrival times)

| goal | Critic t_k mean ± std (s) | completed | in time window | mean deviation (s) | mean / max abs. deviation (s) |
|---|---|---|---|---|---|
| G1 | 21.23 ± 0.00 | 1/1 | 1/1 | +0.009 | 0.009 / 0.009 |
| G2 | 48.34 ± 0.00 | 1/1 | 1/1 | +0.004 | 0.004 / 0.004 |
| G3 | 70.98 ± 0.00 | 1/1 | 1/1 | +0.016 | 0.016 / 0.016 |
| G4 | 82.43 ± 0.00 | 1/1 | 1/1 | +0.009 | 0.009 / 0.009 |

## Runs

| seed | result | ρ | min obstacle distance (m) | G1 Critic→actual (s) | G2 Critic→actual (s) | G3 Critic→actual (s) | G4 Critic→actual (s) | cycle mean / max (ms) | >20ms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | SUCCESS | 0.054 | 0.325 | 21.23 → 21.24 | 48.34 → 48.34 | 70.98 → 71.00 | 82.43 → 82.44 | 3.96 / 9.81 | 0 |
