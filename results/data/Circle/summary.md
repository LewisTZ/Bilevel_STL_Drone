# Circle (model circle1, 1 seed(s))

## Robustness

- success rate (STL ρ > 0): **100.0%** (1/1); by task-manager logic: 100.0%
- ρ: mean 0.070 ± 0.000, median 0.070, min 0.070, max 0.070 (nan 0 times)
- runs with collisions: 0; minimum obstacle distance over all runs 0.230 m (robot_radius 0.16 m)

| sub-formula | mean ρ | min ρ |
|---|---|---|
| safety | 0.070 | 0.070 |
| G1 | 0.146 | 0.146 |
| G2 | 0.164 | 0.164 |

## Control cycle (budget 20 ms, without step 0 (warm-up) of each run)

- 1599 steps: mean 2.36 ms, largest p99 over runs 4.38 ms, max 5.89 ms; above 20 ms: **0 steps (0.000%)**
- maximum per part: high-level RL rollout 1.36 ms, MPPI 5.15 ms
- Critic + MCMC time selection (once at task start, not inside the control cycle): mean 76.7 ms, max 76.7 ms
- step 0 of the first run (incl. JIT compilation): 162 ms

## Time allocation (Critic-selected times vs. actual dwell start / arrival times)

| goal | Critic t_k mean ± std (s) | completed | in time window | mean deviation (s) | mean / max abs. deviation (s) |
|---|---|---|---|---|---|
| G1 | 4.01 ± 0.00 | 1/1 | 1/1 | +0.007 | 0.007 / 0.007 |
| G2 | 17.80 ± 0.00 | 1/1 | 1/1 | +0.004 | 0.004 / 0.004 |

## Runs

| seed | result | ρ | min obstacle distance (m) | G1 Critic→actual (s) | G2 Critic→actual (s) | cycle mean / max (ms) | >20ms |
|---|---|---|---|---|---|---|---|
| 0 | SUCCESS | 0.070 | 0.230 | 4.01 → 4.02 | 17.80 → 17.80 | 2.36 / 5.89 | 0 |
