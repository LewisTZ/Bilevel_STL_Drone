# FG (model fg1, 1 seed(s))

## Robustness

- success rate (STL ρ > 0): **100.0%** (1/1); by task-manager logic: 100.0%
- ρ: mean 0.044 ± 0.000, median 0.044, min 0.044, max 0.044 (nan 0 times)
- runs with collisions: 0; minimum obstacle distance over all runs 0.194 m (robot_radius 0.15 m)

| sub-formula | mean ρ | min ρ |
|---|---|---|
| safety | 0.044 | 0.044 |
| G1 | 0.064 | 0.064 |
| G2 | 0.047 | 0.047 |
| G3 | 0.179 | 0.179 |

## Control cycle (budget 20 ms, without step 0 (warm-up) of each run)

- 1599 steps: mean 2.38 ms, largest p99 over runs 4.64 ms, max 5.92 ms; above 20 ms: **0 steps (0.000%)**
- maximum per part: high-level RL rollout 1.61 ms, MPPI 4.84 ms
- Critic + MCMC time selection (once at task start, not inside the control cycle): mean 22.4 ms, max 22.4 ms
- step 0 of the first run (incl. JIT compilation): 136 ms

## Time allocation (Critic-selected times vs. actual dwell start / arrival times)

| goal | Critic t_k mean ± std (s) | completed | in time window | mean deviation (s) | mean / max abs. deviation (s) |
|---|---|---|---|---|---|
| G1 | 1.61 ± 0.00 | 1/1 | 1/1 | +0.214 | 0.214 / 0.214 |
| G2 | 8.06 ± 0.00 | 1/1 | 1/1 | +0.017 | 0.017 / 0.017 |
| G3 | 13.45 ± 0.00 | 1/1 | 1/1 | +0.007 | 0.007 / 0.007 |

## Runs

| seed | result | ρ | min obstacle distance (m) | G1 Critic→actual (s) | G2 Critic→actual (s) | G3 Critic→actual (s) | cycle mean / max (ms) | >20ms |
|---|---|---|---|---|---|---|---|---|
| 0 | SUCCESS | 0.044 | 0.194 | 1.61 → 1.82 | 8.06 → 8.08 | 13.45 → 13.46 | 2.38 / 5.92 | 0 |
