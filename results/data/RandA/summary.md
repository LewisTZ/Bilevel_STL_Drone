# RandA (model randa1, 1 seed(s))

## Robustness

- success rate (STL ρ > 0): **100.0%** (1/1); by task-manager logic: 100.0%
- ρ: mean 0.025 ± 0.000, median 0.025, min 0.025, max 0.025 (nan 0 times)
- runs with collisions: 0; minimum obstacle distance over all runs 0.225 m (robot_radius 0.20 m)

| sub-formula | mean ρ | min ρ |
|---|---|---|
| safety | 0.025 | 0.025 |
| G1 | 0.259 | 0.259 |
| G2 | 0.231 | 0.231 |
| G3 | 0.261 | 0.261 |

## Control cycle (budget 20 ms, without step 0 (warm-up) of each run)

- 2449 steps: mean 2.30 ms, largest p99 over runs 3.87 ms, max 5.25 ms; above 20 ms: **0 steps (0.000%)**
- maximum per part: high-level RL rollout 1.12 ms, MPPI 4.44 ms
- Critic + MCMC time selection (once at task start, not inside the control cycle): mean 41.9 ms, max 41.9 ms
- step 0 of the first run (incl. JIT compilation): 168 ms

## Time allocation (Critic-selected times vs. actual dwell start / arrival times)

| goal | Critic t_k mean ± std (s) | completed | in time window | mean deviation (s) | mean / max abs. deviation (s) |
|---|---|---|---|---|---|
| G1 | 13.49 ± 0.00 | 1/1 | 1/1 | +0.013 | 0.013 / 0.013 |
| G2 | 23.91 ± 0.00 | 1/1 | 1/1 | +0.005 | 0.005 / 0.005 |
| G3 | 33.01 ± 0.00 | 1/1 | 1/1 | +0.012 | 0.012 / 0.012 |

## Runs

| seed | result | ρ | min obstacle distance (m) | G1 Critic→actual (s) | G2 Critic→actual (s) | G3 Critic→actual (s) | cycle mean / max (ms) | >20ms |
|---|---|---|---|---|---|---|---|---|
| 0 | SUCCESS | 0.025 | 0.225 | 13.49 → 13.50 | 23.91 → 23.92 | 33.01 → 33.02 | 2.30 / 5.25 | 0 |
