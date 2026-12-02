# GF (model gf1, 1 seed(s))

## Robustness

- success rate (STL ρ > 0): **100.0%** (1/1); by task-manager logic: 100.0%
- ρ: mean 0.036 ± 0.000, median 0.036, min 0.036, max 0.036 (nan 0 times)
- runs with collisions: 0; minimum obstacle distance over all runs 0.196 m (robot_radius 0.16 m)

| sub-formula | mean ρ | min ρ |
|---|---|---|
| safety | 0.036 | 0.036 |
| G1 | 0.059 | 0.059 |

## Control cycle (budget 20 ms, without step 0 (warm-up) of each run)

- 2599 steps: mean 1.99 ms, largest p99 over runs 2.88 ms, max 3.46 ms; above 20 ms: **0 steps (0.000%)**
- maximum per part: high-level RL rollout 0.96 ms, MPPI 2.77 ms
- Critic + MCMC time selection (once at task start, not inside the control cycle): mean 2.3 ms, max 2.3 ms
- step 0 of the first run (incl. JIT compilation): 140 ms

## Time allocation (Critic-selected times vs. actual dwell start / arrival times)

| goal | Critic t_k mean ± std (s) | completed | in time window | mean deviation (s) | mean / max abs. deviation (s) |
|---|---|---|---|---|---|
| G1.1 | 6.38 ± 0.00 | 1/1 | 1/1 | +0.018 | 0.018 / 0.018 |
| G2.1 | 8.96 ± 0.00 | 1/1 | 1/1 | +0.016 | 0.016 / 0.016 |
| G1.2 | 14.00 ± 0.00 | 1/1 | 1/1 | +0.015 | 0.015 / 0.015 |
| G2.2 | 16.47 ± 0.00 | 1/1 | 1/1 | +0.011 | 0.011 / 0.011 |
| G1.3 | 22.00 ± 0.00 | 1/1 | 1/1 | +0.019 | 0.019 / 0.019 |
| G2.3 | 24.88 ± 0.00 | 1/1 | 1/1 | +0.019 | 0.019 / 0.019 |
| G1.4 | 30.00 ± 0.00 | 1/1 | 1/1 | +0.020 | 0.020 / 0.020 |
| G2.4 | 32.79 ± 0.00 | 1/1 | 1/1 | +0.005 | 0.005 / 0.005 |

## Runs

| seed | result | ρ | min obstacle distance (m) | G1.1 Critic→actual (s) | G2.1 Critic→actual (s) | G1.2 Critic→actual (s) | G2.2 Critic→actual (s) | G1.3 Critic→actual (s) | G2.3 Critic→actual (s) | G1.4 Critic→actual (s) | G2.4 Critic→actual (s) | cycle mean / max (ms) | >20ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | SUCCESS | 0.036 | 0.196 | 6.38 → 6.40 | 8.96 → 8.98 | 14.00 → 14.02 | 16.47 → 16.48 | 22.00 → 22.02 | 24.88 → 24.90 | 30.00 → 30.02 | 32.79 → 32.80 | 1.99 / 3.46 | 0 |
