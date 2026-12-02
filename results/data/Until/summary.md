# Until (model until1, 1 seed(s))

## Robustness

- success rate (STL ρ > 0): **100.0%** (1/1); by task-manager logic: 100.0%
- ρ: mean 0.043 ± 0.000, median 0.043, min 0.043, max 0.043 (nan 0 times)
- runs with collisions: 0; minimum obstacle distance over all runs 0.203 m (robot_radius 0.16 m)

| sub-formula | mean ρ | min ρ |
|---|---|---|
| safety | 0.043 | 0.043 |
| G1 | 0.078 | 0.078 |
| G2 | 0.082 | 0.082 |
| G3 | 0.296 | 0.296 |
| until_G3 | 0.082 | 0.082 |

## Control cycle (budget 20 ms, without step 0 (warm-up) of each run)

- 2099 steps: mean 2.04 ms, largest p99 over runs 3.42 ms, max 4.78 ms; above 20 ms: **0 steps (0.000%)**
- maximum per part: high-level RL rollout 1.39 ms, MPPI 4.09 ms
- Critic + MCMC time selection (once at task start, not inside the control cycle): mean 32.9 ms, max 32.9 ms
- step 0 of the first run (incl. JIT compilation): 147 ms

## Time allocation (Critic-selected times vs. actual dwell start / arrival times)

| goal | Critic t_k mean ± std (s) | completed | in time window | mean deviation (s) | mean / max abs. deviation (s) |
|---|---|---|---|---|---|
| G1 | 4.28 ± 0.00 | 1/1 | 1/1 | +0.001 | 0.001 / 0.001 |
| G2 | 9.17 ± 0.00 | 1/1 | 1/1 | +0.015 | 0.015 / 0.015 |
| G3 | 13.65 ± 0.00 | 1/1 | 1/1 | +0.013 | 0.013 / 0.013 |

## Runs

| seed | result | ρ | min obstacle distance (m) | G1 Critic→actual (s) | G2 Critic→actual (s) | G3 Critic→actual (s) | cycle mean / max (ms) | >20ms |
|---|---|---|---|---|---|---|---|---|
| 0 | SUCCESS | 0.043 | 0.203 | 4.28 → 4.28 | 9.17 → 9.18 | 13.65 → 13.66 | 2.04 / 4.78 | 0 |
