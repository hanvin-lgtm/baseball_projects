# Sequencing by pitcher archetype

Residual models start from a base model with no previous-pitch information (cross-fitted by game) and are trained and tested inside the same base fold. Gains are held-out log-loss improvements in %, 95% CI from resampling games.

## Main tests

| test | rows | gain_pct | ci_low | ci_high |
|---|---|---|---|---|
| placebo vs base | 240359 | 0.101 | 0.078 | 0.125 |
| sequence vs base | 240359 | 0.332 | 0.297 | 0.368 |
| sequence vs placebo | 240359 | 0.232 | 0.198 | 0.268 |
| archetype changes sequence effects (interaction) | 240359 | 0.047 | 0.029 | 0.065 |
| four-seam axes change sequence effects (interaction) | 159137 | -0.035 | -0.056 | -0.017 |

Reading the interaction rows: positive means knowing the archetype (or the four-seam axes) makes the sequence features more useful, beyond what the archetype adds without them. A CI including 0 means sequence effects look the same across archetypes.

## Sequence value within each archetype

| group | pitchers | test_pitches | sequence_gain_pct | ci_low | ci_high | small_sample |
|---|---|---|---|---|---|---|
| 4-seam: slider + changeup (fastball-heavy) | 117 | 51112 | 0.316 | 0.242 | 0.386 | False |
| 4-seam: sinker + sweeper | 188 | 108025 | 0.313 | 0.268 | 0.361 | False |
| low slot sinker + slider | 4 | 1334 | 0.253 | -0.221 | 0.730 | True |
| mid slot sinker + curveball / sweeper | 88 | 48636 | 0.238 | 0.174 | 0.299 | False |
| mid slot cutter + sweeper | 39 | 18016 | 0.161 | 0.052 | 0.266 | False |
| low slot sinker + sweeper / changeup | 32 | 13236 | 0.156 | 0.026 | 0.278 | False |

![](sequence_value_by_archetype.png)

## Which sequence features matter, by archetype

% of that archetype's sequence gain lost when a feature group is shuffled (groups overlap, so columns can sum past 100%).

| feature_group | 4-seam: sinker + sweeper | 4-seam: slider + changeup (fastball-heavy) | low slot sinker + sweeper / changeup | mid slot cutter + sweeper | mid slot sinker + curveball / sweeper |
|---|---|---|---|---|---|
| Earlier at-bats this game (same pitch type seen) | 7 | 3 | 8 | -1 | 1 |
| Location change (prev location, dx, dz, plate separation) | 73 | 87 | 83 | 92 | 96 |
| Pitch-type pattern (prev type, same type, streak, 2 back) | 26 | 18 | 41 | 35 | 34 |
| Previous pitch result | 37 | 31 | 66 | 71 | 39 |
| Tunneling (separation at decision point) | 31 | 33 | 52 | 74 | 39 |
| Velocity / movement change | 37 | 44 | 37 | 14 | 43 |

![](importance_by_archetype.png)

## Interpretable effects (run value per 100 pitches, pitcher's view)

| group | effect | rv_per_100 | se | n_a | n_b |
|---|---|---|---|---|---|
| 4-seam: slider + changeup (fastball-heavy) | repeat pitch type vs not | 0.223 | 0.053 | 41750 | 60431 |
| 4-seam: slider + changeup (fastball-heavy) | moved 12+ in vs same spot (<6 in) | -0.138 | 0.099 | 71951 | 8789 |
| 4-seam: sinker + sweeper | repeat pitch type vs not | 0.218 | 0.039 | 63669 | 149967 |
| 4-seam: sinker + sweeper | moved 12+ in vs same spot (<6 in) | -0.165 | 0.066 | 150162 | 18403 |
| low slot sinker + slider | repeat pitch type vs not | -0.173 | 0.309 | 1391 | 1085 |
| low slot sinker + slider | moved 12+ in vs same spot (<6 in) | -0.326 | 0.584 | 1627 | 218 |
| mid slot sinker + curveball / sweeper | repeat pitch type vs not | 0.133 | 0.055 | 29694 | 66570 |
| mid slot sinker + curveball / sweeper | moved 12+ in vs same spot (<6 in) | -0.023 | 0.096 | 67403 | 8385 |
| mid slot cutter + sweeper | repeat pitch type vs not | -0.101 | 0.097 | 9685 | 24784 |
| mid slot cutter + sweeper | moved 12+ in vs same spot (<6 in) | 0.045 | 0.165 | 24054 | 3025 |
| low slot sinker + sweeper / changeup | repeat pitch type vs not | 0.116 | 0.105 | 9059 | 16090 |
| low slot sinker + sweeper / changeup | moved 12+ in vs same spot (<6 in) | 0.002 | 0.183 | 17441 | 2281 |

![](effects_by_archetype.png)
