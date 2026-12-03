# League pitch sequencing model (2026)

Trained on 424,176 pitches before 2026-07-14, early-stopped on 61,025, tested on 228,865 pitches from 2026-08-01 on.

## Does the previous pitch add information?

Log-loss improvement of the model with sequence features over the same model without them, on the held-out test set. 95% CI from resampling games.

| group | target | pitches | improvement_pct | ci_low_pct | ci_high_pct |
|---|---|---|---|---|---|
| League, pitches with a previous pitch | all outcomes | 169828 | 0.001 | -0.074 | 0.080 |
| League, pitches with a previous pitch | whiff given swing | 90140 | -0.227 | -0.374 | -0.063 |
| League, 2-strike counts | all outcomes | 68913 | 0.010 | -0.117 | 0.148 |
| League, 2-strike counts | whiff given swing | 41377 | -0.170 | -0.414 | 0.079 |
| League, breaking/offspeed after a fastball | all outcomes | 40095 | -0.075 | -0.239 | 0.113 |
| League, breaking/offspeed after a fastball | whiff given swing | 20437 | 0.074 | -0.250 | 0.445 |
| League, fastball after breaking/offspeed | all outcomes | 37397 | -0.184 | -0.352 | -0.023 |
| League, fastball after breaking/offspeed | whiff given swing | 20587 | -0.267 | -0.618 | 0.083 |
| League, same pitch type repeated | all outcomes | 56954 | 0.334 | 0.193 | 0.468 |
| League, same pitch type repeated | whiff given swing | 30606 | -0.210 | -0.445 | 0.024 |
| Yamamoto, Yoshinobu | all outcomes | 645 | -0.025 | -1.490 | 1.697 |
| Yamamoto, Yoshinobu | whiff given swing | 343 | -0.798 | -3.484 | 1.647 |
| Skubal, Tarik | all outcomes | 679 | -0.162 | -1.195 | 1.155 |
| Skubal, Tarik | whiff given swing | 407 | -1.537 | -3.852 | 1.781 |
| Skenes, Paul | all outcomes | 574 | 0.611 | -0.501 | 1.422 |
| Skenes, Paul | whiff given swing | 301 | 0.962 | -0.865 | 2.445 |

Sequence features hold **15.4%** of total SHAP attribution (main effects + interactions). Contact model R² on test balls in play: 0.019.

Test-set calibration (share of pitches):

| outcome | actual | predicted |
|---|---|---|
| ball | 0.3609 | 0.3654 |
| called_strike | 0.1622 | 0.1603 |
| whiff | 0.1191 | 0.1180 |
| foul | 0.1831 | 0.1800 |
| in_play | 0.1747 | 0.1761 |

## Interactions involving the previous pitch (whiff)

| feature_a | feature_b | strength |
|---|---|---|
| Vertical location | Previous pitch type | 0.0130 |
| Prev. vertical location | Previous pitch type | 0.0108 |
| Pitch type | Previous pitch type | 0.0107 |
| Pitch type | Velo change | 0.0105 |
| Prev. vertical location | Velo change | 0.0104 |
| Velo change | Vertical loc. change | 0.0099 |
| Velocity | Previous pitch result | 0.0098 |
| Vertical location | Horizontal loc. change | 0.0093 |
| Velo vs. primary FB | Previous pitch type | 0.0088 |
| Same-side matchup | Horizontal loc. change | 0.0086 |
| Velo vs. primary FB | Vertical loc. change | 0.0082 |
| Pitch type | Prev. vertical location | 0.0081 |
| Vertical location | Vertical loc. change | 0.0080 |
| Pitch type | Separation at decision pt. | 0.0079 |
| Vertical location | Separation at decision pt. | 0.0079 |

![](interactions_whiff.png)

![](interaction_dependence.png)

## Pitcher plans

xRV = expected change in run expectancy from the pitcher's side, per 100 pitches (higher is better for the pitcher). The 2-pitch value adds the expected value of the best follow-up after each outcome. Only pitch/location combinations the pitcher actually throws are considered. Batter = league-average hitter.

Plans use the model **without** previous-pitch features, because the hold-out test found they add no predictive value. So the gain of a 2-pitch plan over greedy one-pitch picks comes from **count leverage** (which first pitch gets him to a count where his follow-up options are strongest), not from deception. Taking the best follow-up is slightly optimistic, more so in 2-strike counts where options differ most.

## Yamamoto

Arsenal used: FS, FF, FC, CU, SI, SL. 78 pitch type × location × batter-side options he throws at least 10 times.

### 0-0 count vs RHB

Greedy pick (best single pitch): **SI Down / Away**. Best two-pitch plan starts with **SI Down / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| SI Down / Away | 3.93 | 7.84 | 3.29 | SI Down / Away | SI Down / Away |
| FF Up / Away | 3.24 | 7.21 | 19.88 | SI Down / Away | SI Down / Away |
| SI Mid / Away | 3.32 | 7.03 | 3.91 | SI Down / Away | SI Down / Away |
| FF Mid / Away | 3.14 | 7.01 | 8.91 | SI Down / Away | SI Down / Away |
| SL Down / Away | 2.93 | 6.40 | 18.21 | SI Down / Away | SI Down / Away |

### 1-1 count vs RHB

Greedy pick (best single pitch): **SI Down / Away**. Best two-pitch plan starts with **FF Up / Away** (+0.17 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| FF Up / Away | 4.32 | 10.16 | 26.50 | SI Down / Away | SI Down / Away |
| SI Down / Away | 4.74 | 10.00 | 6.28 | SI Down / Away | SI Down / Away |
| FF Above zone / Middle | 3.68 | 9.74 | 39.02 | SI Down / Away | SI Down / Away |
| FF Above zone / In | 3.68 | 9.70 | 39.71 | SI Down / Away | SI Down / Away |
| FF Mid / Away | 3.63 | 9.19 | 13.89 | SI Down / Away | SI Down / Away |

**1-2 put-away vs RHB: SI Down / Away.** Best setups: FF Up / In, off plate; SL Down / Away; FF Up / Middle. Worst: CU Down / Middle; SI Down / Away. Spread between best and worst setup: 3.93 runs per 100 (full model; not supported by the hold-out test, so treat as a hypothesis).

### 0-0 count vs LHB

Greedy pick (best single pitch): **CU Mid / Away**. Best two-pitch plan starts with **FF Down / Away** (+0.01 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| FF Down / Away | 3.39 | 7.18 | 3.00 | FF Down / Away | CU Mid / Away |
| CU Mid / Away | 3.47 | 7.17 | 1.13 | FF Down / Away | CU Mid / Away |
| CU Down / Away | 3.39 | 6.98 | 3.80 | FF Down / Away | CU Mid / Away |
| FF Up / Away | 3.16 | 6.91 | 15.43 | FF Down / Away | CU Mid / Away |
| SI Up / In | 3.28 | 6.74 | 4.38 | FF Down / Away | CU Mid / Away |

### 1-1 count vs LHB

Greedy pick (best single pitch): **FF Down / Away**. Best two-pitch plan starts with **FF Down / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| FF Down / Away | 4.56 | 9.80 | 5.40 | FF Down / Away | FF Down / Away |
| FF Up / Away | 4.01 | 9.19 | 20.46 | FF Down / Away | FF Down / Away |
| FC Down / In, off plate | 3.50 | 9.00 | 25.69 | FF Down / Away | FF Down / Away |
| FF Above zone / Middle | 3.43 | 8.93 | 33.07 | FF Down / Away | FF Down / Away |
| FF Above zone / In | 2.79 | 8.30 | 29.99 | FF Down / Away | FF Down / Away |

**1-2 put-away vs LHB: FF Down / Away.** Best setups: FF Above zone / In; FF Up / In, off plate; FF Above zone / Middle. Worst: FC Down / In, off plate; FF Down / Away. Spread between best and worst setup: 3.75 runs per 100 (full model; not supported by the hold-out test, so treat as a hypothesis).

![](yamamoto_setup.png)

## Skubal

Arsenal used: FF, CH, SI, SL, CU. 63 pitch type × location × batter-side options he throws at least 10 times.

### 0-0 count vs RHB

Greedy pick (best single pitch): **SL Up / Away**. Best two-pitch plan starts with **SL Up / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| SL Up / Away | 3.90 | 7.89 | 8.15 | FF Down / Away | SI Up / In |
| FF Down / Away | 3.49 | 7.29 | 2.51 | FF Down / Away | SI Up / In |
| SI Up / In | 3.73 | 7.16 | 4.13 | FF Down / Away | SI Up / In |
| FF Up / Away | 3.44 | 7.15 | 13.96 | FF Down / Away | SI Up / In |
| CH Down / In | 3.13 | 7.03 | 8.63 | FF Down / Away | SI Up / In |

### 1-1 count vs RHB

Greedy pick (best single pitch): **SL Up / Away**. Best two-pitch plan starts with **SL Up / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| SL Up / Away | 4.63 | 10.66 | 15.96 | FF Down / Away | CH Down / Away |
| FF Down / Away | 4.54 | 10.56 | 4.53 | FF Down / Away | CH Down / Away |
| FF Up / Away | 3.50 | 9.25 | 19.72 | FF Down / Away | CH Down / Away |
| CH Down / In | 3.29 | 9.18 | 11.74 | FF Down / Away | CH Down / Away |
| CH Below zone / Away | 3.38 | 8.99 | 41.79 | FF Down / Away | CH Down / Away |

**1-2 put-away vs RHB: FF Down / Away.** Best setups: FF Above zone / In; FF Up / In, off plate; FF Above zone / In, off plate. Worst: SL Below zone / In; SL Below zone / In, off plate. Spread between best and worst setup: 5.21 runs per 100 (full model; not supported by the hold-out test, so treat as a hypothesis).

### 0-0 count vs LHB

Greedy pick (best single pitch): **SI Down / Away**. Best two-pitch plan starts with **SI Down / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| SI Down / Away | 4.00 | 7.78 | 2.39 | SI Down / Away | SI Up / Away |
| SI Up / Away | 3.91 | 7.67 | 4.94 | SI Down / Away | SI Up / Away |
| SI Mid / Away | 3.61 | 7.18 | 3.13 | SI Down / Away | SI Up / Away |
| FF Up / In | 3.23 | 6.59 | 15.88 | SI Down / Away | SI Up / Away |
| SI Up / In | 3.54 | 6.32 | 5.43 | SI Down / Away | SI Up / Away |

### 1-1 count vs LHB

Greedy pick (best single pitch): **SI Down / Away**. Best two-pitch plan starts with **SI Down / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| SI Down / Away | 4.48 | 9.68 | 4.72 | SI Down / Away | SI Down / Away |
| SI Up / Away | 3.94 | 9.00 | 8.96 | SI Down / Away | SI Down / Away |
| FF Up / In | 3.71 | 8.63 | 19.34 | SI Down / Away | SI Down / Away |
| FF Up / Middle | 2.90 | 8.04 | 23.01 | SI Down / Away | SI Down / Away |
| SI Up / In | 3.70 | 7.29 | 6.91 | SI Down / Away | SI Down / Away |

**1-2 put-away vs LHB: SI Down / Away.** Best setups: FF Mid / Middle; FF Up / Middle; FF Up / In. Worst: SI Down / Middle; SI Down / Away. Spread between best and worst setup: 2.83 runs per 100 (full model; not supported by the hold-out test, so treat as a hypothesis).

![](skubal_setup.png)

## Skenes

Arsenal used: FF, ST, CH, SI, FS, SL. 70 pitch type × location × batter-side options he throws at least 10 times.

### 0-0 count vs RHB

Greedy pick (best single pitch): **ST Up / Away**. Best two-pitch plan starts with **ST Up / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| ST Up / Away | 3.60 | 7.05 | 10.38 | FF Up / Away | ST Up / Away |
| FF Up / Away | 3.33 | 6.86 | 22.34 | FF Up / Away | ST Up / Away |
| ST Down / Away | 3.42 | 6.77 | 16.29 | FF Up / Away | ST Up / Away |
| ST Up / In | 3.14 | 6.63 | 6.62 | FF Up / Away | ST Up / Away |
| FF Mid / Away | 3.06 | 6.46 | 9.04 | FF Up / Away | ST Up / Away |

### 1-1 count vs RHB

Greedy pick (best single pitch): **ST Down / Away**. Best two-pitch plan starts with **FF Up / Away** (+0.57 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| FF Up / Away | 4.25 | 9.33 | 32.20 | FF Above zone / In | ST Down / Away |
| FF Above zone / In | 3.67 | 9.05 | 43.08 | FF Above zone / In | ST Down / Away |
| FF Above zone / Middle | 3.57 | 9.00 | 42.13 | FF Above zone / In | ST Down / Away |
| ST Up / Away | 4.28 | 8.88 | 17.35 | FF Above zone / In | ST Down / Away |
| ST Down / Away | 4.37 | 8.77 | 21.12 | FF Above zone / In | ST Down / Away |

**1-2 put-away vs RHB: FF Above zone / In.** Best setups: SI Up / In; SI Mid / In; SI Down / In. Worst: ST Up / Away; ST Below zone / Away, off plate. Spread between best and worst setup: 2.60 runs per 100 (full model; not supported by the hold-out test, so treat as a hypothesis).

### 0-0 count vs LHB

Greedy pick (best single pitch): **ST Up / Away**. Best two-pitch plan starts with **ST Up / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| ST Up / Away | 3.89 | 8.18 | 4.62 | ST Up / Away | ST Up / Away |
| ST Mid / Away | 3.51 | 7.59 | 4.38 | ST Up / Away | ST Up / Away |
| SL Mid / Away | 3.29 | 7.14 | 5.73 | ST Up / Away | ST Up / Away |
| FF Up / Away | 2.60 | 6.41 | 19.45 | ST Up / Away | ST Up / Away |
| CH Down / Away | 2.88 | 6.22 | 24.17 | ST Up / Away | ST Up / Away |

### 1-1 count vs LHB

Greedy pick (best single pitch): **ST Up / Away**. Best two-pitch plan starts with **ST Up / Away** (+0.00 runs per 100 over greedy).

| label | xRV/100 now | 2-pitch xRV/100 | whiff % | then, after a strike | then, after a ball |
|---|---|---|---|---|---|
| ST Up / Away | 5.16 | 9.83 | 12.51 | ST Up / Away | ST Up / Away |
| FF Above zone / Middle | 3.08 | 8.01 | 35.87 | ST Up / Away | ST Up / Away |
| ST Mid / Away | 3.80 | 7.76 | 8.78 | ST Up / Away | ST Up / Away |
| FF Above zone / In | 2.24 | 7.36 | 30.53 | ST Up / Away | ST Up / Away |
| CH Down / Away, off plate | 3.27 | 7.21 | 25.61 | ST Up / Away | ST Up / Away |

**1-2 put-away vs LHB: ST Up / Away.** Best setups: FF Above zone / In; FF Up / In; FF Mid / In. Worst: FF Down / Away; FS Down / Away, off plate. Spread between best and worst setup: 2.15 runs per 100 (full model; not supported by the hold-out test, so treat as a hypothesis).

![](skenes_setup.png)
