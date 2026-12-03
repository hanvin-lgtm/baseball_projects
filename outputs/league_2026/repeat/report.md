# Repeating a pitch type (2026)

Expected outcomes come from the league model **without** previous-pitch features, cross-fitted (trained on half the games, predicting the other half). Effects are repeated pitches minus non-repeated pitches, beyond what each pitch's own type, velo, movement, location, count and batter predict. Run values are from the pitcher's side (+ = good for the pitcher). **RV (mix)** uses the shift in outcomes (balls, strikes, whiffs, fouls, contact) and is the less noisy measure; **RV (total)** also includes contact quality.

176,401 repeated pitches (33.3% of pitches with a previous pitch), 353,159 non-repeated.

## Overall

| metric | effect | 95% CI (bootstrap by game) |
|---|---|---|
| Swing rate | +0.21 pp | +0.00 to +0.42 |
| Called-strike rate | +0.10 pp | -0.05 to +0.25 |
| Ball rate | -0.31 pp | |
| Whiff rate (per pitch) | +0.79 pp | |
| Foul rate | +0.12 pp | |
| In-play rate | -0.70 pp | |
| Run value per 100 repeats (mix) | +0.163 | +0.115 to +0.209 |
| Run value per 100 repeats (total) | +0.265 | +0.131 to +0.396 |

Scale: a team throws ~5,880 repeated pitches per season, so the observed edge adds up to about +9.6 runs per team-season (mix) or +15.6 (total). That is what repeats earned beyond expectation, **not** what a team would gain by repeating more: see caveats.

![](outcome_shift.png)

### Controls (residual = actual - expected, pp; should be near 0 for first pitches and non-repeats)

| group | pitches | ball | called_strike | whiff | foul | in_play | swing | res_mix | res_total |
|---|---|---|---|---|---|---|---|---|---|
| first pitches | 182671.000 | -0.024 | 0.004 | -0.011 | 0.063 | -0.032 | 0.020 | -0.001 | 0.033 |
| non-repeats | 353159.000 | 0.007 | 0.011 | -0.172 | 0.073 | 0.080 | -0.018 | -0.035 | -0.065 |
| repeats | 176401.000 | -0.303 | 0.110 | 0.619 | 0.189 | -0.616 | 0.192 | 0.127 | 0.200 |

## By pitch type

| pt | repeats | swing% (repeats) | swing (pp) | called K (pp) | ball (pp) | whiff (pp) | foul (pp) | in play (pp) | RV/100 (mix) | ± SE | RV/100 (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FF | 67468 | 53.77 | -1.70 | 0.97 | 0.73 | 0.50 | -0.10 | -2.10 | 0.22 | 0.04 | 0.44 |
| SI | 29461 | 51.36 | -0.09 | 0.01 | 0.08 | -0.19 | 0.24 | -0.14 | -0.13 | 0.05 | -0.21 |
| SL | 22608 | 54.61 | 1.65 | -0.33 | -1.32 | 1.64 | 0.29 | -0.28 | 0.30 | 0.07 | 0.34 |
| CH | 16623 | 56.24 | 2.36 | -0.72 | -1.64 | 2.22 | 0.28 | -0.14 | 0.40 | 0.07 | 0.46 |
| ST | 13459 | 51.56 | 1.31 | -0.18 | -1.13 | 1.51 | -0.20 | 0.00 | 0.19 | 0.09 | 0.59 |
| FC | 9993 | 54.97 | 0.74 | -0.78 | 0.04 | -0.37 | -0.16 | 1.28 | -0.27 | 0.09 | -0.47 |
| CU | 6639 | 48.31 | 1.23 | -0.99 | -0.24 | 0.54 | 0.90 | -0.21 | 0.15 | 0.12 | 0.21 |
| FS | 5868 | 57.87 | 3.50 | -0.68 | -2.81 | 2.26 | 1.20 | 0.03 | 0.49 | 0.13 | 0.89 |
| KC | 2095 | 52.55 | 0.62 | 0.70 | -1.32 | 0.66 | -0.66 | 0.61 | 0.35 | 0.24 | 0.59 |
| OTH | 1415 | 50.88 | 2.40 | -0.34 | -2.06 | 0.85 | -0.13 | 1.68 | -0.07 | 0.51 | -0.07 |
| SV | 772 | 47.28 | 1.34 | 0.12 | -1.46 | 1.28 | 0.68 | -0.62 | 0.12 | 0.38 | 0.50 |

## By count

| count | repeats | swing% (repeats) | swing (pp) | called K (pp) | ball (pp) | whiff (pp) | foul (pp) | in play (pp) | RV/100 (mix) | ± SE | RV/100 (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 30757 | 51.19 | 0.49 | 0.09 | -0.58 | 0.93 | -0.32 | -0.12 | 0.11 | 0.03 | 0.20 |
| 1-0 | 27137 | 43.25 | 0.01 | 0.05 | -0.06 | 0.08 | -0.09 | 0.03 | -0.01 | 0.03 | -0.22 |
| 1-1 | 22969 | 56.21 | 0.08 | 0.54 | -0.62 | 1.03 | -0.00 | -0.94 | 0.19 | 0.04 | 0.42 |
| 0-2 | 17133 | 53.07 | 1.49 | -0.44 | -1.05 | 0.99 | 0.83 | -0.32 | 0.14 | 0.08 | 0.10 |
| 2-0 | 8167 | 39.98 | -0.16 | 0.04 | 0.12 | 0.34 | 0.20 | -0.69 | -0.04 | 0.07 | 0.17 |
| 2-1 | 11066 | 58.49 | 0.11 | -0.14 | 0.03 | 0.87 | -0.02 | -0.75 | 0.07 | 0.07 | -0.05 |
| 1-2 | 20752 | 59.15 | 0.29 | 0.07 | -0.35 | 1.55 | 0.12 | -1.38 | 0.46 | 0.08 | 0.75 |
| 3-0 | 3556 | 6.72 | -0.80 | 1.07 | -0.27 | -0.19 | -0.66 | 0.05 | 0.04 | 0.10 | 0.63 |
| 3-1 | 6393 | 52.67 | 0.07 | -0.43 | 0.36 | -0.17 | 0.23 | 0.01 | -0.13 | 0.13 | -0.29 |
| 2-2 | 15799 | 64.63 | -0.12 | 0.36 | -0.24 | 1.32 | 0.37 | -1.81 | 0.59 | 0.11 | 0.90 |
| 3-2 | 12672 | 71.13 | -0.24 | -0.03 | 0.28 | 0.18 | 0.98 | -1.40 | -0.05 | 0.18 | -0.04 |

![](swing_by_pitch_count.png)

![](rv_by_pitch_count.png)

## By previous pitch result

| prev_result | repeats | swing% (repeats) | swing (pp) | called K (pp) | ball (pp) | whiff (pp) | foul (pp) | in play (pp) | RV/100 (mix) | ± SE | RV/100 (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ball | 79274 | 49.99 | -0.47 | 0.39 | 0.08 | 0.76 | -0.07 | -1.16 | 0.21 | 0.03 | 0.35 |
| called_strike | 34610 | 54.48 | 0.10 | 0.07 | -0.17 | 1.06 | -0.35 | -0.61 | 0.16 | 0.05 | 0.52 |
| foul | 36960 | 58.51 | 0.56 | -0.02 | -0.55 | -0.31 | 0.46 | 0.41 | -0.07 | 0.06 | -0.26 |
| whiff | 25557 | 55.63 | 2.70 | -1.11 | -1.59 | 2.14 | 1.17 | -0.61 | 0.29 | 0.07 | 0.19 |

## By where the repeat went (distance from the previous pitch at the plate)

| spot | repeats | swing% (repeats) | swing (pp) | called K (pp) | ball (pp) | whiff (pp) | foul (pp) | in play (pp) | RV/100 (mix) | ± SE | RV/100 (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Same spot (<6 in) | 20894 | 64.97 | 1.69 | -0.53 | -1.16 | 0.17 | 1.44 | 0.08 | -0.03 | 0.06 | -0.06 |
| Nearby (6-12 in) | 47705 | 61.22 | 0.65 | -0.01 | -0.64 | 0.77 | 0.48 | -0.60 | 0.14 | 0.04 | 0.31 |
| Moved (12+ in) | 107802 | 47.81 | -0.27 | 0.27 | 0.00 | 0.92 | -0.30 | -0.89 | 0.21 | 0.03 | 0.31 |

## By streak length

| streak | repeats | swing% (repeats) | swing (pp) | called K (pp) | ball (pp) | whiff (pp) | foul (pp) | in play (pp) | RV/100 (mix) | ± SE | RV/100 (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2nd in a row | 131199 | 52.23 | 0.12 | 0.15 | -0.27 | 0.82 | -0.14 | -0.56 | 0.17 | 0.03 | 0.25 |
| 3rd in a row | 31878 | 55.86 | 0.39 | 0.15 | -0.54 | 0.90 | 0.57 | -1.08 | 0.20 | 0.05 | 0.33 |
| 4th+ in a row | 13324 | 60.02 | 0.66 | -0.56 | -0.10 | 0.24 | 1.55 | -1.13 | -0.03 | 0.09 | 0.25 |

## Fastballs vs. breaking/offspeed

| fb_group | repeats | swing% (repeats) | swing (pp) | called K (pp) | ball (pp) | whiff (pp) | foul (pp) | in play (pp) | RV/100 (mix) | ± SE | RV/100 (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Breaking/offspeed | 69479 | 53.86 | 1.79 | -0.45 | -1.34 | 1.60 | 0.31 | -0.12 | 0.29 | 0.04 | 0.45 |
| Fastballs (FF/SI/FC) | 106922 | 53.22 | -0.95 | 0.51 | 0.44 | 0.21 | -0.01 | -1.14 | 0.07 | 0.03 | 0.14 |

![](rv_by_context.png)

## The three pitchers (small samples)

| pitcher | repeats | swing% (repeats) | swing (pp) | called K (pp) | ball (pp) | whiff (pp) | foul (pp) | in play (pp) | RV/100 (mix) | ± SE | RV/100 (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Yamamoto, Yoshinobu | 359 | 56.27 | 2.33 | -1.97 | -0.36 | 1.16 | 2.68 | -1.51 | -0.13 | 0.43 | 2.12 |
| Skubal, Tarik | 460 | 57.83 | -1.87 | 1.29 | 0.57 | 0.16 | 3.46 | -5.48 | 0.40 | 0.45 | 1.42 |
| Skenes, Paul | 739 | 56.02 | -1.04 | 1.06 | -0.02 | 1.42 | -0.64 | -1.82 | 0.12 | 0.38 | -0.52 |

## Caveats

- **Selection.** Pitchers and catchers choose when to repeat, often after seeing the hitter is late or fooled (the effect is largest after a whiff). The model knows the hitter's season tendencies, not how he looks today, so part of the edge is good choices rather than an effect of repeating itself.
- **Not causal.** "Repeat more" is not supported; "these repeat situations work" is.
- **Per-pitcher numbers** are a few hundred pitches each and within noise.
