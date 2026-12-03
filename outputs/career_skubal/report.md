# Skubal: most effective pitch sequences (2020–2026)

15,011 pitches (regular season + postseason), 11,174 with a previous pitch in the at-bat.

**Value** = run value per 100 pitches of the pattern's last pitch, above the average pitch in the same count (pitcher's view; + is good). It blends the league model's estimate for exactly these pitches with his actual career results, trusting his results more as the sample grows (prior worth 288 pitches for pairs, 249 for triples, 282 for type-only pairs). It splits into **stuff** (the last pitch on its own), **seq (league)** (what the previous pitch adds, per the league model) and **his own** (how his results differ from what the league model expects). Locations are relative to the batter: height third of his zone (up/mid/down, extended outside it) and inside/away.

## Most effective 2-pitch sequences (all counts)

| pair | pitches | value | stuff | seq (league) | his own | raw actual | whiff% actual | whiff% model |
|---|---|---|---|---|---|---|---|---|
| FF mid-in  →  CH down-away | 40 | 3.39 | 3.93 | -0.56 | 0.03 | 3.60 | 25.00 | 26.75 |
| CH down-in  →  CH down-away | 72 | 3.21 | 2.68 | 0.15 | 0.37 | 4.69 | 45.83 | 28.22 |
| CH down-away  →  CH down-away | 217 | 3.03 | 2.36 | 0.34 | 0.33 | 3.47 | 35.94 | 27.24 |
| FF up-away  →  FF mid-away | 63 | 2.93 | 2.16 | 0.53 | 0.25 | 4.06 | 15.87 | 11.93 |
| CH up-away  →  CH down-away | 48 | 2.91 | 2.58 | 0.05 | 0.27 | 4.55 | 41.67 | 30.88 |
| SI mid-in  →  FF up-in | 31 | 2.84 | 2.42 | 0.06 | 0.37 | 6.24 | 32.26 | 18.77 |
| FF up-away  →  CH down-away | 127 | 2.63 | 2.29 | -0.59 | 0.93 | 4.74 | 37.01 | 20.35 |
| FF mid-away  →  FF mid-away | 27 | 2.49 | 1.95 | 0.40 | 0.14 | 4.03 | 14.81 | 12.52 |
| SI up-in  →  FF up-in | 54 | 2.47 | 2.00 | 0.14 | 0.33 | 4.25 | 24.07 | 18.21 |
| CU down-in  →  CH down-away | 29 | 2.44 | 2.09 | 0.24 | 0.11 | 3.58 | 34.48 | 23.90 |

![](top_pairs.png)

## 2-strike put-away sequences

| pair | pitches | value | stuff | seq (league) | his own | raw actual | whiff% actual | whiff% model |
|---|---|---|---|---|---|---|---|---|
| CH down-in  →  CH down-away | 47 | 3.57 | 2.94 | 0.22 | 0.41 | 6.09 | 40.43 | 25.05 |
| CH down-away  →  CH down-away | 158 | 3.22 | 2.61 | 0.40 | 0.21 | 3.60 | 29.11 | 25.30 |
| FF up-in  →  CH down-away | 69 | 2.68 | 3.29 | -0.92 | 0.31 | 3.98 | 28.99 | 21.60 |
| FF mid-away  →  CH down-away | 29 | 2.66 | 2.73 | -0.37 | 0.30 | 5.69 | 34.48 | 21.85 |
| FF up-away  →  CH down-away | 88 | 2.61 | 2.37 | -0.75 | 1.00 | 5.88 | 37.50 | 18.66 |
| SL down-in  →  CH down-away | 28 | 2.20 | 1.32 | 0.58 | 0.30 | 5.29 | 35.71 | 20.90 |
| FF up-in  →  SI up-in | 31 | 2.16 | 2.03 | -0.03 | 0.16 | 3.66 | 22.58 | 10.19 |
| CH mid-away  →  CH down-away | 26 | 2.04 | 1.35 | 0.24 | 0.45 | 7.04 | 42.31 | 19.42 |
| SI up-in  →  CH down-away | 31 | 1.90 | 2.65 | -0.78 | 0.03 | 2.18 | 19.35 | 17.30 |
| FF up-away  →  FF up-in | 63 | 1.84 | 1.53 | 0.09 | 0.21 | 2.83 | 20.63 | 16.93 |

![](top_pairs_two_strikes.png)

## Early-count sequences (0 or 1 strike)

| pair | pitches | value | stuff | seq (league) | his own | raw actual | whiff% actual | whiff% model |
|---|---|---|---|---|---|---|---|---|
| FF up-away  →  FF mid-away | 40 | 2.90 | 2.64 | 0.23 | 0.03 | 3.11 | 7.50 | 9.03 |
| CH down-in  →  CH down-away | 25 | 2.22 | 2.21 | 0.02 | -0.02 | 2.05 | 56.00 | 34.18 |
| CH down-away  →  CH down-away | 59 | 2.09 | 1.70 | 0.18 | 0.21 | 3.12 | 54.24 | 32.44 |
| SI up-in  →  FF up-in | 30 | 2.04 | 1.99 | 0.01 | 0.04 | 2.40 | 16.67 | 17.59 |
| FF up-away  →  CH down-away | 39 | 1.93 | 2.12 | -0.22 | 0.03 | 2.17 | 35.90 | 24.16 |
| CH down-away  →  SI up-in | 25 | 1.84 | 2.01 | -0.11 | -0.06 | 1.14 | 8.00 | 7.23 |
| CH up-away  →  CH down-away | 25 | 1.80 | 1.66 | 0.02 | 0.12 | 3.15 | 48.00 | 36.00 |
| FF up-away  →  FF up-in | 53 | 1.74 | 1.79 | -0.01 | -0.03 | 1.56 | 22.64 | 13.84 |
| SI up-in  →  SI up-in | 25 | 1.52 | 1.55 | -0.00 | -0.03 | 1.22 | 8.00 | 9.38 |
| SL mid-away  →  CH down-away | 27 | 1.50 | 1.30 | 0.00 | 0.20 | 3.66 | 51.85 | 30.94 |

## 3-pitch sequences

| triple | pitches | value | stuff | seq (league) | his own | raw actual | whiff% actual | whiff% model |
|---|---|---|---|---|---|---|---|---|
| SL → CH → CH down-away | 75 | 3.85 | 2.99 | 0.45 | 0.41 | 5.21 | 40.00 | 26.30 |
| SI → FF → CH down-away | 58 | 3.72 | 3.49 | -0.19 | 0.43 | 5.56 | 41.38 | 25.60 |
| FF → FF → CH down-away | 114 | 3.67 | 3.20 | -0.55 | 1.02 | 5.90 | 37.72 | 22.00 |
| SI → CH → CH down-away | 62 | 3.27 | 2.69 | 0.18 | 0.40 | 4.89 | 37.10 | 27.36 |
| FF → SI → FF up-in | 28 | 3.25 | 3.17 | 0.08 | 0.00 | 3.27 | 25.00 | 18.46 |
| FF → CH → CH down-away | 93 | 3.15 | 2.50 | 0.19 | 0.47 | 4.40 | 39.78 | 26.52 |
| CH → FF → FF mid-away | 28 | 2.74 | 1.87 | 0.68 | 0.19 | 4.42 | 21.43 | 12.72 |
| CH → CH → CH down-away | 61 | 2.63 | 2.27 | 0.44 | -0.09 | 2.28 | 26.23 | 25.89 |
| FF → SL → CH down-away | 50 | 2.59 | 2.01 | 0.20 | 0.39 | 4.52 | 40.00 | 26.01 |
| FF → CU → CH down-away | 31 | 2.48 | 2.12 | 0.25 | 0.10 | 3.27 | 38.71 | 24.35 |

![](top_triples.png)

## 3-pitch sequences ending with 2 strikes

| triple | pitches | value | stuff | seq (league) | his own | raw actual | whiff% actual | whiff% model |
|---|---|---|---|---|---|---|---|---|
| FF → FF → CH down-away | 85 | 3.89 | 3.58 | -0.63 | 0.94 | 6.65 | 38.82 | 21.24 |
| SL → CH → CH down-away | 65 | 3.82 | 2.93 | 0.52 | 0.37 | 5.23 | 33.85 | 25.74 |
| SI → FF → CH down-away | 45 | 3.74 | 3.51 | -0.24 | 0.47 | 6.36 | 42.22 | 22.98 |
| SI → CH → CH down-away | 49 | 3.54 | 3.07 | 0.18 | 0.29 | 5.03 | 32.65 | 25.57 |
| FF → CH → CH down-away | 71 | 3.26 | 2.66 | 0.19 | 0.41 | 4.69 | 33.80 | 24.30 |
| CH → FF → SI up-in | 31 | 2.83 | 1.96 | 0.41 | 0.46 | 6.56 | 32.26 | 11.33 |
| FF → SL → CH down-away | 36 | 2.82 | 2.27 | 0.25 | 0.30 | 4.87 | 36.11 | 22.81 |
| CH → CH → CH down-away | 57 | 2.75 | 2.35 | 0.49 | -0.09 | 2.37 | 24.56 | 25.17 |
| SL → FF → CH down-away | 33 | 2.54 | 3.19 | -0.94 | 0.29 | 4.73 | 30.30 | 22.55 |
| FF → SI → CH down-away | 33 | 2.32 | 2.77 | -0.67 | 0.22 | 3.99 | 30.30 | 19.36 |

## Pitch-type pairs (ignoring location)

| prev_pt | pt | pitches | value | stuff | seq (league) | his own | raw actual | whiff% actual | whiff% model |
|---|---|---|---|---|---|---|---|---|---|
| FF | SI | 510 | 2.11 | 1.25 | 0.09 | 0.77 | 2.53 | 11.37 | 7.14 |
| FF | CH | 919 | 2.04 | 1.36 | -0.26 | 0.94 | 2.33 | 24.48 | 17.96 |
| CH | CH | 813 | 2.01 | 1.03 | 0.18 | 0.79 | 2.29 | 30.63 | 21.20 |
| CU | SI | 96 | 1.61 | 1.11 | -0.05 | 0.55 | 3.22 | 18.75 | 5.71 |
| FF | FF | 1469 | 1.60 | 0.81 | 0.08 | 0.71 | 1.74 | 16.00 | 11.55 |
| SL | CH | 497 | 1.54 | 0.50 | 0.13 | 0.91 | 2.06 | 30.99 | 19.47 |
| SI | FF | 579 | 1.51 | 1.10 | 0.06 | 0.35 | 1.68 | 17.79 | 13.68 |
| SI | CH | 445 | 1.34 | 1.17 | -0.31 | 0.48 | 1.65 | 25.39 | 18.10 |
| CH | FF | 998 | 1.03 | 0.48 | -0.29 | 0.84 | 1.27 | 16.33 | 11.87 |
| CU | SL | 79 | 0.88 | 0.20 | 0.23 | 0.45 | 2.47 | 22.78 | 17.35 |
| CH | SI | 416 | 0.82 | 1.48 | -0.27 | -0.40 | 0.54 | 8.17 | 7.06 |
| SI | SI | 487 | 0.81 | 1.16 | -0.04 | -0.30 | 0.64 | 8.42 | 6.52 |
| CU | CH | 202 | 0.75 | 0.23 | 0.16 | 0.36 | 1.25 | 26.24 | 19.15 |
| SL | SI | 411 | 0.60 | 0.65 | -0.06 | 0.00 | 0.60 | 6.33 | 6.05 |
| SI | SL | 390 | 0.37 | 0.34 | -0.11 | 0.15 | 0.48 | 14.87 | 13.55 |
| SL | SL | 410 | 0.26 | 0.15 | 0.17 | -0.07 | 0.21 | 14.15 | 15.08 |
| CU | FF | 213 | 0.06 | 0.33 | -0.24 | -0.03 | 0.02 | 14.55 | 9.68 |
| SL | FF | 666 | -0.08 | 0.01 | -0.16 | 0.07 | -0.05 | 15.47 | 11.17 |
| SL | CU | 56 | -0.10 | -0.43 | 0.11 | 0.21 | 0.98 | 16.07 | 10.32 |
| CH | SL | 218 | -0.14 | -0.37 | 0.29 | -0.07 | -0.23 | 14.22 | 14.95 |
| FF | SL | 769 | -0.16 | -0.03 | -0.09 | -0.03 | -0.17 | 14.82 | 13.10 |
| SI | CU | 90 | -0.28 | -0.96 | 0.20 | 0.47 | 1.20 | 14.44 | 10.59 |
| OTH | FF | 35 | -0.42 | -0.03 | -0.28 | -0.11 | -1.34 | 17.14 | 11.03 |
| CU | CU | 26 | -0.70 | -0.92 | 0.25 | -0.03 | -1.01 | 15.38 | 13.23 |
| FF | OTH | 30 | -0.72 | -0.32 | -0.41 | 0.00 | -0.70 | 10.00 | 13.41 |
| FF | CU | 277 | -1.11 | -1.23 | 0.26 | -0.14 | -1.26 | 10.83 | 12.98 |

![](pitch_type_pairs.png)

## Least effective 2-pitch sequences

| pair | pitches | value | stuff | seq (league) | his own | raw actual | whiff% actual | whiff% model |
|---|---|---|---|---|---|---|---|---|
| FF mid-in  →  SL down-in | 33 | -1.54 | -1.18 | -0.37 | 0.01 | -1.47 | 24.24 | 12.83 |
| SL down-away  →  CH down-in | 33 | -1.51 | -1.59 | 0.23 | -0.15 | -2.79 | 24.24 | 18.96 |
| SL down-in  →  SL down-in | 33 | -1.18 | -1.51 | 0.35 | -0.02 | -1.31 | 18.18 | 18.05 |
| FF up-away  →  CH up-away | 48 | -1.14 | -1.35 | 0.20 | 0.01 | -1.09 | 6.25 | 9.35 |
| FF up-away  →  SL down-in | 59 | -1.08 | -0.70 | -0.33 | -0.05 | -1.31 | 16.95 | 17.01 |
| FF down-in  →  SL down-in | 31 | -1.08 | -0.79 | -0.29 | 0.01 | -1.02 | 9.68 | 14.55 |

## How stable are his own deviations?

Pattern residuals (actual − league model) in seasons before 2025 vs 2025 on, weighted correlation across patterns with 20+ pitches in both halves:

| level | patterns | correlation across halves | league model vs. actual (corr) |
|---|---|---|---|
| pair | 32 | -0.22 | 0.70 |
| pair_type | 21 | 0.15 | 0.67 |

A correlation near 0 means his pattern-specific deviations don't repeat, so the league model (the prior) should carry most of the weight.

## Top sequences by season

| pair | season | n | actual | model |
|---|---|---|---|---|
| CH down-away  →  CH down-away | 2021 | 13 | 2.18 | 0.15 |
| CH down-away  →  CH down-away | 2022 | 10 | 3.18 | 4.47 |
| CH down-away  →  CH down-away | 2023 | 13 | 6.93 | 2.51 |
| CH down-away  →  CH down-away | 2024 | 57 | 1.74 | 2.27 |
| CH down-away  →  CH down-away | 2025 | 80 | 4.96 | 3.57 |
| CH down-away  →  CH down-away | 2026 | 44 | 2.44 | 2.09 |
| CH down-in  →  CH down-away | 2020 | 1 | -2.46 | 0.79 |
| CH down-in  →  CH down-away | 2021 | 3 | 2.70 | 3.57 |
| CH down-in  →  CH down-away | 2022 | 6 | 12.87 | 2.90 |
| CH down-in  →  CH down-away | 2023 | 8 | 4.45 | 3.55 |
| CH down-in  →  CH down-away | 2024 | 16 | 1.60 | 3.26 |
| CH down-in  →  CH down-away | 2025 | 27 | 7.81 | 3.27 |
| CH down-in  →  CH down-away | 2026 | 11 | -1.59 | 0.60 |
| CH up-away  →  CH down-away | 2020 | 1 | -9.22 | 1.79 |
| CH up-away  →  CH down-away | 2021 | 4 | 8.35 | 4.03 |
| CH up-away  →  CH down-away | 2022 | 3 | 6.15 | 4.23 |
| CH up-away  →  CH down-away | 2023 | 4 | 5.17 | 0.99 |
| CH up-away  →  CH down-away | 2024 | 8 | 4.16 | 3.37 |
| CH up-away  →  CH down-away | 2025 | 18 | 7.21 | 3.54 |
| CH up-away  →  CH down-away | 2026 | 10 | -0.80 | 0.12 |
| FF mid-in  →  CH down-away | 2020 | 2 | 3.29 | 2.76 |
| FF mid-in  →  CH down-away | 2021 | 1 | -3.03 | -1.19 |
| FF mid-in  →  CH down-away | 2022 | 1 | 6.57 | 0.38 |
| FF mid-in  →  CH down-away | 2023 | 6 | -2.24 | 3.45 |
| FF mid-in  →  CH down-away | 2024 | 7 | 4.51 | 3.30 |
| FF mid-in  →  CH down-away | 2025 | 11 | 7.74 | 3.91 |
| FF mid-in  →  CH down-away | 2026 | 12 | 2.56 | 3.60 |
| FF up-away  →  FF mid-away | 2020 | 1 | 5.83 | 2.75 |
| FF up-away  →  FF mid-away | 2021 | 6 | 11.26 | 3.71 |
| FF up-away  →  FF mid-away | 2022 | 7 | 1.56 | 2.98 |
| FF up-away  →  FF mid-away | 2023 | 8 | 6.48 | 2.23 |
| FF up-away  →  FF mid-away | 2024 | 18 | 3.47 | 2.69 |
| FF up-away  →  FF mid-away | 2025 | 9 | 2.70 | 1.76 |
| FF up-away  →  FF mid-away | 2026 | 14 | 2.36 | 2.93 |

![](usage_by_season.png)
