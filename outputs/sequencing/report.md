# Pitch sequencing v2: patterns, location and setup pitches

All numbers are residuals: what happened minus what the pitch's own type, velocity, movement, location, count and batter side predict. **WOE** = whiffs above expected per 100 swings (shrunk toward 0 for small samples). **z** is the residual in standard errors; **q** is a false-discovery-rate adjusted p-value across all patterns tested for that pitcher.

## Does knowing the previous pitch improve predictions?

Gradient-boosted model, cross-validated by game, with vs. without sequence features (previous pitch type and result, velocity/movement/location change, tunnel distance).

| Pitcher | Outcome | Pitches | Log-loss improvement | Seeds improved |
|---|---|---|---|---|
| Yamamoto | whiff | 1085 | -1.81% | 0/5 |
| Yamamoto | csw | 2101 | -0.45% | 0/5 |
| Skubal | whiff | 1269 | -1.78% | 0/5 |
| Skubal | csw | 2097 | -1.32% | 0/5 |
| Skenes | whiff | 1240 | -1.10% | 1/5 |
| Skenes | csw | 2263 | -1.06% | 0/5 |

## Which sequence features matter (all three pitchers pooled)

**Whiff per swing** (n = 3594)

| Feature | 1 SD | Odds ratio | 95% CI | p |
|---|---|---|---|---|
| Same pitch type as previous (yes vs no) |  | 1.16 | 0.89–1.51 | 0.260 |
| Velocity change from previous pitch (mph) | 5.46 | 0.90 | 0.78–1.02 | 0.107 |
| Movement change from previous pitch (in) | 10.10 | 1.10 | 0.96–1.26 | 0.160 |
| Separation at decision point (in) | 4.98 | 1.10 | 0.94–1.28 | 0.227 |
| Vertical location change (zone heights) | 0.39 | 0.94 | 0.82–1.08 | 0.401 |
| Horizontal location change (ft) | 0.60 | 1.03 | 0.92–1.16 | 0.594 |

**CSW per pitch** (n = 6461)

| Feature | 1 SD | Odds ratio | 95% CI | p |
|---|---|---|---|---|
| Same pitch type as previous (yes vs no) |  | 1.03 | 0.87–1.22 | 0.722 |
| Velocity change from previous pitch (mph) | 5.62 | 0.90 | 0.81–1.01 | 0.076 |
| Movement change from previous pitch (in) | 10.39 | 1.11 | 0.99–1.25 | 0.077 |
| Separation at decision point (in) | 5.56 | 0.99 | 0.89–1.11 | 0.885 |
| Vertical location change (zone heights) | 0.44 | 0.95 | 0.86–1.04 | 0.277 |
| Horizontal location change (ft) | 0.65 | 1.07 | 0.99–1.15 | 0.085 |

![](glm_whiff.png)

## Yamamoto

Pitches: 2789. Best pitch by raw whiff rate (v1's definition): **FS**.

### Setup pitch: most common vs. most effective

| target | most_common_prev | most_common_woe | best_prev | best_woe | best_z | best_swings | worst_prev | worst_woe | worst_z |
|---|---|---|---|---|---|---|---|---|---|
| FF | FF | +2.6 | FC | +4.0 | +1.1 | 24 | FS | -1.4 | -0.4 |
| FS | FF | -1.5 | FC | +3.1 | +0.7 | 35 | SI | -5.0 | -1.2 |
| CU | FF | -2.8 | FS | +4.9 | +1.1 | 30 | FF | -2.8 | -0.8 |
| FC | FF | +3.4 | FF | +3.4 | +1.1 | 78 | CU | -4.3 | -1.2 |
| SI | FF | -3.5 | FF | -3.5 | -1.0 | 25 | FF | -3.5 | -1.0 |

![](yamamoto_setup_heatmap.png)

![](yamamoto_location.png)

### Top 2-pitch patterns (type + height)

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| FF Down -> FS Down | 32 | +53.1 | +43.9 | +5.2 | 1.19 | 0.56 | +2.8 | +37.5 |
| FS Down -> CU Down | 21 | +52.4 | +41.8 | +4.8 | 1.06 | 0.56 | +1.1 | +31.0 |
| CU Down -> FS Down | 37 | +54.1 | +46.9 | +4.3 | 0.99 | 0.56 | +4.7 | +48.6 |
| FF Down -> FF Up | 19 | +31.6 | +21.9 | +4.2 | 1.10 | 0.56 | +0.5 | +55.6 |
| FS Down -> FF Up | 53 | +32.1 | +26.4 | +3.9 | 1.00 | 0.56 | +1.1 | +31.6 |
| CU Down -> FF Mid | 20 | +20.0 | +14.9 | +2.3 | 0.65 | 0.69 | -1.0 | +12.5 |
| FS Down -> FS Down | 61 | +52.5 | +49.5 | +2.1 | 0.54 | 0.73 | -0.2 | +38.9 |
| FF Down -> CU Down | 17 | +52.9 | +48.4 | +1.8 | 0.40 | 0.73 | +4.3 | +60.0 |

### Top 2-strike putaway pairs

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| FS -> FS (2 strikes) | 51 | +49.0 | +38.8 | +6.9 | 1.82 | 0.60 | +2.8 | +39.5 |
| FF -> FF (2 strikes) | 35 | +28.6 | +20.8 | +4.5 | 1.19 | 0.60 | +1.1 | +25.9 |
| FC -> FS (2 strikes) | 25 | +44.0 | +38.3 | +2.9 | 0.67 | 0.72 | +2.8 | +58.6 |
| CU -> FF (2 strikes) | 27 | +25.9 | +21.4 | +2.3 | 0.59 | 0.72 | -1.5 | +31.6 |
| FF -> CU (2 strikes) | 34 | +35.3 | +33.0 | +1.3 | 0.31 | 0.77 | -2.0 | +32.1 |
| FS -> CU (2 strikes) | 25 | +44.0 | +41.3 | +1.3 | 0.30 | 0.77 | +0.1 | +36.7 |
| CU -> FS (2 strikes) | 38 | +39.5 | +44.4 | -3.0 | -0.70 | 0.72 | +2.4 | +56.1 |
| FF -> FS (2 strikes) | 64 | +31.2 | +37.1 | -4.2 | -1.11 | 0.60 | -4.8 | +40.3 |

### Top 3-pitch patterns

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| FF -> FF -> FS | 20 | +50.0 | +39.3 | +4.8 | 1.15 | 0.98 | -0.5 | +28.1 |
| FS -> FF -> CU | 19 | +47.4 | +38.4 | +3.9 | 0.85 | 0.98 | +1.5 | +31.8 |
| CU -> FF -> FF | 16 | +25.0 | +16.8 | +3.2 | 0.93 | 0.98 | +2.4 | +40.0 |
| FF -> FS -> FS | 21 | +42.9 | +36.4 | +2.9 | 0.71 | 0.98 | -1.7 | +28.6 |
| FF -> FS -> CU | 17 | +47.1 | +39.9 | +2.9 | 0.67 | 0.98 | +4.3 | +43.8 |
| FS -> FF -> FF | 15 | +20.0 | +15.1 | +1.8 | 0.55 | 0.98 | +2.1 | +0.0 |
| FS -> FS -> FS | 15 | +60.0 | +55.9 | +1.5 | 0.37 | 0.98 | +4.9 | +52.6 |
| FF -> CU -> FF | 27 | +18.5 | +16.2 | +1.2 | 0.33 | 0.98 | -3.6 | +35.7 |

### Weakest 2-pitch patterns

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| FF Mid -> CU Down | 22 | +22.7 | +37.5 | -6.9 | -1.49 | 0.56 | -7.6 | +28.6 |
| SI Down -> FS Down | 15 | +53.3 | +65.9 | -4.7 | -1.19 | 0.56 | +0.2 | +52.4 |
| FF Down -> FF Mid | 20 | +5.0 | +14.4 | -4.2 | -1.21 | 0.56 | -5.4 | +10.0 |
| FF Up -> FS Down | 37 | +43.2 | +49.7 | -3.8 | -0.90 | 0.56 | -2.3 | +43.4 |
| FS Down -> FF Mid | 22 | +9.1 | +17.0 | -3.7 | -1.01 | 0.56 | -4.7 | +30.8 |

## Skubal

Pitches: 2849. Best pitch by raw whiff rate (v1's definition): **CH**.

### Setup pitch: most common vs. most effective

| target | most_common_prev | most_common_woe | best_prev | best_woe | best_z | best_swings | worst_prev | worst_woe | worst_z |
|---|---|---|---|---|---|---|---|---|---|
| CH | CH | -0.2 | SL | +4.7 | +1.2 | 71 | SI | -3.3 | -0.9 |
| FF | CH | -1.6 | FF | +3.1 | +1.0 | 120 | CH | -1.6 | -0.5 |
| SI | SI | -0.4 | FF | +4.9 | +1.4 | 65 | SL | -7.7 | -2.0 |
| SL | FF | -0.3 | CH | -0.1 | -0.0 | 29 | SI | -2.8 | -0.7 |

![](skubal_setup_heatmap.png)

![](skubal_location.png)

### Top 2-pitch patterns (type + height)

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| SL Down -> CH Down | 27 | +74.1 | +58.6 | +8.0 | 1.78 | 0.81 | +5.7 | +51.5 |
| FF Up -> CH Down | 60 | +60.0 | +51.3 | +6.1 | 1.42 | 0.81 | +2.0 | +56.5 |
| FF Down -> CH Down | 20 | +65.0 | +54.9 | +4.5 | 1.02 | 0.81 | +3.9 | +58.3 |
| CH Mid -> FF Up | 20 | +45.0 | +36.6 | +3.7 | 0.82 | 0.81 | +2.3 | +46.7 |
| CH Down -> CH Down | 92 | +55.4 | +51.2 | +3.3 | 0.86 | 0.81 | +2.2 | +53.4 |
| FF Up -> SI Up | 15 | +33.3 | +25.2 | +3.1 | 0.79 | 0.81 | +0.2 | +21.4 |
| SI Up -> FF Mid | 15 | +26.7 | +19.8 | +2.6 | 0.68 | 0.81 | -1.6 | +33.3 |
| SI Up -> FF Up | 21 | +38.1 | +32.6 | +2.5 | 0.56 | 0.81 | +0.3 | +43.8 |

### Top 2-strike putaway pairs

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| FF -> SI (2 strikes) | 28 | +32.1 | +20.3 | +6.2 | 1.66 | 0.52 | +6.9 | +33.3 |
| FF -> FF (2 strikes) | 77 | +35.1 | +27.3 | +5.9 | 1.66 | 0.52 | +3.4 | +43.8 |
| FF -> CH (2 strikes) | 81 | +51.9 | +44.5 | +5.6 | 1.45 | 0.52 | +3.3 | +54.9 |
| FF -> SL (2 strikes) | 28 | +32.1 | +24.4 | +4.1 | 0.97 | 0.57 | +1.1 | +36.0 |
| CH -> SL (2 strikes) | 20 | +25.0 | +24.7 | +0.1 | 0.04 | 0.97 | +0.0 | +55.6 |
| SL -> FF (2 strikes) | 20 | +30.0 | +34.0 | -1.8 | -0.41 | 0.74 | -1.4 | +47.4 |
| CH -> CH (2 strikes) | 101 | +41.6 | +44.2 | -2.1 | -0.58 | 0.67 | -2.5 | +51.5 |
| CH -> SI (2 strikes) | 24 | +12.5 | +17.2 | -2.3 | -0.63 | 0.67 | -2.9 | +33.3 |

### Top 3-pitch patterns

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| CH -> FF -> FF | 47 | +44.7 | +30.5 | +9.2 | 2.31 | 0.36 | +7.0 | +46.2 |
| CH -> FF -> SI | 26 | +34.6 | +18.6 | +8.2 | 2.14 | 0.36 | +7.3 | +33.3 |
| SI -> FF -> CH | 37 | +59.5 | +50.7 | +5.3 | 1.16 | 0.89 | +5.3 | +57.9 |
| FF -> FF -> CH | 35 | +57.1 | +50.2 | +4.0 | 0.89 | 0.89 | +5.4 | +60.6 |
| FF -> FF -> FF | 23 | +30.4 | +24.8 | +2.7 | 0.67 | 0.89 | +2.2 | +46.2 |
| SL -> CH -> CH | 25 | +52.0 | +47.1 | +2.5 | 0.53 | 0.89 | -0.1 | +46.4 |
| SI -> SI -> FF | 17 | +41.2 | +35.8 | +2.2 | 0.50 | 0.89 | +3.4 | +37.5 |
| FF -> SI -> CH | 22 | +40.9 | +38.6 | +1.1 | 0.24 | 0.89 | -1.3 | +37.5 |

### Weakest 2-pitch patterns

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| CH Down -> FF Up | 57 | +22.8 | +32.8 | -6.9 | -1.71 | 0.81 | -4.7 | +32.1 |
| FF Mid -> CH Down | 22 | +40.9 | +53.3 | -5.8 | -1.22 | 0.81 | -1.8 | +45.5 |
| CH Down -> FF Mid | 35 | +11.4 | +18.3 | -4.0 | -1.06 | 0.81 | -4.7 | +27.3 |
| SI Down -> CH Down | 17 | +52.9 | +61.4 | -3.4 | -0.78 | 0.81 | -0.2 | +61.1 |
| CH Down -> SI Mid | 19 | +5.3 | +12.3 | -3.0 | -0.95 | 0.81 | -5.0 | +20.0 |

## Skenes

Pitches: 2997. Best pitch by raw whiff rate (v1's definition): **CH**.

### Setup pitch: most common vs. most effective

| target | most_common_prev | most_common_woe | best_prev | best_woe | best_z | best_swings | worst_prev | worst_woe | worst_z |
|---|---|---|---|---|---|---|---|---|---|
| FF | FF | +3.5 | FF | +3.5 | +1.4 | 230 | FS | -5.9 | -1.6 |
| ST | FF | +0.6 | ST | +7.4 | +1.8 | 45 | SI | -2.6 | -0.6 |
| FS | FF | -4.2 | FS | +2.6 | +0.7 | 38 | ST | -5.0 | -1.2 |
| CH | FF | +1.4 | FF | +1.4 | +0.4 | 65 | CH | -10.2 | -2.3 |
| SI | FF | -4.6 | ST | +6.4 | +1.8 | 25 | FF | -4.6 | -1.2 |
| SL | FF | +4.7 | FF | +4.7 | +1.1 | 24 | FF | +4.7 | +1.1 |

![](skenes_setup_heatmap.png)

![](skenes_location.png)

### Top 2-pitch patterns (type + height)

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| FF Up -> FF Mid | 30 | +40.0 | +19.3 | +11.3 | 2.97 | 0.05 | +3.5 | +12.5 |
| CH Down -> FF Up | 34 | +58.8 | +41.6 | +9.9 | 2.17 | 0.27 | +10.0 | +52.4 |
| FF Mid -> FF Up | 41 | +48.8 | +39.2 | +5.9 | 1.32 | 0.42 | +1.3 | +28.1 |
| CH Down -> FF Mid | 22 | +31.8 | +22.3 | +4.5 | 1.14 | 0.46 | +2.1 | +50.0 |
| ST Mid -> FF Up | 20 | +40.0 | +33.1 | +3.1 | 0.69 | 0.72 | +0.2 | +44.4 |
| FF Up -> FF Up | 65 | +43.1 | +39.4 | +2.6 | 0.64 | 0.72 | -0.1 | +32.3 |
| FF Up -> FS Down | 17 | +23.5 | +18.2 | +2.2 | 0.58 | 0.72 | -1.8 | +43.8 |
| FF Down -> ST Down | 15 | +40.0 | +38.8 | +0.4 | 0.10 | 0.93 | +2.9 | +71.4 |

### Top 2-strike putaway pairs

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| CH -> FF (2 strikes) | 62 | +38.7 | +30.4 | +5.9 | 1.52 | 0.77 | +5.5 | +45.5 |
| ST -> ST (2 strikes) | 22 | +31.8 | +25.9 | +2.8 | 0.65 | 0.88 | +0.2 | +36.8 |
| FF -> FF (2 strikes) | 102 | +30.4 | +29.2 | +1.0 | 0.30 | 0.89 | +0.4 | +37.1 |
| FF -> ST (2 strikes) | 35 | +28.6 | +27.6 | +0.6 | 0.14 | 0.89 | -2.3 | +27.8 |
| SI -> ST (2 strikes) | 18 | +27.8 | +30.4 | -1.1 | -0.26 | 0.89 | +0.4 | +69.2 |
| FF -> FS (2 strikes) | 21 | +19.0 | +23.3 | -1.9 | -0.50 | 0.88 | -0.4 | +52.2 |
| FF -> CH (2 strikes) | 45 | +35.6 | +38.9 | -2.1 | -0.51 | 0.88 | -2.2 | +39.4 |
| ST -> FF (2 strikes) | 33 | +21.2 | +27.1 | -3.3 | -0.81 | 0.88 | -0.4 | +40.0 |

### Top 3-pitch patterns

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| FF -> FF -> FF | 77 | +40.3 | +30.5 | +7.4 | 2.00 | 0.41 | +4.3 | +30.9 |
| CH -> FF -> FF | 22 | +40.9 | +29.8 | +5.2 | 1.28 | 0.70 | +2.7 | +33.3 |
| ST -> FF -> FF | 25 | +32.0 | +24.4 | +3.8 | 0.91 | 0.70 | -0.9 | +16.7 |
| FF -> CH -> FF | 35 | +34.3 | +28.5 | +3.4 | 0.81 | 0.70 | +3.0 | +50.0 |
| FF -> ST -> FF | 17 | +41.2 | +33.0 | +3.3 | 0.75 | 0.70 | +4.5 | +36.4 |
| FS -> FF -> FF | 29 | +31.0 | +25.6 | +2.9 | 0.71 | 0.70 | +0.7 | +37.5 |
| FF -> FF -> ST | 22 | +36.4 | +30.8 | +2.6 | 0.60 | 0.70 | +2.7 | +38.9 |
| FF -> FF -> CH | 22 | +40.9 | +42.2 | -0.6 | -0.14 | 0.89 | -0.0 | +35.0 |

### Weakest 2-pitch patterns

| pattern | swings | whiff_pct | xwhiff_pct | woe | woe_z | q | csw_oe | chase_pct |
|---|---|---|---|---|---|---|---|---|
| FF Up -> ST Down | 16 | +12.5 | +34.7 | -8.7 | -1.98 | 0.27 | -4.9 | +22.7 |
| CH Down -> CH Down | 18 | +27.8 | +47.1 | -8.1 | -1.77 | 0.27 | -4.8 | +37.5 |
| ST Up -> FF Up | 15 | +13.3 | +33.5 | -7.6 | -1.82 | 0.27 | -4.2 | +66.7 |
| FF Down -> FF Up | 17 | +17.6 | +35.1 | -7.1 | -1.68 | 0.28 | -4.0 | +41.7 |
| FS Down -> FS Down | 15 | +13.3 | +27.7 | -5.4 | -1.41 | 0.41 | -0.5 | +37.5 |
