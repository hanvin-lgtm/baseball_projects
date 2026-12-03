# Four-seam family: second-level archetypes

306 pitchers from level-1 four-seam archetypes [0, 1], clustered only on secondary pitches (movement relative to their fastball + speed gap, usage-weighted). BIC picked **1 subgroup(s)** with **diag** covariance.

**No natural subgroups:** BIC prefers a single group, so secondary arsenals vary continuously. Below is a forced 2-way split (diag covariance) to test whether a cut is at least reproducible. Silhouette 0.20 (below ~0.25 means weak separation). Treat it as a consistent cut through a continuum, not as distinct types.

- Bootstrap stability: mean adjusted Rand index 0.71 across 100 refits.
- Agreement with k-means (same k): adjusted Rand index 0.75.
- 16% of pitchers have no subgroup with 80%+ membership.

Gaps are secondary pitches minus the fastball (speed in mph, break in inches; negative horizontal gap = glove side).

| subgroup | name | pitchers | lefty_pct | secondary_pct | speed_gap | hb_gap | ivb_gap | jaccard |
|---|---|---|---|---|---|---|---|---|
| 0 | sinker + sweeper | 188 | 28.7 | 64.9 | -7.2 | -5.3 | -12.4 | 0.9 |
| 1 | slider + changeup (fastball-heavy) | 118 | 28.8 | 52.7 | -9.8 | -7.3 | -15.4 | 0.8 |

## Pitch mix and examples

| subgroup | mix | examples |
|---|---|---|
| 0 | FF 35%, SI 14%, SL 14%, CH 11%, ST 8% | Kelly, Merrill; Martin, Davis; May, Dustin; Gasser, Robert; Sugano, Tomoyuki; Crochet, Garrett |
| 1 | FF 45%, SL 19%, CH 11%, CU 6%, FS 5% | Beeter, Clayton; Megill, Trevor; Williams, Devin; Parker, Mitchell; Cornelio, Riley; Santillan, Tony |

## Continuous axes (alternative to groups)

The first three principal directions of the secondary-pitch profile explain 29%, 21% and 13% of the variation. Correlations with interpretable traits show what each means. Each pitcher's scores are in memberships.csv (axis1-3) and can be used as features instead of groups.

| trait | axis1 | axis2 | axis3 |
|---|---|---|---|
| secondary_share | 0.65 | -0.04 | 0.05 |
| sec_speed_gap | 0.79 | -0.47 | -0.14 |
| sec_hb_gap | 0.23 | -0.40 | 0.24 |
| sec_ivb_gap | 0.57 | -0.02 | -0.48 |
| CH | 0.10 | -0.14 | -0.11 |
| FS | -0.06 | -0.09 | -0.02 |
| SL | -0.24 | -0.38 | 0.16 |
| ST | 0.17 | 0.34 | -0.45 |
| CU | -0.03 | 0.18 | 0.47 |
| KC | 0.04 | 0.01 | 0.15 |
| SI | 0.59 | 0.16 | -0.07 |
| FC | 0.21 | -0.07 | 0.05 |

![](secondary_maps.png)

![](stability.png)

![](bic.png)

## Subgroup vs. level-1 archetype (counts)

| subgroup \ level 1 | level-1 #0 | level-1 #1 |
|---|---|---|
| 0 | 131 | 57 |
| 1 | 72 | 46 |

## Notable pitchers

| name | archetype_name | subgroup | subgroup_name | prob | axis1 | axis2 | axis3 |
|---|---|---|---|---|---|---|---|
| Castillo, Luis | mid slot 4-seam + changeup / slider | 0 | sinker + sweeper | 0.99 | 0.55 | -0.38 | -0.55 |
| Muñoz, Andrés | mid slot 4-seam + changeup / slider | 1 | slider + changeup (fastball-heavy) | 0.83 | -0.38 | 0.71 | -0.15 |
| Gilbert, Logan | high slot 4-seam + slider / changeup | 1 | slider + changeup (fastball-heavy) | 0.99 | -1.02 | 0.32 | 0.34 |
| Skubal, Tarik | high slot 4-seam + slider / changeup | 0 | sinker + sweeper | 0.99 | 0.56 | -0.24 | 0.26 |
| Kirby, George | mid slot 4-seam + changeup / slider | 0 | sinker + sweeper | 1.00 | 0.69 | 0.36 | -0.42 |
| Miller, Bryce | high slot 4-seam + slider / changeup | 0 | sinker + sweeper | 0.78 | -0.16 | 0.14 | 0.17 |
| Woo, Bryan | mid slot 4-seam + changeup / slider | 0 | sinker + sweeper | 0.99 | 0.54 | 0.25 | -0.52 |
| Skenes, Paul | mid slot 4-seam + changeup / slider | 0 | sinker + sweeper | 0.99 | 0.57 | 0.36 | -0.62 |
| Yamamoto, Yoshinobu | mid slot 4-seam + changeup / slider | 0 | sinker + sweeper | 1.00 | 1.14 | -0.11 | 0.95 |
