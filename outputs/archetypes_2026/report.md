# Pitcher archetypes (2026)

469 pitchers with 500+ pitches. Gaussian mixture on arsenal shape (11 profile components: delivery, primary fastball, movement map, speed map; equal weight per block). BIC picked **6 archetypes** with **tied** covariance.

- Bootstrap stability: mean adjusted Rand index 0.57 across 100 refits (1 = identical groupings).
- Agreement with k-means (same k): adjusted Rand index 0.28.
- 14% of pitchers have no archetype with 80%+ membership (they sit between groups).

Jaccard per archetype: above 0.75 is stable, 0.6–0.75 is a real pattern with fuzzy edges, below 0.6 is not reliable. Names are generated from each group's averages (slot and velocity are relative to this season's pitchers).

| archetype | name | pitchers | lefty_pct | arm_angle | fb_velo | fb_ivb | fb_hb | primary_fb | jaccard |
|---|---|---|---|---|---|---|---|---|---|
| 0 | mid slot 4-seam + changeup / slider | 203 | 28.1 | 36.4 | 94.9 | 15.7 | 9.1 | 4-seam (97%) | 0.6 |
| 1 | high slot 4-seam + slider / changeup | 103 | 30.1 | 47.4 | 94.5 | 16.7 | 4.4 | 4-seam (99%) | 0.5 |
| 2 | mid slot sinker + curveball / sweeper | 88 | 37.5 | 36.6 | 94.6 | 8.6 | 15.4 | sinker (93%) | 0.8 |
| 3 | mid slot cutter + sweeper | 39 | 30.8 | 36.4 | 89.9 | 8.7 | -2.4 | cutter (92%) | 1.0 |
| 4 | low slot sinker + sweeper / changeup | 32 | 40.6 | 21.5 | 93.6 | 2.4 | 15.6 | sinker (97%) | 0.6 |
| 5 | low slot sinker + slider | 4 | 25.0 | -23.4 | 88.1 | -7.8 | 11.6 | sinker (100%) | 0.7 |

## Pitch mix and examples

| archetype | mix | examples |
|---|---|---|
| 0 | FF 38%, SL 15%, CH 12%, SI 11%, ST 7% | Misiorowski, Jacob; Garcia, Rico; Kimbrel, Craig; Webb, Jacob; Cruz, Steven |
| 1 | FF 40%, SL 17%, CH 10%, ST 8%, SI 7% | Estrada, Jeremiah; Dion, Will; Garcia, Julian; Fairbanks, Pete; Yesavage, Trey |
| 2 | SI 34%, FF 15%, SL 14%, CH 11%, ST 9% | Nance, Tommy; Bazardo, Eduard; Brubaker, JT; Hall, DL; Gibson, Trey |
| 3 | FC 32%, FF 19%, SI 16%, ST 14%, CH 8% | Minter, A.J.; Rasmussen, Drew; Bibee, Tanner; Wilson, Bryse; Schultz, Paxton |
| 4 | SI 41%, ST 18%, CH 12%, FF 10%, SL 9% | Criswell, Cooper; Cano, Yennier; Moll, Sam; Webb, Logan; Romero, JoJo |
| 5 | SI 70%, SL 17%, CH 7%, FF 4%, ST 2% | Rogers, Tyler; Hill, Tim; Thompson, Ryan; Kelly, Kevin |

![](arsenal_maps.png)

![](profile_space.png)

![](stability.png)

![](bic.png)

## Notable pitchers

| name | archetype | archetype_name | prob | second | second_prob |
|---|---|---|---|---|---|
| Castillo, Luis | 0 | mid slot 4-seam + changeup / slider | 1.00 | 1 | 0.00 |
| Muñoz, Andrés | 0 | mid slot 4-seam + changeup / slider | 0.95 | 1 | 0.05 |
| Gilbert, Logan | 1 | high slot 4-seam + slider / changeup | 0.81 | 0 | 0.19 |
| Skubal, Tarik | 1 | high slot 4-seam + slider / changeup | 0.95 | 0 | 0.05 |
| Kirby, George | 0 | mid slot 4-seam + changeup / slider | 0.89 | 2 | 0.10 |
| Miller, Bryce | 1 | high slot 4-seam + slider / changeup | 0.97 | 0 | 0.03 |
| Woo, Bryan | 0 | mid slot 4-seam + changeup / slider | 1.00 | 1 | 0.00 |
| Skenes, Paul | 0 | mid slot 4-seam + changeup / slider | 0.96 | 2 | 0.04 |
| Yamamoto, Yoshinobu | 0 | mid slot 4-seam + changeup / slider | 1.00 | 1 | 0.00 |
