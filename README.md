# Baseball Analysis

Sabermetric analysis tools using MLB Statcast data.

## Pitch sequencing: findings

Does the previous pitch change what happens on the next one? This project started as a simple whiff-rate comparison (v1) and was rebuilt on every pitch of the 2026 regular season (~714K).

- **Sequencing signal is small.** A single model with previous-pitch features, tested on held-out August–September games, did not beat the same model without them (+0.001% log loss, 95% CI -0.07 to +0.08). A more targeted residual model, tested on held-out games from a random split, found a small gain over a placebo: 0.24% (0.21 to 0.28). [v3 report](outputs/league_2026/report.md) · [importance report](outputs/league_2026/importance/report.md)
- **Location change matters most.** Shuffling the previous pitch's location and the change from it costs about 65% of the residual model's gain, more than velocity/movement change, tunneling, previous result or pitch-type pattern (32–37% each; groups overlap).
- **Repeated pitch types** had more whiffs (+0.8 points) and fewer balls in play (-0.7 points) than expected, worth +0.16 runs per 100 repeats. The edge shows up on breaking and offspeed pitches and four-seamers; repeated sinkers and cutters lost value. [Repeat report](outputs/league_2026/repeat/report.md)
- **Archetypes are fuzzy.** A Gaussian mixture on 469 pitchers found 6 groups, but only the mid-slot sinker and cutter groups were clearly stable under resampling. Four-seam pitchers look like a continuum. Sequencing gains were largest for four-seam pitchers (0.31–0.32%, vs. 0.16% for cutter and low-slot sinker pitchers, with wide intervals). [Archetypes](outputs/archetypes_2026/report.md) · [sequencing by archetype](outputs/archetypes_2026/sequencing/report.md)
- **Tarik Skubal, 2020–2026:** most of his top sequences end with a changeup down and away, and most of their value comes from that pitch itself. His sequence-specific deviations from the league model did not repeat across career halves. [Career report](outputs/career_skubal/report.md)

![Sequence feature groups](outputs/league_2026/importance/permutation_groups.png)

**Limitations**
- These are associations, not causal effects. Pitchers choose sequences, and public data has no intended target, so a planned sequence and a missed spot look the same.
- The models describe pitches and batters but do not include pitcher identity. Pitchers who repeat a pitch often may simply have a better one than its tracked traits suggest, so the repeat effect is partly a pitcher-quality effect.
- The two sequencing tests above use different splits and setups, and they disagree on whether there is any usable gain.
- Balls in play are barely predictable from pitch data (test R² of 0.02), so weak-contact pitches are undervalued.

## Scripts

### `predictivemodel.py`
Identifies "unlucky" hitters each season — players whose wOBA significantly underperformed their xWOBA — and backtests whether they bounced back the following year. Uses linear regression to estimate the trend going forward.

**Data required:** `stats.csv` (Statcast hitting data with `woba`, `xwoba`, `pa`, `year`, `player_id`, `batting_avg`)

### `stuff_vs_sequencing.py` (v1, superseded)
Kept for reference. Its archetype conclusions rest on raw whiff rates from one season per pitcher and did not hold up in v2 and v3.

Analyzes whether elite pitchers rely on **raw stuff** or **pitch sequencing** to generate whiffs. For a given pitcher, it identifies their best pitch (by whiff rate) and tests whether it's more effective when set up by their most common other pitch.

**Pitchers analyzed:** Yoshinobu Yamamoto, Tarik Skubal, Paul Skenes

**Data required:** `yamamoto.csv`, `skubal.csv`, `skenes.csv` (Statcast pitch-by-pitch data from Baseball Savant)

### `sequencing_patterns.py` (v2 of the sequencing analysis)
Replaces v1's "most frequent pitch = setup pitch" rule with an effectiveness ranking:
- An expected-outcome model (pitch type, velo, movement, location relative to the batter's zone, count, batter side) grades every pitch out-of-fold, grouped by game.
- Sequencing is measured as the residual: whiffs and called-strikes-plus-whiffs above expected.
- Every preceding pitch type and location is ranked (with shrinkage and false-discovery-rate q-values), not just the most common one.
- Tests whether sequence features (velocity/movement/location change, separation at the hitter's decision point) add predictive value.
- Mines 2- and 3-pitch patterns (pitch type + location band) and 2-strike putaway pairs.

Also fixes a v1 bug: `at_bat_number` restarts every game, so plate appearances are now keyed on `game_pk` + `at_bat_number`.

Run `python sequencing_patterns.py`. Outputs (CSVs, charts, `report.md`) go to `outputs/sequencing/`.

### `sequencing_league.py` (v3: league-wide gradient-boosted model)
Trains on every pitch of a season (~700k) with xgboost:
- **Outcome model**: P(ball, called strike, whiff, foul, in play) from pitch traits (velo, movement, spin, release, difference from the primary fastball; left-handers mirrored), location relative to the batter, count, batter traits (chase, zone whiff, swing rate, bat speed) and previous-pitch features (type, result, location, velocity/movement change, separation at the decision point).
- **Contact model**: run value of balls in play. The two together give expected run value (xRV) for any pitch in any situation.
- **Sequence test**: the same model with and without previous-pitch features, compared on held-out August–September games with a bootstrap-by-game CI, overall and for situations like 2-strike counts and offspeed after fastballs.
- **SHAP interaction values** to find which feature pairs drive whiffs.
- **Pitcher plans**: for each pitcher, scores every pitch type × location he actually throws, picks the best first pitch with one pitch of lookahead, and compares it with greedy picks.

Run `python fetch_statcast.py 2026` once (≈110 MB into `data/`), then `python sequencing_league.py --year 2026 --pitchers "Skubal, Tarik"`. Takes ~10 minutes. Outputs go to `outputs/league_<year>/`.

### `repeat_pitch.py` (the same-pitch-repeated effect)
Measures what changes when a pitcher throws the same pitch type twice in a row. Expected outcomes come from the league model without previous-pitch features, cross-fitted across two halves of the season's games. The effect is repeated minus non-repeated pitches, broken down by outcome (swing, called strike, whiff, contact), pitch type, count, previous result, location change and streak length, in percentage points and run value. Run `python repeat_pitch.py --year 2026` (~2 minutes). Outputs go to `outputs/league_<year>/repeat/`.

### `sequence_importance.py` (model-chosen sequence features)
Lets the model pick which sequence features matter instead of hand-coding one. A residual xgboost model starts from the base model's predictions (via `base_margin`) and learns only what the base model missed, from a pool of ~20 sequence features (previous pitch type/result/location/traits, differences, tunnel distance, streaks, pitch types seen earlier) plus current-pitch context. A placebo model with context only measures base-model slack. Importance comes from permutation (single features and groups) and SHAP on held-out games. Run `python sequence_importance.py --year 2026`. Outputs go to `outputs/league_<year>/importance/`.

### `career_sequences.py` (one pitcher's most effective sequences)
Ranks a pitcher's 2- and 3-pitch sequences (pitch type + location relative to the batter) over his career. League models trained on a full season *without* that pitcher give each pitch an expected value (stuff alone, plus what the previous pitch adds). His actual career results are blended in with an empirical-Bayes weight estimated from the data. Each sequence's value splits into stuff, league sequence effect and his own deviation, and a stability check tests whether his deviations repeat across career halves. Outputs go to `outputs/career_<name>/`. It needs the league season (`fetch_statcast.py`) and the pitcher's career file:

```python
import os
import pandas as pd
from pybaseball import statcast_pitcher

os.makedirs("data/pitchers", exist_ok=True)
seasons = [statcast_pitcher(f"{y}-03-01", f"{y}-11-15", 669373) for y in range(2020, 2027)]
pd.concat(seasons, ignore_index=True).to_parquet("data/pitchers/skubal_669373.parquet", index=False)
```

Then run `python career_sequences.py --pitcher-id 669373 --name "Skubal, Tarik"`.

### `archetypes.py` (pitcher archetypes, Gaussian mixture)
Groups pitchers (500+ pitches in a season) by arsenal shape: delivery (arm angle, release height/side, extension), primary fastball (velo, vertical and arm-side break), a smoothed usage-weighted movement map and a speed-gap map. Pitch-type labels are not used for clustering. A Gaussian mixture is fit for k = 1–14 and four covariance shapes, with BIC choosing. Outputs membership probabilities per pitcher, bootstrap Jaccard stability per archetype, a k-means comparison, and names generated from each group's distinctive pitches. Run `python archetypes.py --year 2026` (~20 seconds). Outputs go to `outputs/archetypes_<year>/`.

### `archetypes_fourseam.py` (second level: inside the four-seam family)
Re-clusters the level-1 four-seam archetypes using only secondary pitches: movement relative to each pitcher's own fastball and speed gap, usage-weighted. If BIC prefers a single group, it also tests whether a forced 2-way split is reproducible and reports each pitcher's scores on the main continuous axes (`axis1`–`axis3`, with their meaning in `axis_meaning.csv`). Run after `archetypes.py`: `python archetypes_fourseam.py --year 2026`. Outputs go to `outputs/archetypes_<year>/fourseam/`.

### `archetype_sequencing.py` (sequencing by archetype)
Tests whether sequencing works differently by archetype (level-1 groups, with the four-seam family replaced by its 2-way split). Six residual models (placebo/sequence × none/group/group + four-seam axes) give: sequence value within each archetype, archetype × sequence and axes × sequence interaction tests (net of a placebo), per-archetype permutation importance, and repeat-pitch and location-change effects in run value. Run after the two archetype scripts: `python archetype_sequencing.py --year 2026` (~25 minutes). Outputs go to `outputs/archetypes_<year>/sequencing/`.

## Setup

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels xgboost pybaseball pyarrow
# macOS also needs: brew install libomp
```

## Data
Raw data and CSV outputs are not tracked in this repo; the reports and charts in `outputs/` are. Download pitch-by-pitch data from [Baseball Savant](https://baseballsavant.mlb.com).
