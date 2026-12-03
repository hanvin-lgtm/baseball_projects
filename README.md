# Baseball Analysis

Sabermetric projects using MLB Statcast data.

## Pitch sequencing

**Does the previous pitch change what happens on the next one?** Gradient-boosted models on every pitch of the 2026 regular season (~714K).

- **The effect is small.** One model with previous-pitch features did not clearly beat the same model without them on held-out August–September games (+0.001% log loss, 95% CI -0.07 to +0.08). A second model trained only on what the first one missed gained 0.24% over a placebo (0.21 to 0.28) on held-out games.
- **Location change matters most,** ahead of velocity/movement change, tunneling, previous result and pitch type.
- **Repeated pitch types** had more whiffs (+0.8 points) and fewer balls in play (-0.7 points) than expected: +0.16 runs per 100 repeats.
- **Tarik Skubal, 2020–2026:** most of his best sequences end with a changeup down and away, mainly because of the changeup itself.

![Which sequence features matter](figures/feature_groups.png)

More figures: [when repeating a pitch helps](figures/repeat_effect.png) · [pitcher archetypes](figures/archetypes.png) · [Skubal's put-away sequences](figures/skubal_putaway.png)

**Limitations:** these are associations, since pitchers choose their sequences and public data has no intended target. The models have no pitcher identity, so part of the repeat effect may be pitchers repeating their better pitches. Savant revises its data, so reruns shift slightly: a later download gave +0.08% (-0.0005 to 0.16) for the first test, using a refactored copy of the code.

| Script | What it does |
|---|---|
| `fetch_statcast.py` | Downloads a season (~110 MB) |
| `sequencing_league.py` | League outcome model, with and without the previous pitch |
| `sequence_importance.py` | Ranks ~20 sequence features by held-out importance |
| `repeat_pitch.py` | Effect of throwing the same pitch type again |
| `career_sequences.py` | One pitcher's most effective sequences |
| `archetypes.py` | Groups pitchers by arsenal (Gaussian mixture) |
| `sequencing_patterns.py` | Earlier single-pitcher version; also holds shared helpers |
| `stuff_vs_sequencing.py` | First version, superseded: its conclusions did not hold up |

## Unlucky hitters

`predictivemodel.py` finds hitters whose wOBA fell well short of their xwOBA and backtests whether they bounced back the next year. Needs `stats.csv` (Statcast hitting data with `woba`, `xwoba`, `pa`, `year`, `player_id`, `batting_avg`).

## Setup

```bash
pip install pandas numpy scipy matplotlib scikit-learn statsmodels xgboost pybaseball pyarrow
brew install libomp            # macOS only, for xgboost
python fetch_statcast.py 2026
python sequencing_league.py    # results go to outputs/
```

`sequencing_patterns.py` and `stuff_vs_sequencing.py` need `yamamoto.csv`, `skubal.csv` and `skenes.csv` from [Baseball Savant](https://baseballsavant.mlb.com). `career_sequences.py` needs the pitcher's career file:

```python
import os
import pandas as pd
from pybaseball import statcast_pitcher

os.makedirs("data/pitchers", exist_ok=True)
seasons = [statcast_pitcher(f"{y}-03-01", f"{y}-11-15", 669373) for y in range(2020, 2027)]
pd.concat(seasons, ignore_index=True).to_parquet("data/pitchers/skubal_669373.parquet", index=False)
```
