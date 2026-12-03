# Which sequencing features matter? (model-chosen)

A residual xgboost model starts from the base model's predictions (no previous-pitch info) and learns only what it missed, from a pool of sequence features plus current-pitch context. Everything below is measured on held-out games.

## Is there sequencing signal to explain?

Log-loss improvement over the base model (95% CI, bootstrap by game). The placebo gets only current-pitch context, so its gain is base-model slack and should be about zero. Importance is the log-loss increase when a feature is shuffled, as a % of the full model's gain over the base model (above 100% means the model is worse than base without it).

| model | logloss_improvement_pct | ci_low | ci_high |
|---|---|---|---|
| placebo | 0.1087 | 0.0865 | 0.1307 |
| full | 0.3503 | 0.3176 | 0.3848 |
| sequence (full - placebo) | 0.2416 | 0.2094 | 0.2756 |

## Feature groups (shuffled together)

| item | pct_of_sequence_gain |
|---|---|
| Location change (prev location, dx, dz, plate separation) | 64.9 |
| Velocity / movement change | 37.1 |
| Tunneling (separation at decision point) | 36.5 |
| Previous pitch result | 34.4 |
| Pitch-type pattern (prev type, same type, streak, 2 back) | 32.3 |
| Earlier at-bats this game (same pitch type seen) | 1.6 |

![](permutation_groups.png)

## Individual features

Shuffling one feature at a time understates features that share information with others (e.g. same type and streak), so read this with the group table.

| item | kind | pct_of_sequence_gain |
|---|---|---|
| Previous pitch result | sequence | 33.7 |
| Separation at decision pt. | sequence | 33.3 |
| Prev. vertical location | sequence | 19.6 |
| Horizontal location | current-pitch context | 18.2 |
| Vertical location | current-pitch context | 17.2 |
| Prev. horizontal location | sequence | 13.3 |
| Previous pitch type | sequence | 13.2 |
| Velo change | sequence | 12.4 |
| Vertical loc. change | sequence | 11.9 |
| Pitch type 2 back | sequence | 10.2 |
| Horizontal break | current-pitch context | 8.9 |
| Velocity | current-pitch context | 8.5 |
| Induced vertical break | current-pitch context | 8.4 |
| Prev. induced vertical break | sequence | 7.9 |
| Separation at plate | sequence | 7.9 |
| Times this type seen in PA | sequence | 7.8 |
| Movement change | sequence | 5.9 |
| Pitch type | current-pitch context | 4.3 |
| Strikes | current-pitch context | 4.0 |
| Prev. velocity | sequence | 3.8 |

![](permutation_features.png)

## SHAP: which outcomes each feature moves (mean |log-odds|)

| feature | ball | called_strike | whiff | foul | in_play | total |
|---|---|---|---|---|---|---|
| Separation at decision pt. | 0.0462 | 0.0172 | 0.0086 | 0.0193 | 0.0151 | 0.1063 |
| Previous pitch result | 0.0278 | 0.0376 | 0.0198 | 0.0055 | 0.0101 | 0.1009 |
| Horizontal location | 0.0127 | 0.0271 | 0.0123 | 0.0202 | 0.0158 | 0.0881 |
| Vertical location | 0.0132 | 0.0289 | 0.0148 | 0.0113 | 0.0115 | 0.0797 |
| Previous pitch type | 0.0191 | 0.0181 | 0.0130 | 0.0068 | 0.0208 | 0.0778 |
| Prev. horizontal location | 0.0333 | 0.0125 | 0.0101 | 0.0112 | 0.0107 | 0.0777 |
| Pitch type 2 back | 0.0191 | 0.0196 | 0.0123 | 0.0087 | 0.0168 | 0.0763 |
| Velo change | 0.0168 | 0.0150 | 0.0205 | 0.0059 | 0.0179 | 0.0761 |
| Prev. vertical location | 0.0165 | 0.0192 | 0.0124 | 0.0071 | 0.0144 | 0.0696 |
| Vertical loc. change | 0.0093 | 0.0154 | 0.0144 | 0.0082 | 0.0175 | 0.0648 |
| Pitch type | 0.0157 | 0.0130 | 0.0116 | 0.0074 | 0.0115 | 0.0592 |
| Velocity | 0.0071 | 0.0163 | 0.0120 | 0.0122 | 0.0083 | 0.0559 |
| Induced vertical break | 0.0093 | 0.0162 | 0.0133 | 0.0071 | 0.0074 | 0.0534 |
| Horizontal break | 0.0112 | 0.0090 | 0.0131 | 0.0070 | 0.0113 | 0.0516 |
| Separation at plate | 0.0176 | 0.0130 | 0.0094 | 0.0060 | 0.0053 | 0.0513 |

![](top_feature_effects.png)
