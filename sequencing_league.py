"""
League-wide pitch sequencing model (v3).

v2 showed that one pitcher's season (~1,300 swings) is too small to detect sequencing
effects. This version trains on every pitch in a season (~700k) and then applies the
model to individual pitchers.

Steps
  1. Features for every pitch: the pitch itself (velo, movement, spin, release,
     location relative to the batter), pitcher context (difference from his primary
     fastball), batter traits (chase, whiff, bat speed), count, and the previous
     pitch (type, result, location, velocity/movement change, separation at the
     hitter's decision point).
  2. Two gradient-boosted models (xgboost):
       outcome model  - P(ball, called strike, whiff, foul, in play)
       contact model  - run value of a ball in play
     Together they give expected run value (xRV) of any pitch in any situation.
  3. Does the previous pitch matter? Same outcome model with and without the
     sequence features, compared on a held-out August-September test set, with a
     bootstrap-by-game confidence interval.
  4. Which interactions matter? SHAP interaction values from the outcome model.
  5. Best sequences for a pitcher: score every pitch in his arsenal at every
     location he actually throws it, look one pitch ahead (what's the best follow-up
     after each outcome), and compare that plan with greedy one-pitch-at-a-time picks.

Run:  python sequencing_league.py                      (2026, default pitchers)
      python sequencing_league.py --year 2025 --pitchers "Woo, Bryan" "Gilbert, Logan"
Writes outputs/league_<year>/.
"""

import argparse
import glob
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from sequencing_patterns import (BUNT_OUTCOMES, INK, INK2, RULE, SERIES, SURFACE, WHIFF_OUTCOMES,
                                 add_colorbar, add_location, add_outcomes, add_sequence,
                                 add_trajectory, heatmap)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PITCHERS = ["Yamamoto, Yoshinobu", "Skubal, Tarik", "Skenes, Paul"]

LOAD_COLS = [
    "pitch_type", "game_date", "game_pk", "at_bat_number", "pitch_number", "player_name",
    "pitcher", "batter", "stand", "p_throws", "description", "zone", "balls", "strikes",
    "release_speed", "release_pos_x", "release_pos_z", "release_extension", "release_spin_rate",
    "spin_axis", "arm_angle", "pfx_x", "pfx_z", "plate_x", "plate_z", "sz_top", "sz_bot",
    "vx0", "vy0", "vz0", "ax", "ay", "az", "delta_pitcher_run_exp", "n_thruorder_pitcher",
    "bat_speed",
]
NOT_PITCHES = {"automatic_ball", "automatic_strike", "pitchout", "swinging_pitchout"}
REQUIRED = ["release_speed", "pfx_x", "pfx_z", "plate_x", "plate_z", "sz_top", "sz_bot",
            "vy0", "ay", "delta_pitcher_run_exp"]
MIN_LEAGUE_PITCH_TYPE = 3000   # rarer pitch types (eephus, knuckleball...) grouped as OTH

OUTCOMES = ["ball", "called_strike", "whiff", "foul", "in_play"]
BALL_OUTCOMES = {"ball", "blocked_ball", "hit_by_pitch"}

PITCH_TRAITS = ["release_speed", "hb_arm", "ivb", "release_spin_rate", "spin_axis_arm",
                "release_extension", "rel_x_arm", "release_pos_z", "arm_angle",
                "velo_vs_fb", "ivb_vs_fb", "hb_vs_fb"]
LOCATION = ["x_in", "z_norm"]
CONTEXT = ["balls", "strikes", "same_side", "n_thruorder_pitcher", "pitch_number"]
BATTER = ["b_chase", "b_zwhiff", "b_swing", "b_batspeed"]
SEQ_NUM = ["prev_x_in", "prev_z_norm", "velo_diff", "move_diff", "tunnel_dist",
           "plate_sep", "dz", "dx", "same_type"]
BASE_CAT = ["pt"]
SEQ_CAT = ["prev_pt", "prev_result"]
BASE_FEATURES = PITCH_TRAITS + LOCATION + CONTEXT + BATTER + BASE_CAT
FULL_FEATURES = BASE_FEATURES + SEQ_NUM + SEQ_CAT
SEQ_FEATURES = set(SEQ_NUM + SEQ_CAT)

XGB_PARAMS = dict(tree_method="hist", max_depth=6, eta=0.08, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=50, nthread=os.cpu_count(), seed=0)

# Candidate location grid (relative to the batter's zone).
GRID_X = {0.9: "In, off plate", 0.45: "In", 0.0: "Middle", -0.45: "Away", -0.9: "Away, off plate"}
GRID_Z = {1.2: "Above zone", 0.85: "Up", 0.5: "Mid", 0.15: "Down", -0.2: "Below zone"}
SUPPORT_X, SUPPORT_Z = 0.225, 0.175   # half-widths of a grid cell
MIN_SUPPORT = 10                      # pitcher must have thrown a pitch type to a cell this often (per side)
MIN_USAGE = 0.05                      # arsenal = pitch types thrown at least this often
N_CONTEXTS = 150                      # real situations sampled to average over the previous pitch


# --------------------------------------------------------------------------
# 1. Data and features
# --------------------------------------------------------------------------

def load_league(year):
    files = sorted(glob.glob(os.path.join(HERE, "data", f"statcast_{year}", "*.parquet")))
    if not files:
        raise SystemExit(f"No data for {year}. Run: python fetch_statcast.py {year}")
    df = pd.concat([pd.read_parquet(f, columns=LOAD_COLS) for f in files], ignore_index=True)
    return prepare(df)


def prepare(df, keep_types=None):
    """Clean raw Statcast rows and add every feature. keep_types: pitch types to keep (others -> OTH);
    by default, types with at least MIN_LEAGUE_PITCH_TYPE pitches in df."""
    df = df[[c for c in LOAD_COLS if c in df.columns]].copy()
    for c in df.columns:
        if c in ("game_pk", "pitcher", "batter"):
            df[c] = df[c].astype("int64")
        elif pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("float64")
    df = df[~df["description"].isin(NOT_PITCHES)].dropna(subset=REQUIRED)

    if keep_types is None:
        counts = df["pitch_type"].value_counts()
        keep_types = set(counts[counts >= MIN_LEAGUE_PITCH_TYPE].index)
    keep = set(keep_types)
    df["pitch_type"] = df["pitch_type"].fillna("UN")
    df["pt"] = np.where(df["pitch_type"].isin(keep), df["pitch_type"], "OTH")

    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    df["pa_id"] = df["game_pk"].astype(str) + "_" + df["at_bat_number"].astype(int).astype(str)
    add_outcomes(df)
    add_location(df)
    add_trajectory(df)
    add_sequence(df)
    add_pitcher_features(df)
    df["outcome"] = np.select(
        [df["description"].isin(BALL_OUTCOMES), df["description"] == "called_strike",
         df["description"].isin(WHIFF_OUTCOMES), df["description"] == "foul",
         df["description"] == "hit_into_play"], [0, 1, 2, 3, 4], -1)
    return df


def add_pitcher_features(df):
    """Mirror left-handers so arm side is always positive, and compare each pitch to the primary fastball."""
    arm = np.where(df["p_throws"] == "R", -1.0, 1.0)
    df["hb_arm"] = 12 * df["pfx_x"] * arm
    df["ivb"] = 12 * df["pfx_z"]
    df["rel_x_arm"] = df["release_pos_x"] * arm
    df["spin_axis_arm"] = np.where(df["p_throws"] == "R", df["spin_axis"], 360 - df["spin_axis"])
    df["same_side"] = (df["stand"] == df["p_throws"]).astype(float)
    df["prev_hb_arm"] = 12 * df["prev_pfx_x"] * arm
    df["prev_ivb"] = 12 * df["prev_pfx_z"]

    # Primary fastball per pitcher and season (velocity and shape change over a career).
    df["season"] = pd.to_datetime(df["game_date"]).dt.year
    fb = df[df["pt"].isin(["FF", "SI", "FC"])]
    keys = ["pitcher", "season"]
    primary = (fb.groupby(keys + ["pt"]).size().rename("n").reset_index()
               .sort_values("n").drop_duplicates(keys, keep="last"))
    fb_stats = (fb.merge(primary[keys + ["pt"]], on=keys + ["pt"])
                .groupby(keys)[["release_speed", "ivb", "hb_arm"]].mean()
                .rename(columns={"release_speed": "fb_velo", "ivb": "fb_ivb", "hb_arm": "fb_hb"}))
    merged = df[keys].join(fb_stats, on=keys)
    df["velo_vs_fb"] = df["release_speed"] - merged["fb_velo"].values
    df["ivb_vs_fb"] = df["ivb"] - merged["fb_ivb"].values
    df["hb_vs_fb"] = df["hb_arm"] - merged["fb_hb"].values


def add_batter_features(df, train_mask, source=None):
    """Batter swing tendencies from the training rows (or another source frame), shrunk toward league average."""
    tr = (df[train_mask] if source is None else source)
    tr = tr[~tr["is_bunt"]]
    ooz, inz, sw = ~tr["in_zone"], tr["in_zone"], tr["swing"]
    g = pd.DataFrame({
        "batter": tr["batter"], "pitches": 1.0, "swings": sw.astype(float),
        "ooz": ooz.astype(float), "chases": (sw & ooz).astype(float),
        "z_swings": (sw & inz).astype(float), "z_whiffs": (tr["whiff"] & inz).astype(float),
        "bs": tr["bat_speed"].where(sw), "bs_n": (sw & tr["bat_speed"].notna()).astype(float),
    }).groupby("batter").sum(min_count=1)
    lg = g.sum()

    def shrink(num, den, k):
        return (g[num] + k * lg[num] / lg[den]) / (g[den] + k)

    traits = pd.DataFrame({
        "b_chase": shrink("chases", "ooz", 150),
        "b_zwhiff": shrink("z_whiffs", "z_swings", 100),
        "b_swing": shrink("swings", "pitches", 200),
        "b_batspeed": (g["bs"].fillna(0) + 30 * lg["bs"] / lg["bs_n"]) / (g["bs_n"] + 30),
    })
    joined = df[["batter"]].join(traits, on="batter")
    league = {"b_chase": lg["chases"] / lg["ooz"], "b_zwhiff": lg["z_whiffs"] / lg["z_swings"],
              "b_swing": lg["swings"] / lg["pitches"], "b_batspeed": lg["bs"] / lg["bs_n"]}
    for c in BATTER:
        df[c] = joined[c].fillna(league[c]).values
    return league


# --------------------------------------------------------------------------
# 2. Models
# --------------------------------------------------------------------------

CATEGORIES = {}


def matrix(df, features):
    X = df[features].copy()
    for c in features:
        if c in CATEGORIES:
            X[c] = pd.Categorical(df[c], categories=CATEGORIES[c])
        else:
            X[c] = X[c].astype("float32")
    return X


def train(df_tr, df_va, features, objective, label):
    params = dict(XGB_PARAMS, objective=objective)
    if objective == "multi:softprob":
        params.update(num_class=len(OUTCOMES), eval_metric="mlogloss")
    else:
        params.update(eval_metric="rmse")
    dtr = xgb.DMatrix(matrix(df_tr, features), label=df_tr[label], enable_categorical=True)
    dva = xgb.DMatrix(matrix(df_va, features), label=df_va[label], enable_categorical=True)
    return xgb.train(params, dtr, num_boost_round=2000, evals=[(dva, "valid")],
                     early_stopping_rounds=50, verbose_eval=False)


def predict(model, df, features):
    d = xgb.DMatrix(matrix(df, features), enable_categorical=True)
    return model.predict(d, iteration_range=(0, model.best_iteration + 1))


def multiclass_loss(probs, y):
    return -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))


def whiff_given_swing_loss(probs, y):
    """Log loss for whiff vs contact among swings, derived from the outcome probabilities."""
    swing = np.isin(y, [2, 3, 4])
    p = probs[swing, 2] / probs[swing][:, 2:].sum(axis=1)
    t = (y[swing] == 2)
    return -np.where(t, np.log(np.clip(p, 1e-12, None)), np.log(np.clip(1 - p, 1e-12, None))), swing


def bootstrap_by_game(diff, games, n_boot=1000, seed=0):
    """95% CI for the mean per-pitch loss improvement, resampling whole games."""
    g = pd.DataFrame({"d": diff, "g": games}).groupby("g")["d"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    s, c = g["sum"].values[idx].sum(1), g["count"].values[idx].sum(1)
    return np.percentile(s / c, [2.5, 97.5])


def sequence_value(test, base_probs, full_probs, pitcher_names):
    """How much better is the model that knows the previous pitch(es)? Overall and per pitcher."""
    y = test["outcome"].values
    lb, lf = multiclass_loss(base_probs, y), multiclass_loss(full_probs, y)
    wb, swing = whiff_given_swing_loss(base_probs, y)
    wf, _ = whiff_given_swing_loss(full_probs, y)
    has_prev = test["has_prev"].values
    rows = []

    def add(name, mask, swing_mask):
        for label, b, f, m, games in [
            ("all outcomes", lb, lf, mask, test["game_pk"].values),
            ("whiff given swing", wb, wf, swing_mask, test["game_pk"].values[swing]),
        ]:
            d = b[m] - f[m]
            lo, hi = bootstrap_by_game(d, games[m])
            rows.append({"group": name, "target": label, "pitches": int(m.sum()),
                         "base_logloss": b[m].mean(), "full_logloss": f[m].mean(),
                         "improvement_pct": 100 * d.mean() / b[m].mean(),
                         "ci_low_pct": 100 * lo / b[m].mean(), "ci_high_pct": 100 * hi / b[m].mean()})

    add("League, pitches with a previous pitch", has_prev, has_prev[swing])
    fb = ["FF", "SI", "FC"]
    is_fb, prev_fb = test["pt"].isin(fb).values, test["prev_pt"].isin(fb).values
    subsets = {
        "League, 2-strike counts": test["strikes"].values == 2,
        "League, breaking/offspeed after a fastball": prev_fb & ~is_fb,
        "League, fastball after breaking/offspeed": ~prev_fb & is_fb,
        "League, same pitch type repeated": test["same_type"].values == 1,
    }
    for name, m in subsets.items():
        add(name, has_prev & m, (has_prev & m)[swing])
    for name in pitcher_names:
        is_p = (test["player_name"] == name).values
        add(name, is_p & has_prev, (is_p & has_prev)[swing])
    return pd.DataFrame(rows)


def run_value_table(df):
    """Average run value (pitcher's view) of each non-contact outcome in each count."""
    t = df[df["outcome"] >= 0].groupby(["balls", "strikes", "outcome"])["rv"].mean()
    return {k: v for k, v in t.items()}


# --------------------------------------------------------------------------
# 3. Interactions (SHAP)
# --------------------------------------------------------------------------

def shap_interactions(model, sample, features):
    d = xgb.DMatrix(matrix(sample, features), enable_categorical=True)
    inter = model.predict(d, pred_interactions=True,
                          iteration_range=(0, model.best_iteration + 1))  # (n, class, F+1, F+1)
    return inter[:, :, :-1, :-1]


def interaction_table(inter, features, cls):
    """Mean |interaction| per feature pair for one outcome class (log-odds units, both halves summed)."""
    m = np.abs(inter[:, cls]).mean(axis=0)
    rows = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            rows.append({"feature_a": features[i], "feature_b": features[j],
                         "strength": 2 * m[i, j],
                         "involves_sequence": features[i] in SEQ_FEATURES or features[j] in SEQ_FEATURES})
    return pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)


def attribution_share(inter, features):
    """Share of all |SHAP| attribution (main + interaction) that belongs to sequence features."""
    a = np.abs(inter).sum(axis=(0, 1))
    seq = np.array([f in SEQ_FEATURES for f in features])
    total = a.sum()
    seq_part = a[seq][:, seq].sum() + a[seq][:, ~seq].sum()  # rows owned by sequence features
    return seq_part / total


# --------------------------------------------------------------------------
# 4. Pitcher-level sequence planning
# --------------------------------------------------------------------------

def pitcher_candidates(df, name):
    """Every (pitch type, location cell, batter side) the pitcher actually uses, with his typical traits."""
    p = df[df["player_name"] == name]
    if p.empty:
        raise ValueError(f"{name} not in league data")
    usage = p["pt"].value_counts(normalize=True)
    arsenal = [t for t in usage.index if usage[t] >= MIN_USAGE and t != "OTH"]
    rows = []
    for stand in ["R", "L"]:
        ps = p[p["stand"] == stand]
        side = -1.0 if stand == "R" else 1.0
        sz_top, sz_bot = ps["sz_top"].median(), ps["sz_bot"].median()
        for t in arsenal:
            pt = ps[ps["pt"] == t]
            if len(pt) < 30:
                continue
            traits = pt[PITCH_TRAITS].median()
            off_x = (pt["x_commit"] - pt["plate_x"]).median()
            off_z = (pt["z_commit"] - pt["plate_z"]).median()
            for gx, gx_name in GRID_X.items():
                for gz, gz_name in GRID_Z.items():
                    n = int(((pt["x_in"] - gx).abs() < SUPPORT_X).__and__((pt["z_norm"] - gz).abs() < SUPPORT_Z).sum())
                    if n < MIN_SUPPORT:
                        continue
                    plate_x = gx * side
                    plate_z = sz_bot + gz * (sz_top - sz_bot)
                    row = dict(traits)
                    row.update(pt=t, stand=stand, x_in=gx, z_norm=gz, support=n,
                               loc=f"{gz_name} / {gx_name}", label=f"{t} {gz_name} / {gx_name}",
                               plate_x=plate_x, plate_z=plate_z,
                               x_commit=plate_x + off_x, z_commit=plate_z + off_z,
                               same_side=float(stand == p["p_throws"].iloc[0]))
                    rows.append(row)
    return pd.DataFrame(rows), arsenal


PREV_COLS = ["prev_pt", "prev_result", "p_speed", "p_hb", "p_ivb", "p_xc", "p_zc",
             "p_px", "p_pz", "p_xin", "p_zn"]


def as_prev(c, result):
    """Describe candidate pitches as 'the previous pitch' for the next step."""
    return pd.DataFrame({"prev_pt": c["pt"].values, "prev_result": result,
                         "p_speed": c["release_speed"].values, "p_hb": c["hb_arm"].values,
                         "p_ivb": c["ivb"].values, "p_xc": c["x_commit"].values,
                         "p_zc": c["z_commit"].values, "p_px": c["plate_x"].values,
                         "p_pz": c["plate_z"].values, "p_xin": c["x_in"].values,
                         "p_zn": c["z_norm"].values})


def context_prevs(df, name, stand, balls, strikes):
    """Real previous pitches from this pitcher's plate appearances that reached this count."""
    p = df[(df["player_name"] == name) & (df["stand"] == stand) &
           (df["balls"] == balls) & (df["strikes"] == strikes) & df["has_prev"]]
    p = p.sample(min(N_CONTEXTS, len(p)), random_state=0)
    return pd.DataFrame({"prev_pt": p["prev_pt"].values, "prev_result": p["prev_result"].values,
                         "p_speed": p["prev_release_speed"].values, "p_hb": p["prev_hb_arm"].values,
                         "p_ivb": p["prev_ivb"].values, "p_xc": p["prev_x_commit"].values,
                         "p_zc": p["prev_z_commit"].values, "p_px": p["prev_plate_x"].values,
                         "p_pz": p["prev_plate_z"].values, "p_xin": p["prev_x_in"].values,
                         "p_zn": p["prev_z_norm"].values})


def build_rows(cands, prevs, balls, strikes, batter):
    """Feature rows for candidate pitches (row-aligned with prevs; prevs=None means first pitch)."""
    X = cands.reset_index(drop=True).copy()
    X["balls"], X["strikes"] = float(balls), float(strikes)
    X["pitch_number"] = float(balls + strikes + 1)
    X["n_thruorder_pitcher"] = 2.0
    for c in BATTER:
        X[c] = batter[c]
    if prevs is None:
        X["prev_pt"], X["prev_result"] = "START", "none"
        for c in SEQ_NUM:
            X[c] = np.nan
        X["same_type"] = 0.0
        return X
    P = prevs.reset_index(drop=True)
    X["prev_pt"], X["prev_result"] = P["prev_pt"].values, P["prev_result"].values
    X["prev_x_in"], X["prev_z_norm"] = P["p_xin"].values, P["p_zn"].values
    X["velo_diff"] = X["release_speed"] - P["p_speed"].values
    X["move_diff"] = np.hypot(X["hb_arm"] - P["p_hb"].values, X["ivb"] - P["p_ivb"].values)
    X["tunnel_dist"] = 12 * np.hypot(X["x_commit"] - P["p_xc"].values, X["z_commit"] - P["p_zc"].values)
    X["plate_sep"] = 12 * np.hypot(X["plate_x"] - P["p_px"].values, X["plate_z"] - P["p_pz"].values)
    X["dz"] = X["z_norm"] - P["p_zn"].values
    X["dx"] = X["x_in"] - P["p_xin"].values
    X["same_type"] = (X["pt"].values == P["prev_pt"].values).astype(float)
    return X


class Scorer:
    def __init__(self, outcome_model, contact_model, rv_table, features):
        self.om, self.cm, self.rv, self.features = outcome_model, contact_model, rv_table, features

    def score(self, rows):
        """Outcome probabilities and expected run value (pitcher's view, runs per pitch)."""
        probs = predict(self.om, rows, self.features)
        contact = predict(self.cm, rows, self.features)
        b, s = rows["balls"].astype(int).values, rows["strikes"].astype(int).values
        rv = np.column_stack([[self.rv[(bb, ss, k)] for bb, ss in zip(b, s)] for k in range(4)])
        xrv = (probs[:, :4] * rv).sum(1) + probs[:, 4] * contact
        return probs, xrv


def next_count(balls, strikes, outcome):
    """Count after a pitch, or None if the plate appearance ends."""
    if outcome == 0:
        return None if balls == 3 else (balls + 1, strikes)
    if outcome in (1, 2):
        return None if strikes == 2 else (balls, strikes + 1)
    if outcome == 3:
        return (balls, min(strikes + 1, 2))
    return None


def plan_two_pitches(scorer, df, name, cands, stand, balls, strikes, batter):
    """For each first pitch A: its xRV plus the expected value of the best follow-up B after each outcome."""
    C = cands[cands["stand"] == stand].reset_index(drop=True)
    n = len(C)
    if balls == 0 and strikes == 0:
        probs_a, xrv_a = scorer.score(build_rows(C, None, 0, 0, batter))
    else:
        ctx = context_prevs(df, name, stand, balls, strikes)
        k = len(ctx)
        rows = build_rows(C.loc[np.repeat(np.arange(n), k)], pd.concat([ctx] * n, ignore_index=True),
                          balls, strikes, batter)
        p, x = scorer.score(rows)
        probs_a, xrv_a = p.reshape(n, k, -1).mean(1), x.reshape(n, k).mean(1)

    total = xrv_a.copy()
    follow = {}
    for outcome, result in [(0, "ball"), (1, "called_strike"), (2, "whiff"), (3, "foul")]:
        nc = next_count(balls, strikes, outcome)
        if nc is None:
            continue
        rows = build_rows(C.loc[np.tile(np.arange(n), n)], as_prev(C.loc[np.repeat(np.arange(n), n)], result),
                          nc[0], nc[1], batter)
        _, x = scorer.score(rows)
        x = x.reshape(n, n)  # [A, B]
        best_b = x.argmax(1)
        total += probs_a[:, outcome] * x.max(1)
        follow[result] = (C["label"].values[best_b], x.max(1))
    out = C[["label", "pt", "support"]].copy()
    out["xrv_first"] = xrv_a
    out["p_whiff"] = probs_a[:, 2]
    out["p_strike"] = probs_a[:, 1] + probs_a[:, 2] + probs_a[:, 3]
    out["two_pitch_value"] = total
    for result, (labels, _) in follow.items():
        out[f"best_after_{result}"] = labels
    return out.sort_values("two_pitch_value", ascending=False).reset_index(drop=True)


def setup_grid(scorer, cands, stand, batter, balls=1, strikes=2, prev_result="called_strike"):
    """Fix the best put-away pitch; score it after every possible previous pitch."""
    C = cands[cands["stand"] == stand].reset_index(drop=True)
    n = len(C)
    rows = build_rows(C.loc[np.tile(np.arange(n), n)], as_prev(C.loc[np.repeat(np.arange(n), n)], prev_result),
                      balls, strikes, batter)
    probs, x = scorer.score(rows)
    x = x.reshape(n, n)                   # [prev, current]
    whiff = probs[:, 2].reshape(n, n)
    best_current = x.mean(0).argmax()     # best put-away on average over setups
    g = C[["pt", "x_in", "z_norm", "label"]].copy()
    g["putaway_xrv"] = x[:, best_current]
    g["putaway_whiff"] = whiff[:, best_current]
    return C["label"].iloc[best_current], g


# --------------------------------------------------------------------------
# 5. Charts
# --------------------------------------------------------------------------

LABELS = {
    "pt": "Pitch type", "prev_pt": "Previous pitch type", "prev_result": "Previous pitch result",
    "x_in": "Horizontal location", "z_norm": "Vertical location", "prev_x_in": "Prev. horizontal location",
    "prev_z_norm": "Prev. vertical location", "velo_diff": "Velo change", "move_diff": "Movement change",
    "tunnel_dist": "Separation at decision pt.", "plate_sep": "Separation at plate", "dz": "Vertical loc. change",
    "dx": "Horizontal loc. change", "same_type": "Same pitch type", "balls": "Balls", "strikes": "Strikes",
    "release_speed": "Velocity", "hb_arm": "Horizontal break", "ivb": "Induced vertical break",
    "velo_vs_fb": "Velo vs. primary FB", "ivb_vs_fb": "IVB vs. primary FB", "hb_vs_fb": "HB vs. primary FB",
    "b_chase": "Batter chase rate", "b_zwhiff": "Batter zone whiff rate", "b_swing": "Batter swing rate",
    "b_batspeed": "Batter bat speed", "pitch_number": "Pitch # in PA", "same_side": "Same-side matchup",
    "release_spin_rate": "Spin rate", "spin_axis_arm": "Spin axis", "release_extension": "Extension",
    "rel_x_arm": "Release side", "release_pos_z": "Release height", "arm_angle": "Arm angle",
    "n_thruorder_pitcher": "Times through order",
}


def lab(f):
    return LABELS.get(f, f)


def plot_interactions(tab, path, title, k=15):
    t = tab[tab["involves_sequence"]].head(k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(t) + 1.4))
    names = [f"{lab(a)} × {lab(b)}" for a, b in zip(t["feature_a"], t["feature_b"])]
    ax.barh(names, t["strength"], color=SERIES[0], height=0.6)
    ax.set_xlabel("Mean |SHAP interaction| (log-odds)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_dependence(sample, inter, features, pairs, cls, path, title):
    """How each top interaction behaves: interaction effect across feature A, split by feature B."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4.0), squeeze=False)
    for ax, (a, b) in zip(axes[0], pairs):
        i, j = features.index(a), features.index(b)
        val = 2 * inter[:, cls, i, j]
        xa, xb = sample[a], sample[b]
        if a in CATEGORIES:
            top = xa.value_counts().index[:8]
            keys, xpos, xt = xa, None, list(top)
        else:
            bins = pd.qcut(xa, 10, duplicates="drop")
            keys, xt = bins, None
        if b in CATEGORIES:
            groups = {g: (xb == g).values for g in xb.value_counts().index[:4]}
        else:
            q = pd.qcut(xb.rank(method="first"), 3, labels=["low", "mid", "high"])
            groups = {f"{lab(b)}: {g}": (q == g).values for g in ["low", "mid", "high"]}
        for k, (gname, m) in enumerate(groups.items()):
            s = pd.Series(val[m]).groupby(pd.Series(keys[m].values).astype(object)).mean()
            if xt is not None:
                s = s.reindex(xt)
                ax.plot(range(len(xt)), s.values, marker="o", color=SERIES[k], lw=2, ms=6, label=str(gname))
                ax.set_xticks(range(len(xt)), xt)
            else:
                mids = [iv.mid for iv in s.index]
                ax.plot(mids, s.values, marker="o", color=SERIES[k], lw=2, ms=6, label=str(gname))
        ax.axhline(0, color=INK2, lw=1, ls="--")
        ax.set_xlabel(lab(a))
        ax.set_ylabel("Interaction effect on whiff (log-odds)")
        ax.set_title(f"{lab(a)} × {lab(b)}", loc="left", fontsize=10)
        ax.grid(color=RULE, lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ["top", "right"]:
            ax.spines[s_].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_setup_grid(grids, putaways, short, path):
    """Rows: previous pitch type. Cols: previous pitch height. Value: put-away whiff% vs. average setup."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    z_levels = list(GRID_Z.keys())
    z_names = list(GRID_Z.values())
    mats = []
    for stand in ["R", "L"]:
        g = grids[stand]
        types = list(dict.fromkeys(g["pt"]))
        base = g["putaway_whiff"].mean()
        vals = np.full((len(types), len(z_levels)), np.nan)
        cnts = np.zeros_like(vals)
        for (t, z), s in g.groupby(["pt", "z_norm"]):
            i, j = types.index(t), z_levels.index(z)
            vals[i, j] = 100 * (s["putaway_whiff"].mean() - base)
            cnts[i, j] = 99  # model output; always shown
        mats.append((types, vals, cnts))
    vmax = max(1.0, max(np.nanmax(np.abs(v)) for _, v, _ in mats))
    for ax, stand, (types, vals, cnts) in zip(axes, ["R", "L"], mats):
        heatmap(ax, vals, cnts, types, [n.replace(" zone", "") for n in z_names], vmax, min_count=1)
        for t in ax.texts:
            t.set_text(t.get_text().split("\n")[0])
        ax.set_xlabel("Previous pitch height")
        ax.set_ylabel("Previous pitch type")
        ax.set_title(f"vs {stand}HB: before {putaways[stand]}", loc="left", fontsize=10)
    add_colorbar(fig, axes, vmax, "Put-away whiff chance vs. average setup (pp)")
    fig.suptitle(f"{short}: which setup pitch makes the 1-2 put-away pitch better?", x=0.01, ha="left",
                 fontweight="bold")
    fig.text(0.01, 0.01, "Hypothesis only: full league model with previous-pitch features, which did not beat the model "
             "without them on hold-out data. Previous result = called strike; averaged over side-to-side locations.",
             fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------

def fmt(df, floats=2):
    cols = list(df.columns)
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join(f"{v:.{floats}f}" if isinstance(v, (float, np.floating)) else str(v)
                                 for v in r.values) + " |\n"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--pitchers", nargs="+", default=DEFAULT_PITCHERS)
    ap.add_argument("--shap-sample", type=int, default=3000)
    args = ap.parse_args()
    out_dir = os.path.join(HERE, "outputs", f"league_{args.year}")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    df = load_league(args.year)
    valid_start, test_start = pd.Timestamp(f"{args.year}-07-14"), pd.Timestamp(f"{args.year}-08-01")
    is_train = df["game_date"] < valid_start
    is_valid = (df["game_date"] >= valid_start) & (df["game_date"] < test_start)
    is_test = df["game_date"] >= test_start
    batter_avg = add_batter_features(df, is_train)
    for c in ["pt", "prev_pt", "prev_result"]:
        CATEGORIES[c] = sorted(df[c].dropna().unique())
    log(f"loaded {len(df):,} pitches; train {is_train.sum():,} / valid {is_valid.sum():,} / test {is_test.sum():,}")

    model_rows = df["outcome"] >= 0
    tr, va, te = df[is_train & model_rows], df[is_valid & model_rows], df[is_test & model_rows]

    base = train(tr, va, BASE_FEATURES, "multi:softprob", "outcome")
    log(f"base outcome model: {base.best_iteration + 1} trees")
    full = train(tr, va, FULL_FEATURES, "multi:softprob", "outcome")
    log(f"full outcome model: {full.best_iteration + 1} trees")
    bip = lambda d: d[d["outcome"] == 4]
    contact = train(bip(tr), bip(va), FULL_FEATURES, "reg:squarederror", "rv")
    log(f"contact model: {contact.best_iteration + 1} trees")
    contact_base = train(bip(tr), bip(va), BASE_FEATURES, "reg:squarederror", "rv")

    # Sequence value on the held-out test set
    pb, pf = predict(base, te, BASE_FEATURES), predict(full, te, FULL_FEATURES)
    value = sequence_value(te, pb, pf, args.pitchers)
    value.to_csv(os.path.join(out_dir, "sequence_value.csv"), index=False)
    print(value.round(4).to_string(index=False))
    calib = pd.DataFrame({"outcome": OUTCOMES, "actual": np.bincount(te["outcome"], minlength=5) / len(te),
                          "predicted": pf.mean(0)})
    log("calibration on test:\n" + calib.round(4).to_string(index=False))
    c_pred = predict(contact, bip(te), FULL_FEATURES)
    c_r2 = 1 - ((bip(te)["rv"] - c_pred) ** 2).mean() / bip(te)["rv"].var()

    # Interactions
    sample = te[te["has_prev"]].sample(args.shap_sample, random_state=0)
    inter = shap_interactions(full, sample, FULL_FEATURES)
    share = attribution_share(inter, FULL_FEATURES)
    tabs = {}
    for cls, name in [(2, "whiff"), (1, "called_strike"), (0, "ball")]:
        tabs[name] = interaction_table(inter, FULL_FEATURES, cls)
        tabs[name].to_csv(os.path.join(out_dir, f"interactions_{name}.csv"), index=False)
    plot_interactions(tabs["whiff"], os.path.join(out_dir, "interactions_whiff.png"),
                      "Strongest interactions involving the previous pitch (whiff)")
    top_pairs = [(r.feature_a, r.feature_b) if r.feature_a in SEQ_FEATURES else (r.feature_b, r.feature_a)
                 for r in tabs["whiff"][tabs["whiff"]["involves_sequence"]].head(2).itertuples()]
    plot_dependence(sample, inter, FULL_FEATURES, top_pairs, 2,
                    os.path.join(out_dir, "interaction_dependence.png"),
                    "How the top sequence interactions change whiff odds")
    log(f"SHAP done; sequence features hold {100 * share:.1f}% of attribution")

    # Pitcher plans
    # Plans use the model WITHOUT sequence features (the one the test supports); the setup
    # grid uses the full model and is reported as an unvalidated hypothesis.
    rv_table = run_value_table(df[is_train])
    scorer = Scorer(base, contact_base, rv_table, BASE_FEATURES)
    seq_scorer = Scorer(full, contact, rv_table, FULL_FEATURES)
    report_sections = []
    for name in args.pitchers:
        short = name.split(",")[0]
        slug = short.lower().replace(" ", "_")
        cands, arsenal = pitcher_candidates(df, name)
        sections = [f"## {short}\n", f"Arsenal used: {', '.join(arsenal)}. "
                    f"{len(cands)} pitch type × location × batter-side options he throws at least "
                    f"{MIN_SUPPORT} times.\n"]
        grids, putaways = {}, {}
        for stand in ["R", "L"]:
            batter = {c: batter_avg[c] for c in BATTER}
            for (b, s) in [(0, 0), (1, 1)]:
                plan = plan_two_pitches(scorer, df, name, cands, stand, b, s, batter)
                plan.to_csv(os.path.join(out_dir, f"{slug}_plan_{b}{s}_vs{stand}.csv"), index=False)
                greedy = plan.sort_values("xrv_first", ascending=False).iloc[0]
                best = plan.iloc[0]
                gain = 100 * (best["two_pitch_value"] - greedy["two_pitch_value"])
                show = plan.head(5)[["label", "xrv_first", "two_pitch_value", "p_whiff",
                                     "best_after_called_strike"] +
                                    (["best_after_ball"] if "best_after_ball" in plan else [])].copy()
                show[["xrv_first", "two_pitch_value"]] *= 100
                show["p_whiff"] *= 100
                show = show.rename(columns={"xrv_first": "xRV/100 now", "two_pitch_value": "2-pitch xRV/100",
                                            "p_whiff": "whiff %", "best_after_called_strike": "then, after a strike",
                                            "best_after_ball": "then, after a ball"})
                sections.append(f"### {b}-{s} count vs {stand}HB\n")
                sections.append(f"Greedy pick (best single pitch): **{greedy['label']}**. "
                                f"Best two-pitch plan starts with **{best['label']}** "
                                f"(+{gain:.2f} runs per 100 over greedy).\n")
                sections.append(fmt(show))
            putaways[stand], grids[stand] = setup_grid(seq_scorer, cands, stand, batter)
            g = grids[stand].sort_values("putaway_xrv", ascending=False)
            spread = 100 * (g["putaway_xrv"].max() - g["putaway_xrv"].min())
            sections.append(f"**1-2 put-away vs {stand}HB: {putaways[stand]}.** Best setups: "
                            + "; ".join(g["label"].head(3)) + ". Worst: " + "; ".join(g["label"].tail(2))
                            + f". Spread between best and worst setup: {spread:.2f} runs per 100 "
                            "(full model; not supported by the hold-out test, so treat as a hypothesis).\n")
        plot_setup_grid(grids, putaways, short, os.path.join(out_dir, f"{slug}_setup.png"))
        sections.append(f"![]({slug}_setup.png)\n")
        report_sections += sections
        log(f"planned {short}")

    # Report
    L = [f"# League pitch sequencing model ({args.year})\n",
         f"Trained on {is_train.sum():,} pitches before {valid_start.date()}, early-stopped on "
         f"{is_valid.sum():,}, tested on {is_test.sum():,} pitches from {test_start.date()} on.\n",
         "## Does the previous pitch add information?\n",
         "Log-loss improvement of the model with sequence features over the same model without them, "
         "on the held-out test set. 95% CI from resampling games.\n",
         fmt(value[["group", "target", "pitches", "improvement_pct", "ci_low_pct", "ci_high_pct"]], 3),
         f"Sequence features hold **{100 * share:.1f}%** of total SHAP attribution (main effects + interactions). "
         f"Contact model R² on test balls in play: {c_r2:.3f}.\n",
         "Test-set calibration (share of pitches):\n", fmt(calib, 4),
         "## Interactions involving the previous pitch (whiff)\n",
         fmt(tabs["whiff"][tabs["whiff"]["involves_sequence"]].head(15)
             .assign(feature_a=lambda t: t["feature_a"].map(lab), feature_b=lambda t: t["feature_b"].map(lab))
             [["feature_a", "feature_b", "strength"]], 4),
         "![](interactions_whiff.png)\n", "![](interaction_dependence.png)\n",
         "## Pitcher plans\n",
         "xRV = expected change in run expectancy from the pitcher's side, per 100 pitches (higher is "
         "better for the pitcher). The 2-pitch value adds the expected value of the best follow-up after "
         "each outcome. Only pitch/location combinations the pitcher actually throws are considered. "
         "Batter = league-average hitter.\n",
         "Plans use the model **without** previous-pitch features, because the hold-out test found they "
         "add no predictive value. So the gain of a 2-pitch plan over greedy one-pitch picks comes from "
         "**count leverage** (which first pitch gets him to a count where his follow-up options are "
         "strongest), not from deception. Taking the best follow-up is slightly optimistic, more so in "
         "2-strike counts where options differ most.\n"]
    L += report_sections
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(L))
    log(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
