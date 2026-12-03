"""
Pitch sequencing analysis, v2.

v1 (stuff_vs_sequencing.py) picked one "best" pitch, labeled the most frequently
thrown other pitch as its setup pitch, and compared raw whiff rates. Three problems:
  1. Frequency is not effectiveness. The most common pitch is not necessarily the
     pitch that sets up the best pitch.
  2. Raw whiff rates mix sequencing with everything else: a splitter after a
     fastball is often thrown in a 2-strike count, below the zone, which would get
     whiffs regardless of what came before.
  3. at_bat_number restarts every game, so grouping on it alone mixed pitches from
     different games into one plate appearance.

This version:
  * Builds an "expected" model for every pitch from its own traits only: pitch type,
    velocity, movement, location (relative to the batter's zone), count, batter
    side. Predictions are out-of-fold (grouped by game) so a pitch never grades
    itself.
  * Measures sequencing as the RESIDUAL: whiffs above expected (WOE) and
    called-strikes-plus-whiffs above expected (CSW OE). If the previous pitch
    matters, it shows up in what the pitch's own traits can't explain.
  * Ranks EVERY preceding pitch (type and location) instead of only the most common.
    Small samples are shrunk toward zero and patterns get false-discovery-rate
    adjusted q-values.
  * Tests whether sequence features (velocity change, movement change, location
    change, tunnel distance at the hitter's decision point) add predictive value.
  * Mines 2- and 3-pitch patterns using pitch type + location band.

Run:  python sequencing_patterns.py
Writes CSVs, PNG charts and report.md to outputs/sequencing/.
"""

import os
import warnings

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs", "sequencing")

PITCHERS = [
    {"name": "Yamamoto, Yoshinobu", "file": "yamamoto.csv", "short": "Yamamoto"},
    {"name": "Skubal, Tarik", "file": "skubal.csv", "short": "Skubal"},
    {"name": "Skenes, Paul", "file": "skenes.csv", "short": "Skenes"},
]

WHIFF_OUTCOMES = {"swinging_strike", "swinging_strike_blocked", "foul_tip"}
SWING_OUTCOMES = WHIFF_OUTCOMES | {"foul", "hit_into_play"}
BUNT_OUTCOMES = {"foul_bunt", "missed_bunt", "bunt_foul_tip"}

MIN_PITCH_TYPE = 50      # pitch types thrown fewer times are grouped as "OTH"
MIN_TARGET_PITCHES = 100  # pitch types analyzed as a "target" pitch
SHRINK_SWINGS = 25        # pseudo-swings that pull a small group's residual toward 0
SHRINK_PITCHES = 50       # same, for per-pitch metrics (CSW)
MIN_PATTERN_SWINGS = 15   # minimum swings for a pattern to be reported
COMMIT_TIME = 0.167       # seconds before the plate when a hitter must commit (~23 ft)
ZONE_HALF_WIDTH = 0.83    # ft: half the plate (8.5 in) plus a ball radius
N_SEEDS = 5               # repeats of grouped cross-validation

BASE_NUM = ["release_speed", "pfx_x", "pfx_z", "release_spin_rate",
            "x_in", "z_norm", "balls", "strikes", "stand_R"]
BASE_CAT = ["pt"]
SEQ_NUM = ["same_type", "velo_diff", "move_diff", "tunnel_dist",
           "plate_sep", "dz", "dx"]
SEQ_CAT = ["prev_pt", "prev_result"]

# Features for the interpretable residual model. Units shown in the report.
GLM_FEATURES = {
    "same_type": "Same pitch type as previous (yes vs no)",
    "abs_velo_diff": "Velocity change from previous pitch (mph)",
    "move_diff": "Movement change from previous pitch (in)",
    "tunnel_dist": "Separation at decision point (in)",
    "abs_dz": "Vertical location change (zone heights)",
    "abs_dx": "Horizontal location change (ft)",
}

V_BANDS = ["Up", "Mid", "Down"]
H_BANDS = ["In", "Mid", "Away"]


# --------------------------------------------------------------------------
# 1. Load and build features
# --------------------------------------------------------------------------

def load_pitcher(path, name):
    """Load one pitcher's Statcast data and add outcome, location and sequence features."""
    df = pd.read_csv(path)
    df = df[(df["player_name"] == name) & (df["game_type"] == "R")].copy()
    if df.empty:
        raise ValueError(f"{name} not found in {path}")

    # A plate appearance is unique by game + at-bat number (at_bat_number restarts each game).
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    df["pa_id"] = df["game_pk"].astype(str) + "_" + df["at_bat_number"].astype(str)

    # Group rare pitch types so they don't create tiny categories.
    df["pitch_type"] = df["pitch_type"].fillna("UN")
    counts = df["pitch_type"].value_counts()
    df["pt"] = np.where(df["pitch_type"].map(counts) >= MIN_PITCH_TYPE, df["pitch_type"], "OTH")

    add_outcomes(df)
    add_location(df)
    add_trajectory(df)
    add_sequence(df)
    return df


def add_outcomes(df):
    d = df["description"]
    df["is_bunt"] = d.isin(BUNT_OUTCOMES)
    df["swing"] = d.isin(SWING_OUTCOMES)
    df["whiff"] = d.isin(WHIFF_OUTCOMES)
    df["csw"] = df["whiff"] | (d == "called_strike")
    df["in_zone"] = df["zone"] <= 9
    df["chase"] = df["swing"] & ~df["in_zone"]
    df["rv"] = df["delta_pitcher_run_exp"]  # positive = good for the pitcher
    df["stand_R"] = (df["stand"] == "R").astype(float)


def add_location(df):
    """Location relative to the batter: x_in > 0 is inside, z_norm is 0 at the bottom of the zone, 1 at the top."""
    # plate_x is from the catcher's view; a right-handed batter stands on the negative side.
    side = np.where(df["stand"] == "R", -1.0, 1.0)
    df["x_in"] = df["plate_x"] * side
    df["z_norm"] = (df["plate_z"] - df["sz_bot"]) / (df["sz_top"] - df["sz_bot"])
    df["vband"] = np.select([df["z_norm"] > 2 / 3, df["z_norm"] < 1 / 3], ["Up", "Down"], "Mid")
    third = ZONE_HALF_WIDTH / 3
    df["hband"] = np.select([df["x_in"] > third, df["x_in"] < -third], ["In", "Away"], "Mid")


def add_trajectory(df):
    """Ball position at the hitter's decision point, from Statcast's constant-acceleration fit.

    vx0/vy0/vz0 and ax/ay/az describe the pitch at y = 50 ft. We find when the ball
    reaches the front of the plate, then step back COMMIT_TIME seconds.
    """
    y_plate = 17 / 12
    a, b, c = 0.5 * df["ay"], df["vy0"], 50 - y_plate
    t_plate = (-b - np.sqrt(b ** 2 - 4 * a * c)) / (2 * a)
    t_commit = t_plate - COMMIT_TIME
    for axis, vel, acc, plate in [("x", "vx0", "ax", "plate_x"), ("z", "vz0", "az", "plate_z")]:
        start = df[plate] - (df[vel] * t_plate + 0.5 * df[acc] * t_plate ** 2)
        df[f"{axis}_commit"] = start + df[vel] * t_commit + 0.5 * df[acc] * t_commit ** 2


def add_sequence(df):
    """Features describing the previous pitch(es) in the same plate appearance."""
    g = df.groupby("pa_id", sort=False)
    lag_cols = ["pt", "vband", "hband", "release_speed", "pfx_x", "pfx_z", "x_in", "z_norm",
                "x_commit", "z_commit", "plate_x", "plate_z", "description"]
    for col in lag_cols:
        df[f"prev_{col}"] = g[col].shift(1)
    df["prev2_pt"] = g["pt"].shift(2)

    df["has_prev"] = df["prev_pt"].notna()
    df["prev_pt"] = df["prev_pt"].fillna("START")
    df["same_type"] = (df["pt"] == df["prev_pt"]).astype(float)
    df["velo_diff"] = df["release_speed"] - df["prev_release_speed"]
    df["abs_velo_diff"] = df["velo_diff"].abs()
    df["move_diff"] = 12 * np.hypot(df["pfx_x"] - df["prev_pfx_x"], df["pfx_z"] - df["prev_pfx_z"])
    df["tunnel_dist"] = 12 * np.hypot(df["x_commit"] - df["prev_x_commit"],
                                      df["z_commit"] - df["prev_z_commit"])
    df["plate_sep"] = 12 * np.hypot(df["plate_x"] - df["prev_plate_x"],
                                    df["plate_z"] - df["prev_plate_z"])
    df["dz"] = df["z_norm"] - df["prev_z_norm"]
    df["dx"] = df["x_in"] - df["prev_x_in"]
    df["abs_dz"] = df["dz"].abs()
    df["abs_dx"] = df["dx"].abs()

    prev_desc = df["prev_description"]
    df["prev_result"] = np.select(
        [prev_desc.isin(WHIFF_OUTCOMES), prev_desc == "called_strike",
         prev_desc.isin(["ball", "blocked_ball", "pitchout"]), prev_desc.isin(["foul"] + list(BUNT_OUTCOMES))],
        ["whiff", "called_strike", "ball", "foul"], "none")

    df["token"] = df["pt"] + " " + df["vband"]
    df["prev_token"] = np.where(df["has_prev"], df["prev_pt"] + " " + df["prev_vband"].astype(str), "START")


# --------------------------------------------------------------------------
# 2. Expected-outcome models (the pitch's own traits, no sequence information)
# --------------------------------------------------------------------------

def make_X(df, num_cols, cat_cols):
    X = df[num_cols].astype(float).copy()
    for c in cat_cols:
        X[c] = pd.Categorical(df[c]).codes
    mask = [False] * len(num_cols) + [True] * len(cat_cols)
    return X, np.array(mask)


def gbm(cat_mask):
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
        l2_regularization=1.0, categorical_features=cat_mask, random_state=0)


def oof_predict(X, y, groups, cat_mask, seed=0, n_splits=5):
    """Out-of-fold predictions, folds grouped by game so no game is in train and test."""
    pred = np.zeros(len(y))
    folds = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in folds.split(X, y, groups):
        model = gbm(cat_mask).fit(X.iloc[tr], y[tr])
        pred[te] = model.predict_proba(X.iloc[te])[:, 1]
    return np.clip(pred, 1e-4, 1 - 1e-4)


def add_expected(df):
    """xWhiff (per swing) and xCSW (per pitch) from the pitch's own traits only."""
    df["xwhiff"] = np.nan
    swings = df["swing"] & ~df["is_bunt"]
    X, m = make_X(df[swings], BASE_NUM, BASE_CAT)
    preds = np.mean([oof_predict(X, df.loc[swings, "whiff"].values, df.loc[swings, "game_pk"].values, m, s)
                     for s in range(N_SEEDS)], axis=0)
    df.loc[swings, "xwhiff"] = preds

    df["xcsw"] = np.nan
    pitches = ~df["is_bunt"]
    X, m = make_X(df[pitches], BASE_NUM, BASE_CAT)
    preds = np.mean([oof_predict(X, df.loc[pitches, "csw"].values, df.loc[pitches, "game_pk"].values, m, s)
                     for s in range(N_SEEDS)], axis=0)
    df.loc[pitches, "xcsw"] = preds


# --------------------------------------------------------------------------
# 3. Summaries
# --------------------------------------------------------------------------

def summarize(s):
    """Outcome summary for a group of pitches, with residuals vs. expected."""
    s = s[~s["is_bunt"]]
    sw = s[s["swing"]]
    n_sw = len(sw)
    whiffs, xwhiffs = sw["whiff"].sum(), sw["xwhiff"].sum()
    var = (sw["xwhiff"] * (1 - sw["xwhiff"])).sum()
    csw, xcsw = s["csw"].sum(), s["xcsw"].sum()
    var_csw = (s["xcsw"] * (1 - s["xcsw"])).sum()
    ooz = s[~s["in_zone"]]
    return pd.Series({
        "pitches": len(s),
        "swings": n_sw,
        "whiff_pct": 100 * whiffs / n_sw if n_sw else np.nan,
        "xwhiff_pct": 100 * xwhiffs / n_sw if n_sw else np.nan,
        # Whiffs over expected per 100 swings, shrunk toward 0 for small samples.
        "woe": 100 * (whiffs - xwhiffs) / (n_sw + SHRINK_SWINGS),
        "woe_z": (whiffs - xwhiffs) / np.sqrt(var) if var > 0 else np.nan,
        "csw_pct": 100 * csw / len(s) if len(s) else np.nan,
        "csw_oe": 100 * (csw - xcsw) / (len(s) + SHRINK_PITCHES),
        "csw_z": (csw - xcsw) / np.sqrt(var_csw) if var_csw > 0 else np.nan,
        "chase_pct": 100 * ooz["swing"].mean() if len(ooz) else np.nan,
        "rv_per100": 100 * s["rv"].mean() if len(s) else np.nan,
    })


def group_summary(df, keys):
    out = df.groupby(keys).apply(summarize, include_groups=False).reset_index()
    out[["pitches", "swings"]] = out[["pitches", "swings"]].astype(int)
    return out


def add_qvalues(table, zcol="woe_z", qcol="q"):
    """Two-sided p-values from z, then Benjamini-Hochberg q-values (many patterns are tested)."""
    z = table[zcol].fillna(0)
    p = 2 * norm.sf(z.abs())
    table[qcol] = multipletests(p, method="fdr_bh")[1] if len(p) else []
    return table


def setup_tables(df):
    """For every target pitch, rank every preceding pitch type by whiffs over expected."""
    counts = df["pt"].value_counts()
    targets = [p for p in counts.index if counts[p] >= MIN_TARGET_PITCHES and p != "OTH"]
    rows = []
    for t in targets:
        tab = group_summary(df[df["pt"] == t], ["prev_pt"])
        tab.insert(0, "target", t)
        rows.append(tab)
    return pd.concat(rows, ignore_index=True), targets


def old_vs_new(df, setup, targets):
    """Compare v1's frequency rule against the effectiveness ranking, for every target pitch."""
    out = []
    for t in targets:
        tab = setup[(setup["target"] == t) & (setup["prev_pt"] != "START") & (setup["swings"] >= 20)]
        if tab.empty:
            continue
        most_common = df.loc[(df["pt"] == t) & df["has_prev"], "prev_pt"].mode()[0]
        best = tab.sort_values("woe", ascending=False).iloc[0]
        worst = tab.sort_values("woe").iloc[0]
        common_row = tab[tab["prev_pt"] == most_common]
        out.append({
            "target": t,
            "most_common_prev": most_common,
            "most_common_woe": common_row["woe"].iloc[0] if len(common_row) else np.nan,
            "best_prev": best["prev_pt"], "best_woe": best["woe"], "best_z": best["woe_z"],
            "best_swings": best["swings"],
            "worst_prev": worst["prev_pt"], "worst_woe": worst["woe"], "worst_z": worst["woe_z"],
        })
    return pd.DataFrame(out)


def pattern_tables(df):
    """2-pitch (type + height) and 3-pitch (type) patterns, plus 2-strike putaway pairs."""
    seq = df[df["has_prev"]]
    two = group_summary(seq, ["prev_token", "token"])
    two = add_qvalues(two[two["swings"] >= MIN_PATTERN_SWINGS].copy())
    two.insert(0, "pattern", two["prev_token"] + " -> " + two["token"])

    three_df = seq[seq["prev2_pt"].notna()]
    three = group_summary(three_df, ["prev2_pt", "prev_pt", "pt"])
    three = add_qvalues(three[three["swings"] >= MIN_PATTERN_SWINGS].copy())
    three.insert(0, "pattern", three["prev2_pt"] + " -> " + three["prev_pt"] + " -> " + three["pt"])

    put = group_summary(seq[seq["strikes"] == 2], ["prev_pt", "pt"])
    put = add_qvalues(put[put["swings"] >= MIN_PATTERN_SWINGS].copy())
    put.insert(0, "pattern", put["prev_pt"] + " -> " + put["pt"] + " (2 strikes)")

    cols = ["pattern", "pitches", "swings", "whiff_pct", "xwhiff_pct", "woe", "woe_z", "q",
            "csw_pct", "csw_oe", "chase_pct", "rv_per100"]
    return {k: v[cols].sort_values("woe", ascending=False).reset_index(drop=True)
            for k, v in {"two_pitch": two, "three_pitch": three, "putaway": put}.items()}


# --------------------------------------------------------------------------
# 4. Does sequence information add predictive value?
# --------------------------------------------------------------------------

def sequencing_value(df, outcome):
    """Cross-validated log loss with vs. without sequence features (pitches with a previous pitch)."""
    if outcome == "whiff":
        sub = df[df["has_prev"] & df["swing"] & ~df["is_bunt"]]
    else:
        sub = df[df["has_prev"] & ~df["is_bunt"]]
    y, groups = sub[outcome].values.astype(int), sub["game_pk"].values
    Xb, mb = make_X(sub, BASE_NUM, BASE_CAT)
    Xf, mf = make_X(sub, BASE_NUM + SEQ_NUM, BASE_CAT + SEQ_CAT)
    deltas = []
    for seed in range(N_SEEDS):
        lb = log_loss(y, oof_predict(Xb, y, groups, mb, seed))
        lf = log_loss(y, oof_predict(Xf, y, groups, mf, seed))
        deltas.append((lb - lf) / lb * 100)
    return {"outcome": outcome, "n": len(sub),
            "improvement_pct": float(np.mean(deltas)),
            "seeds_improved": int(np.sum(np.array(deltas) > 0)), "seeds": N_SEEDS}


def residual_glm(frames, outcome, xcol):
    """Logistic regression of the outcome on sequence features, with the expected rate as an offset.

    The offset means coefficients only explain what the pitch's own traits don't.
    Standard errors are clustered by game. Continuous features are per 1 SD.
    """
    sub = pd.concat(frames, ignore_index=True)
    if outcome == "whiff":
        sub = sub[sub["has_prev"] & sub["swing"] & ~sub["is_bunt"]]
    else:
        sub = sub[sub["has_prev"] & ~sub["is_bunt"]]
    feats = list(GLM_FEATURES)
    X = sub[feats].astype(float).copy()
    sds = {}
    for f in feats:
        if f != "same_type":
            sds[f] = X[f].std()
            X[f] = (X[f] - X[f].mean()) / sds[f]
    if sub["pitcher"].nunique() > 1:
        X = X.join(pd.get_dummies(sub["pitcher"], prefix="p", drop_first=True, dtype=float))
    X = sm.add_constant(X)
    p = sub[xcol].clip(1e-4, 1 - 1e-4)
    res = sm.GLM(sub[outcome].astype(float), X, family=sm.families.Binomial(),
                 offset=np.log(p / (1 - p))).fit(cov_type="cluster",
                                                  cov_kwds={"groups": pd.factorize(sub["game_pk"])[0]})
    ci = res.conf_int()
    return pd.DataFrame({
        "feature": feats,
        "label": [GLM_FEATURES[f] for f in feats],
        "one_sd": [sds.get(f, np.nan) for f in feats],
        "odds_ratio": np.exp(res.params[feats].values),
        "ci_low": np.exp(ci.loc[feats, 0].values),
        "ci_high": np.exp(ci.loc[feats, 1].values),
        "p": res.pvalues[feats].values,
        "n": len(sub),
    })


# --------------------------------------------------------------------------
# 5. Charts
# --------------------------------------------------------------------------

SURFACE, INK, INK2, RULE = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d3"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "D", "^"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": RULE, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
})


def heatmap(ax, values, counts, rows, cols, vmax, min_count=10):
    """Diverging heatmap: blue = more whiffs than expected, red = fewer. Cells below min_count are blank."""
    shown = np.where(counts >= min_count, values, np.nan)
    ax.imshow(shown, cmap=DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if counts[i, j] >= min_count and not np.isnan(values[i, j]):
                ax.text(j, i, f"{values[i, j]:+.1f}\nn={int(counts[i, j])}", ha="center", va="center",
                        fontsize=8, color=INK)
            else:
                ax.text(j, i, "–", ha="center", va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def add_colorbar(fig, ax, vmax, label):
    sm_ = plt.cm.ScalarMappable(cmap=DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax))
    cb = fig.colorbar(sm_, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(label, color=INK2)
    cb.outline.set_visible(False)


def plot_setup_heatmap(setup, short, path):
    tab = setup.copy()
    targets = list(dict.fromkeys(tab["target"]))
    prevs = ["START"] + [p for p in targets if p != "START"]
    prevs += [p for p in tab["prev_pt"].unique() if p not in prevs]
    vals = np.full((len(prevs), len(targets)), np.nan)
    cnts = np.zeros_like(vals)
    for _, r in tab.iterrows():
        i, j = prevs.index(r["prev_pt"]), targets.index(r["target"])
        vals[i, j], cnts[i, j] = r["woe"], r["swings"]
    vmax = max(4.0, np.nanmax(np.abs(np.where(cnts >= 10, vals, np.nan))))
    fig, ax = plt.subplots(figsize=(1.3 * len(targets) + 2.5, 0.6 * len(prevs) + 1.8))
    heatmap(ax, vals, cnts, prevs, targets, vmax)
    ax.set_xlabel("Current pitch")
    ax.set_ylabel("Previous pitch in the at-bat")
    ax.set_title(f"{short}: whiffs above expected by previous pitch", loc="left")
    add_colorbar(fig, ax, vmax, "Whiffs above expected per 100 swings")
    fig.text(0.01, 0.01, "Expected = pitch type, velo, movement, location, count, batter side. "
             "Shrunk toward 0; n = swings; blank if n < 10.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_location_transitions(df, short, best_pitch, path):
    """Left: previous height vs current height (all pitches). Right: previous pitch's location before the best pitch."""
    seq = df[df["has_prev"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    tab = group_summary(seq, ["prev_vband", "vband"])
    vals = np.full((3, 3), np.nan)
    cnts = np.zeros((3, 3))
    for _, r in tab.iterrows():
        i, j = V_BANDS.index(r["prev_vband"]), V_BANDS.index(r["vband"])
        vals[i, j], cnts[i, j] = r["woe"], r["swings"]

    tab2 = group_summary(seq[seq["pt"] == best_pitch], ["prev_vband", "prev_hband"])
    vals2 = np.full((3, 3), np.nan)
    cnts2 = np.zeros((3, 3))
    for _, r in tab2.iterrows():
        i, j = V_BANDS.index(r["prev_vband"]), H_BANDS.index(r["prev_hband"])
        vals2[i, j], cnts2[i, j] = r["woe"], r["swings"]

    vmax = max(4.0, np.nanmax(np.abs(np.concatenate([
        np.where(cnts >= 10, vals, np.nan).ravel(), np.where(cnts2 >= 10, vals2, np.nan).ravel()]))))
    heatmap(axes[0], vals, cnts, V_BANDS, V_BANDS, vmax)
    axes[0].set_xlabel("Current pitch height")
    axes[0].set_ylabel("Previous pitch height")
    axes[0].set_title("All pitches: changing eye level", loc="left")
    heatmap(axes[1], vals2, cnts2, V_BANDS, H_BANDS, vmax)
    axes[1].set_xlabel("Previous pitch side (In = inside to batter)")
    axes[1].set_ylabel("Previous pitch height")
    axes[1].set_title(f"{best_pitch}: where the previous pitch was", loc="left")
    add_colorbar(fig, axes, vmax, "Whiffs above expected per 100 swings")
    fig.suptitle(f"{short}: location sequencing", x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.01, "Bands are thirds of the batter's zone, extended outside it. n = swings; blank if n < 10.",
             fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_glm(glm_tables, path, title):
    labels = list(GLM_FEATURES.values())
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    k = len(glm_tables)
    offsets = np.linspace(-0.27, 0.27, k)
    for idx, (name, tab) in enumerate(glm_tables.items()):
        y = np.arange(len(labels)) + offsets[idx]
        ax.hlines(y, tab["ci_low"], tab["ci_high"], color=SERIES[idx], lw=2)
        ax.plot(tab["odds_ratio"], y, MARKERS[idx], color=SERIES[idx], ms=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, linestyle="none")
    ax.axvline(1, color=INK2, lw=1, ls="--")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([0.5, 0.67, 1, 1.5, 2], ["0.5", "0.67", "1", "1.5", "2"])
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio vs. expected, per 1 SD (same type: yes vs no)\nRight of 1 = helps the pitcher")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
# 6. Report
# --------------------------------------------------------------------------

def fmt_table(df, cols, floatfmt="{:+.1f}"):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    lines = []
    for _, r in df[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else (f"{v:.2f}" if c in ("q", "woe_z", "z") else floatfmt.format(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def write_report(results, glm_whiff, glm_csw, path):
    L = ["# Pitch sequencing v2: patterns, location and setup pitches\n",
         "All numbers are residuals: what happened minus what the pitch's own type, velocity, "
         "movement, location, count and batter side predict. **WOE** = whiffs above expected per "
         "100 swings (shrunk toward 0 for small samples). **z** is the residual in standard errors; "
         "**q** is a false-discovery-rate adjusted p-value across all patterns tested for that pitcher.\n"]

    L.append("## Does knowing the previous pitch improve predictions?\n")
    L.append("Gradient-boosted model, cross-validated by game, with vs. without sequence features "
             "(previous pitch type and result, velocity/movement/location change, tunnel distance).\n")
    L.append("| Pitcher | Outcome | Pitches | Log-loss improvement | Seeds improved |\n|---|---|---|---|---|")
    for r in results:
        for v in r["value"]:
            L.append(f"| {r['short']} | {v['outcome']} | {v['n']} | {v['improvement_pct']:+.2f}% | "
                     f"{v['seeds_improved']}/{v['seeds']} |")
    L.append("\n## Which sequence features matter (all three pitchers pooled)\n")
    for name, tab in [("Whiff per swing", glm_whiff["Pooled"]), ("CSW per pitch", glm_csw["Pooled"])]:
        L.append(f"**{name}** (n = {int(tab['n'].iloc[0])})\n")
        L.append("| Feature | 1 SD | Odds ratio | 95% CI | p |\n|---|---|---|---|---|")
        for _, x in tab.iterrows():
            sd = "" if np.isnan(x["one_sd"]) else f"{x['one_sd']:.2f}"
            L.append(f"| {x['label']} | {sd} | {x['odds_ratio']:.2f} | {x['ci_low']:.2f}–{x['ci_high']:.2f} | {x['p']:.3f} |")
        L.append("")
    L.append("![](glm_whiff.png)\n")

    for r in results:
        L.append(f"## {r['short']}\n")
        L.append(f"Pitches: {r['n']}. Best pitch by raw whiff rate (v1's definition): **{r['best_pitch']}**.\n")
        L.append("### Setup pitch: most common vs. most effective\n")
        L.append(fmt_table(r["old_vs_new"], ["target", "most_common_prev", "most_common_woe", "best_prev",
                                              "best_woe", "best_z", "best_swings", "worst_prev", "worst_woe", "worst_z"]))
        L.append(f"![]({r['slug']}_setup_heatmap.png)\n")
        L.append(f"![]({r['slug']}_location.png)\n")
        cols = ["pattern", "swings", "whiff_pct", "xwhiff_pct", "woe", "woe_z", "q", "csw_oe", "chase_pct"]
        for key, title in [("two_pitch", "Top 2-pitch patterns (type + height)"),
                           ("putaway", "Top 2-strike putaway pairs"),
                           ("three_pitch", "Top 3-pitch patterns")]:
            L.append(f"### {title}\n")
            L.append(fmt_table(r["patterns"][key].head(8), cols))
        L.append("### Weakest 2-pitch patterns\n")
        L.append(fmt_table(r["patterns"]["two_pitch"].tail(5).iloc[::-1], cols))
    with open(path, "w") as f:
        f.write("\n".join(L))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def analyze(p):
    path = os.path.join(HERE, p["file"])
    df = load_pitcher(path, p["name"])
    df["pitcher"] = p["short"]
    add_expected(df)
    slug = p["short"].lower()

    setup, targets = setup_tables(df)
    raw = df[df["pt"].isin(targets) & df["swing"] & ~df["is_bunt"]].groupby("pt")["whiff"].mean()
    best_pitch = raw.idxmax()
    comparison = old_vs_new(df, setup, targets)
    patterns = pattern_tables(df)
    value = [sequencing_value(df, "whiff"), sequencing_value(df, "csw")]

    setup.to_csv(os.path.join(OUT_DIR, f"{slug}_setup_table.csv"), index=False)
    for k, v in patterns.items():
        v.to_csv(os.path.join(OUT_DIR, f"{slug}_patterns_{k}.csv"), index=False)
    plot_setup_heatmap(setup, p["short"], os.path.join(OUT_DIR, f"{slug}_setup_heatmap.png"))
    plot_location_transitions(df, p["short"], best_pitch, os.path.join(OUT_DIR, f"{slug}_location.png"))

    print(f"\n{'=' * 72}\n{p['short']}: {len(df)} pitches, best pitch by whiff rate = {best_pitch}")
    print(comparison.round(2).to_string(index=False))
    for v in value:
        print(f"  sequence features vs. no sequence ({v['outcome']}): log loss {v['improvement_pct']:+.2f}% "
              f"({v['seeds_improved']}/{v['seeds']} seeds better)")
    print("  top 2-pitch patterns:")
    print(patterns["two_pitch"].head(5)[["pattern", "swings", "woe", "woe_z", "q"]].round(2).to_string(index=False))

    return {"short": p["short"], "slug": slug, "n": len(df), "df": df, "best_pitch": best_pitch,
            "old_vs_new": comparison, "patterns": patterns, "value": value}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = [analyze(p) for p in PITCHERS]
    frames = {r["short"]: r["df"] for r in results}

    glm_whiff = {"Pooled": residual_glm(list(frames.values()), "whiff", "xwhiff")}
    glm_csw = {"Pooled": residual_glm(list(frames.values()), "csw", "xcsw")}
    for name, f in frames.items():
        glm_whiff[name] = residual_glm([f], "whiff", "xwhiff")
        glm_csw[name] = residual_glm([f], "csw", "xcsw")
    pd.concat([t.assign(group=g) for g, t in glm_whiff.items()]).to_csv(
        os.path.join(OUT_DIR, "glm_whiff.csv"), index=False)
    pd.concat([t.assign(group=g) for g, t in glm_csw.items()]).to_csv(
        os.path.join(OUT_DIR, "glm_csw.csv"), index=False)
    plot_glm(glm_whiff, os.path.join(OUT_DIR, "glm_whiff.png"),
             "Which sequence features add whiffs beyond the pitch itself?")
    plot_glm(glm_csw, os.path.join(OUT_DIR, "glm_csw.png"),
             "Which sequence features add called strikes + whiffs?")

    print(f"\n{'=' * 72}\nPooled residual model (whiff per swing):")
    print(glm_whiff["Pooled"][["label", "odds_ratio", "ci_low", "ci_high", "p"]].round(3).to_string(index=False))
    print("\nPooled residual model (CSW per pitch):")
    print(glm_csw["Pooled"][["label", "odds_ratio", "ci_low", "ci_high", "p"]].round(3).to_string(index=False))

    write_report(results, glm_whiff, glm_csw, os.path.join(OUT_DIR, "report.md"))
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
