"""
Which sequencing feature matters most? Let the model decide.

Instead of hand-picking a feature (e.g. "same pitch type repeated") and slicing by it,
this script gives a gradient-boosted model a broad pool of sequence features and lets
it find what matters.

Method
  1. Base model: predicts each pitch's outcome (ball, called strike, whiff, foul, in play)
     from the pitch itself, location, count and batter -- NO previous-pitch information.
     Cross-fitted: trained on half the games, predicting the other half.
  2. Residual model: a second xgboost model that STARTS from the base model's predictions
     (xgboost base_margin) and can only add what the base model missed. Anything it
     learns is sequencing signal (or base-model slack, see the placebo).
  3. Placebo: the same residual model given only current-pitch context, no sequence
     features. Its gain measures base-model slack; the sequence gain is full - placebo.
  4. Importance, on held-out games:
       permutation  - shuffle one feature (or a group of related features) and measure
                      how much of the sequencing gain is lost
       SHAP         - mean |contribution| of each feature, per outcome

Run:  python sequence_importance.py [--year 2026]
Writes outputs/league_<year>/importance/.
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

import repeat_pitch as rp
import sequencing_league as sl
from sequencing_patterns import INK2, RULE, SERIES

# Current-pitch context: lets the residual model find interactions (e.g. a sequence
# effect that only exists for splitters with 2 strikes).
CONTEXT = ["pt", "x_in", "z_norm", "balls", "strikes", "release_speed", "hb_arm", "ivb",
           "same_side", "pitch_number"]

# Candidate sequence features: raw previous-pitch traits AND differences, so the model
# can pick whichever description works best.
SEQ_POOL = ["prev_pt", "prev_result", "prev2_pt",
            "prev_x_in", "prev_z_norm", "prev_release_speed", "prev_hb_arm", "prev_ivb",
            "velo_diff", "move_diff", "tunnel_dist", "plate_sep", "dz", "dx",
            "same_type", "prev2_same", "streak", "seen_type_pa", "seen_type_game"]

GROUPS = {
    "Pitch-type pattern (prev type, same type, streak, 2 back)":
        ["prev_pt", "same_type", "prev2_pt", "prev2_same", "streak", "seen_type_pa"],
    "Previous pitch result": ["prev_result"],
    "Location change (prev location, dx, dz, plate separation)":
        ["prev_x_in", "prev_z_norm", "dx", "dz", "plate_sep"],
    "Velocity / movement change": ["prev_release_speed", "prev_hb_arm", "prev_ivb", "velo_diff", "move_diff"],
    "Tunneling (separation at decision point)": ["tunnel_dist"],
    "Earlier at-bats this game (same pitch type seen)": ["seen_type_game"],
}

PARAMS = dict(sl.XGB_PARAMS, objective="multi:softprob", num_class=5, eval_metric="mlogloss",
              eta=0.05, max_depth=5, min_child_weight=200)

LABELS = dict(sl.LABELS, prev2_pt="Pitch type 2 back", prev_release_speed="Prev. velocity",
              prev_hb_arm="Prev. horizontal break", prev_ivb="Prev. induced vertical break",
              prev2_same="Same type as 2 back", streak="Same-type streak length",
              seen_type_pa="Times this type seen in PA", seen_type_game="Times this type seen earlier in game")


def lab(f):
    return LABELS.get(f, f)


def add_candidates(df):
    rp.add_repeat_features(df)
    df["prev2_pt"] = df["prev2_pt"].fillna("NONE")
    df["prev2_same"] = np.where(df["prev2_pt"] == "NONE", np.nan, (df["pt"] == df["prev2_pt"]).astype(float))
    df["seen_type_pa"] = df.groupby(["pa_id", "pt"]).cumcount().astype(float)
    in_game = df.groupby(["game_pk", "pitcher", "batter", "pt"]).cumcount()
    df["seen_type_game"] = (in_game - df["seen_type_pa"]).astype(float)


def dmatrix(d, features, margin, label=None):
    m = xgb.DMatrix(sl.matrix(d, features), label=label, enable_categorical=True)
    m.set_base_margin(margin)
    return m


def fit_residual(tr, va, features, m_tr, m_va):
    dtr = dmatrix(tr, features, m_tr, tr["outcome"].values)
    dva = dmatrix(va, features, m_va, va["outcome"].values)
    return xgb.train(PARAMS, dtr, num_boost_round=2000, evals=[(dva, "valid")],
                     early_stopping_rounds=50, verbose_eval=False)


def predict(model, d, features, margin):
    return model.predict(dmatrix(d, features, margin), iteration_range=(0, model.best_iteration + 1))


def loss(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--perm-rows", type=int, default=60_000)
    ap.add_argument("--perm-repeats", type=int, default=2)
    args = ap.parse_args()
    out = os.path.join(sl.HERE, "outputs", f"league_{args.year}", "importance")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    df = sl.load_league(args.year)
    add_candidates(df)
    for c in ["pt", "prev_pt", "prev_result", "prev2_pt"]:
        sl.CATEGORIES[c] = sorted(df[c].dropna().unique())
    log(f"loaded {len(df):,} pitches")
    probs, _ = rp.cross_fit(df, log=log)
    margin_all = np.log(np.clip(probs, 1e-9, None))

    rows = (df["has_prev"] & (df["outcome"] >= 0)).values
    seq = df[rows].reset_index(drop=True)
    margin = margin_all[rows]
    y = seq["outcome"].values.astype(int)
    full_feats = CONTEXT + SEQ_POOL
    rng = np.random.default_rng(1)
    # Residual models train and test inside the same base-model fold, so all their margins
    # come from one base model. Games in each fold are split again: half train, half test.
    games_all = seq["game_pk"].unique()
    rsplit = pd.Series(rng.integers(0, 2, len(games_all)), index=games_all)
    seq["rsplit"] = seq["game_pk"].map(rsplit).values
    tested = np.zeros(len(seq), dtype=bool)

    held_loss = {"base": np.zeros(len(seq)), "placebo": np.zeros(len(seq)), "full": np.zeros(len(seq))}
    perm_rows, shap_parts = [], []
    for k in (0, 1):
        in_fold = (seq["fold"] == k).values
        is_tr, is_te = in_fold & (seq["rsplit"] == 0).values, in_fold & (seq["rsplit"] == 1).values
        tested |= is_te
        tr_games = seq.loc[is_tr, "game_pk"].unique()
        va_games = set(rng.choice(tr_games, size=len(tr_games) // 10, replace=False))
        is_va = seq["game_pk"].isin(va_games).values
        a, b = is_tr & ~is_va, is_tr & is_va
        models = {}
        for name, feats in [("placebo", CONTEXT), ("full", full_feats)]:
            models[name] = fit_residual(seq[a], seq[b], feats, margin[a], margin[b])
            log(f"fold {k} {name}: {models[name].best_iteration + 1} trees")
        te = seq[is_te]
        held_loss["base"][is_te] = loss(probs[rows][is_te], y[is_te])
        p_full = predict(models["full"], te, full_feats, margin[is_te])
        held_loss["full"][is_te] = loss(p_full, y[is_te])
        held_loss["placebo"][is_te] = loss(predict(models["placebo"], te, CONTEXT, margin[is_te]), y[is_te])

        # Permutation importance on a sample of held-out rows
        idx = rng.choice(np.where(is_te)[0], size=min(args.perm_rows, is_te.sum()), replace=False)
        sub, msub, ysub = seq.iloc[idx].reset_index(drop=True), margin[idx], y[idx]
        base_l = loss(predict(models["full"], sub, full_feats, msub), ysub).mean()
        items = [(f, [f]) for f in full_feats] + [(g, cols) for g, cols in GROUPS.items()]
        for name, cols in items:
            for r in range(args.perm_repeats):
                shuffled = sub.copy()
                perm = rng.permutation(len(sub))
                for c in cols:  # one shared permutation keeps related columns consistent
                    shuffled[c] = sub[c].values[perm]
                l = loss(predict(models["full"], shuffled, full_feats, msub), ysub).mean()
                perm_rows.append({"fold": k, "item": name, "is_group": name in GROUPS,
                                  "repeat": r, "increase": l - base_l})
        log(f"fold {k}: permutation importance done")

        # SHAP contributions (log-odds per outcome) on held-out rows
        s_idx = rng.choice(np.where(is_te)[0], size=min(15_000, is_te.sum()), replace=False)
        contrib = models["full"].predict(dmatrix(seq.iloc[s_idx], full_feats, margin[s_idx]),
                                         pred_contribs=True,
                                         iteration_range=(0, models["full"].best_iteration + 1))
        shap_parts.append((seq.iloc[s_idx].reset_index(drop=True), contrib[:, :, :-1]))

    # Held-out gains (test rows only)
    for key in held_loss:
        held_loss[key] = held_loss[key][tested]
    games = seq["game_pk"].values[tested]
    base_mean = held_loss["base"].mean()
    gains = {}
    for name in ["placebo", "full"]:
        d = held_loss["base"] - held_loss[name]
        lo, hi = sl.bootstrap_by_game(d, games)
        gains[name] = (100 * d.mean() / base_mean, 100 * lo / base_mean, 100 * hi / base_mean)
    d_seq = held_loss["placebo"] - held_loss["full"]
    lo, hi = sl.bootstrap_by_game(d_seq, games)
    seq_gain = d_seq.mean()
    gains["sequence (full - placebo)"] = (100 * seq_gain / base_mean, 100 * lo / base_mean, 100 * hi / base_mean)
    gain_tab = pd.DataFrame([{"model": k, "logloss_improvement_pct": v[0], "ci_low": v[1], "ci_high": v[2]}
                             for k, v in gains.items()])
    log("held-out gains over base:\n" + gain_tab.round(4).to_string(index=False))

    # Importance tables, as % of the full model's gain over the placebo
    perm = pd.DataFrame(perm_rows)
    imp = (perm.groupby(["item", "is_group"])["increase"].agg(["mean", "std"]).reset_index()
           .sort_values("mean", ascending=False))
    full_gain = (held_loss["base"] - held_loss["full"]).mean()
    imp["pct_of_sequence_gain"] = 100 * imp["mean"] / full_gain
    imp["kind"] = np.where(imp["is_group"], "group",
                           np.where(imp["item"].isin(SEQ_POOL), "sequence", "current-pitch context"))
    imp.to_csv(os.path.join(out, "permutation_importance.csv"), index=False)
    gain_tab.to_csv(os.path.join(out, "heldout_gains.csv"), index=False)

    shap_df = pd.concat([s for s, _ in shap_parts], ignore_index=True)
    contrib = np.concatenate([c for _, c in shap_parts])
    shap_tab = pd.DataFrame({"feature": full_feats,
                             **{f"{o}": np.abs(contrib[:, i]).mean(0) for i, o in enumerate(sl.OUTCOMES)}})
    shap_tab["total"] = shap_tab[sl.OUTCOMES].sum(1)
    shap_tab = shap_tab.sort_values("total", ascending=False)
    shap_tab.to_csv(os.path.join(out, "shap_importance.csv"), index=False)
    log("permutation importance:\n" + imp[["item", "kind", "mean", "pct_of_sequence_gain"]].head(20).round(5).to_string(index=False))
    log("SHAP:\n" + shap_tab.head(12).round(4).to_string(index=False))

    # Charts
    plot_importance(imp[~imp["is_group"]].head(15), os.path.join(out, "permutation_features.png"),
                    "What the residual model relies on (held-out games)")
    plot_importance(imp[imp["is_group"]], os.path.join(out, "permutation_groups.png"),
                    "Sequence feature groups, shuffled together")
    top_seq = [f for f in imp.loc[imp["kind"] == "sequence", "item"].head(2)]
    plot_dependence(shap_df, contrib, full_feats, top_seq, os.path.join(out, "top_feature_effects.png"))

    write_report(out, gain_tab, imp, shap_tab, top_seq)
    log(f"wrote {out}")


def plot_importance(t, path, title):
    t = t.iloc[::-1]
    names = [lab(i) if i in LABELS or i in sl.LABELS else i for i in t["item"]]
    colors = [SERIES[0] if k != "current-pitch context" else "#a9a8a3" for k in t["kind"]]
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(t) + 1.5))
    ax.barh(names, t["pct_of_sequence_gain"], color=colors, height=0.6)
    ax.axvline(0, color=INK2, lw=1)
    for i, v in enumerate(t["pct_of_sequence_gain"]):
        ax.text(v, i, f" {v:.0f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK2)
    ax.set_xlabel("Log-loss increase when shuffled, as % of the model's total gain over the base model")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    if (t["kind"] == "current-pitch context").any():
        fig.text(0.01, 0.01, "Blue = sequence feature. Gray = current-pitch context (only matters through "
                 "interactions with sequence features or base-model slack).", fontsize=7.5, color=INK2)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_dependence(sample, contrib, feats, top, path):
    """Mean SHAP contribution to each outcome across the values of the top sequence features."""
    fig, axes = plt.subplots(1, len(top), figsize=(5.4 * len(top), 4.0), squeeze=False)
    for ax, f in zip(axes[0], top):
        j = feats.index(f)
        x = sample[f]
        if f in sl.CATEGORIES:
            keys = x.astype(str)
            order = list(x.value_counts().index[:8].astype(str))
        else:
            keys = pd.qcut(x.rank(method="first"), 8, labels=False)
            order = list(range(8))
            mids = x.groupby(keys).median()
        for i, (o, color) in enumerate(zip(["ball", "called_strike", "whiff", "in_play"],
                                           [SERIES[1], SERIES[3], SERIES[0], SERIES[2]])):
            k = sl.OUTCOMES.index(o)
            m = pd.Series(contrib[:, k, j]).groupby(keys.values).mean().reindex(order)
            xs = range(len(order)) if f in sl.CATEGORIES else mids.reindex(order).values
            ax.plot(xs, m.values, marker="o", color=color, lw=2, ms=6, label=o.replace("_", " "))
        if f in sl.CATEGORIES:
            ax.set_xticks(range(len(order)), order)
        ax.axhline(0, color=INK2, lw=1, ls="--")
        ax.set_xlabel(lab(f))
        ax.set_ylabel("Contribution (log-odds)")
        ax.set_title(lab(f), loc="left", fontsize=10)
        ax.grid(color=RULE, lw=0.6)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("How the top sequence features shift outcomes", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(out, gain_tab, imp, shap_tab, top_seq):
    t = imp.copy()
    t["item"] = [lab(i) if not g else i for i, g in zip(t["item"], t["is_group"])]
    s = shap_tab.copy()
    s["feature"] = s["feature"].map(lab)
    L = ["# Which sequencing features matter? (model-chosen)\n",
         "A residual xgboost model starts from the base model's predictions (no previous-pitch info) and "
         "learns only what it missed, from a pool of sequence features plus current-pitch context. "
         "Everything below is measured on held-out games.\n",
         "## Is there sequencing signal to explain?\n",
         "Log-loss improvement over the base model (95% CI, bootstrap by game). The placebo gets only "
         "current-pitch context, so its gain is base-model slack and should be about zero. Importance is "
         "the log-loss increase when a feature is shuffled, as a % of the full model's gain over the base "
         "model (above 100% means the model is worse than base without it).\n",
         sl.fmt(gain_tab, 4),
         "## Feature groups (shuffled together)\n",
         sl.fmt(t[t["is_group"]][["item", "pct_of_sequence_gain"]], 1),
         "![](permutation_groups.png)\n",
         "## Individual features\n",
         "Shuffling one feature at a time understates features that share information with others "
         "(e.g. same type and streak), so read this with the group table.\n",
         sl.fmt(t[~t["is_group"]][["item", "kind", "pct_of_sequence_gain"]].head(20), 1),
         "![](permutation_features.png)\n",
         "## SHAP: which outcomes each feature moves (mean |log-odds|)\n",
         sl.fmt(s.head(15), 4),
         f"![](top_feature_effects.png)\n"]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
