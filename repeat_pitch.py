"""
What happens when a pitcher throws the same pitch type twice in a row?

v3 (sequencing_league.py) found one place where the previous pitch adds predictive value:
when the pitch type is repeated. This script measures that effect directly.

Method
  * Cross-fitting: split games in half at random. Train the model WITHOUT previous-pitch
    features on one half (batter traits also from that half), predict the other half,
    then swap. Every pitch gets an honest prediction of what "should" happen given its
    type, velo, movement, location, count and batter, ignoring what came before.
  * Residual = actual - predicted, for each outcome (ball, called strike, whiff, foul,
    in play), swing rate, and run value.
  * Repeat effect = residual on repeated pitches minus residual on non-repeated pitches
    (both with a previous pitch), within the same group (pitch type, count, ...).
  * Run value two ways:
      outcome mix - counts the shift between balls/strikes/whiffs/fouls/contact, using
                    the count's run value for each and the contact model for balls in
                    play. Less noisy.
      total       - actual run value minus expected. Also includes contact quality.

Run:  python repeat_pitch.py [--year 2026]
Writes outputs/league_<year>/repeat/.
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sequencing_league as sl
from sequencing_patterns import INK2, RULE, SERIES, SURFACE, add_colorbar, heatmap

COUNTS = ["0-1", "1-0", "1-1", "0-2", "2-0", "2-1", "1-2", "3-0", "3-1", "2-2", "3-2"]
FASTBALLS = {"FF", "SI", "FC"}
MIN_CELL = 300   # repeated pitches needed to show a pitch type x count cell


# --------------------------------------------------------------------------
# Expected outcomes (cross-fitted, no previous-pitch features)
# --------------------------------------------------------------------------

def cross_fit(df, seed=0, log=print):
    games = df["game_pk"].unique()
    rng = np.random.default_rng(seed)
    fold_of = pd.Series(rng.integers(0, 2, len(games)), index=games)
    df["fold"] = df["game_pk"].map(fold_of).values
    probs = np.zeros((len(df), len(sl.OUTCOMES)))
    contact = np.zeros(len(df))
    model_rows = (df["outcome"] >= 0).values
    for k in (0, 1):
        train_mask = (df["fold"] != k).values
        sl.add_batter_features(df, pd.Series(train_mask, index=df.index))
        tr_games = df.loc[train_mask, "game_pk"].unique()
        va_games = set(rng.choice(tr_games, size=len(tr_games) // 10, replace=False))
        is_va = df["game_pk"].isin(va_games).values
        tr = df[train_mask & ~is_va & model_rows]
        va = df[train_mask & is_va & model_rows]
        om = sl.train(tr, va, sl.BASE_FEATURES, "multi:softprob", "outcome")
        cm = sl.train(tr[tr["outcome"] == 4], va[va["outcome"] == 4], sl.BASE_FEATURES, "reg:squarederror", "rv")
        held = (df["fold"] == k).values
        probs[held] = sl.predict(om, df[held], sl.BASE_FEATURES)
        contact[held] = sl.predict(cm, df[held], sl.BASE_FEATURES)
        log(f"fold {k}: outcome model {om.best_iteration + 1} trees, contact model {cm.best_iteration + 1} trees")
    return probs, contact


def add_residuals(df, probs, contact, rv_table):
    y = df["outcome"].values
    for k in range(len(sl.OUTCOMES)):
        df[f"p{k}"] = probs[:, k]
        df[f"y{k}"] = (y == k).astype(float)
    df["swing_p"] = probs[:, 2:].sum(1)
    df["swing_a"] = np.isin(y, [2, 3, 4]).astype(float)
    b, s = df["balls"].astype(int).values, df["strikes"].astype(int).values
    rv_k = np.column_stack([[rv_table.get((bb, ss, k), np.nan) for bb, ss in zip(b, s)] for k in range(4)])
    rv_k = np.column_stack([rv_k, contact])
    df["xrv"] = (probs * rv_k).sum(1)
    onehot = np.column_stack([(y == k) for k in range(5)]).astype(float)
    df["res_mix"] = (onehot * rv_k).sum(1) - df["xrv"]
    df["res_total"] = df["rv"] - df["xrv"]


def add_repeat_features(df):
    """Streak length of the same pitch type within the plate appearance, and how far the repeat moved."""
    new_run = (df["pt"] != df["prev_pt"]).values
    run_id = np.cumsum(new_run)
    df["streak"] = pd.Series(run_id).groupby(run_id).cumcount().values + 1
    df["repeat"] = df["has_prev"] & (df["same_type"] == 1)
    df["count"] = df["balls"].astype(int).astype(str) + "-" + df["strikes"].astype(int).astype(str)
    df["streak_group"] = np.select([df["streak"] == 1, df["streak"] == 2, df["streak"] == 3],
                                   ["1st (not a repeat)", "2nd in a row", "3rd in a row"], "4th+ in a row")
    df["spot"] = np.select([df["plate_sep"] < 6, df["plate_sep"] < 12],
                           ["Same spot (<6 in)", "Nearby (6-12 in)"], "Moved (12+ in)")
    df["fb_group"] = np.where(df["pt"].isin(FASTBALLS), "Fastballs (FF/SI/FC)", "Breaking/offspeed")


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

def summarize(d):
    n = len(d)
    out = {"pitches": n}
    for k, name in enumerate(sl.OUTCOMES):
        p = d[f"p{k}"]
        out[name] = 100 * (d[f"y{k}"].mean() - p.mean())
        out[f"{name}_se"] = 100 * np.sqrt((p * (1 - p)).sum()) / n
    sp = d["swing_p"]
    out["swing"] = 100 * (d["swing_a"].mean() - sp.mean())
    out["swing_se"] = 100 * np.sqrt((sp * (1 - sp)).sum()) / n
    out["swing_actual_pct"] = 100 * d["swing_a"].mean()
    for c in ["res_mix", "res_total"]:
        out[c] = 100 * d[c].mean()
        out[f"{c}_se"] = 100 * d[c].std() / np.sqrt(n)
    return pd.Series(out)


METRICS = sl.OUTCOMES + ["swing", "res_mix", "res_total"]


def effect(rep, non):
    """Repeat minus non-repeat for each metric, with a combined standard error."""
    out = {"repeats": rep["pitches"], "non_repeats": non["pitches"],
           "repeat_swing_pct": rep["swing_actual_pct"]}
    for m in METRICS:
        out[m] = rep[m] - non[m]
        out[f"{m}_se"] = np.sqrt(rep[f"{m}_se"] ** 2 + non[f"{m}_se"] ** 2)
    return pd.Series(out)


def effect_by(seq, keys):
    rows = []
    for key, g in seq.groupby(keys):
        rep, non = g[g["repeat"]], g[~g["repeat"]]
        if len(rep) < 50 or len(non) < 50:
            continue
        e = effect(summarize(rep), summarize(non))
        for k, v in zip(keys if isinstance(keys, list) else [keys], key if isinstance(key, tuple) else (key,)):
            e[k] = v
        rows.append(e)
    return pd.DataFrame(rows)


def bootstrap_effect(seq, metric, n_boot=500, seed=0):
    """95% CI for the overall repeat effect, resampling whole games."""
    g = seq.assign(r=seq["repeat"].astype(int)).groupby(["game_pk", "r"])
    agg = pd.DataFrame({"sum_res": g[metric].sum() - (g[metric.replace("y", "p")].sum()
                                                      if metric.startswith("y") else 0),
                        "n": g.size()}).unstack(fill_value=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    s1, n1 = agg[("sum_res", 1)].values[idx].sum(1), agg[("n", 1)].values[idx].sum(1)
    s0, n0 = agg[("sum_res", 0)].values[idx].sum(1), agg[("n", 0)].values[idx].sum(1)
    return np.percentile(100 * (s1 / n1 - s0 / n0), [2.5, 97.5])


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def style(ax):
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_outcomes(overall, path):
    names = {"ball": "Ball", "called_strike": "Called strike", "whiff": "Whiff", "foul": "Foul",
             "in_play": "Ball in play", "swing": "Swing (whiff + foul + in play)"}
    keys = list(names)[::-1]
    vals = [overall[k] for k in keys]
    err = [1.96 * overall[f"{k}_se"] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([names[k] for k in keys], vals, xerr=err, color=SERIES[0], height=0.55,
            error_kw=dict(ecolor=INK2, lw=1.2, capsize=3))
    ax.axvline(0, color=INK2, lw=1)
    for i, v in enumerate(vals):
        ax.text(v + (0.08 if v >= 0 else -0.08), i + 0.3, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=INK2)
    ax.set_xlabel("Repeated pitch vs. non-repeated, beyond what the pitch itself predicts (percentage points)")
    fig.suptitle("Repeating a pitch type: how the outcome mix shifts", x=0.01, ha="left", fontweight="bold")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_grid(tab, value, label, path, title, pitch_order):
    counts = [c for c in COUNTS if c in set(tab["count"])]
    enough = tab[tab["repeats"] >= MIN_CELL]
    pitch_order = [p for p in pitch_order if p in set(enough["pt"])]
    vals = np.full((len(pitch_order), len(counts)), np.nan)
    ns = np.zeros_like(vals)
    for _, r in tab.iterrows():
        if r["pt"] in pitch_order and r["count"] in counts:
            i, j = pitch_order.index(r["pt"]), counts.index(r["count"])
            vals[i, j], ns[i, j] = r[value], r["repeats"]
    shown = np.where(ns >= MIN_CELL, vals, np.nan)
    vmax = max(1.0, np.nanpercentile(np.abs(shown), 95))
    fig, ax = plt.subplots(figsize=(1.0 * len(counts) + 2.5, 0.55 * len(pitch_order) + 1.8))
    heatmap(ax, vals, ns, pitch_order, counts, vmax, min_count=MIN_CELL)
    for t in ax.texts:  # shorter labels: value, then n in hundreds
        parts = t.get_text().split("\n")
        if len(parts) == 2:
            t.set_text(f"{parts[0]}\n{parts[1]}")
            t.set_fontsize(7)
    ax.set_xlabel("Count (balls-strikes)")
    ax.set_ylabel("Pitch type (repeated)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    add_colorbar(fig, ax, vmax, label)
    fig.text(0.01, 0.01, f"Repeat minus non-repeat, same pitch type and count. n = repeated pitches; blank if n < {MIN_CELL}.",
             fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_contexts(sections, metric, label, path, title):
    rows, vals, errs, ypos, headers = [], [], [], [], []
    y = 0
    for head, tab, key in sections:
        headers.append((y, head))
        y += 1
        for _, r in tab.iterrows():
            rows.append(str(r[key]))
            vals.append(r[metric])
            errs.append(1.96 * r[f"{metric}_se"])
            ypos.append(y)
            y += 1
        y += 0.5
    fig, ax = plt.subplots(figsize=(8, 0.34 * y + 1.2))
    ax.errorbar(vals, ypos, xerr=errs, fmt="o", color=SERIES[0], ecolor=SERIES[0], ms=6, lw=1.6,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_yticks(ypos, rows)
    for yh, head in headers:
        ax.text(0.0, yh, head, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontweight="bold", fontsize=9, color="#0b0b0b")
    ax.set_ylim(y, -1)
    ax.set_xlabel(label)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def fmt_effect(tab, keycols):
    t = tab.copy()
    cols = keycols + ["repeats", "repeat_swing_pct", "swing", "called_strike", "ball", "whiff", "foul",
                      "in_play", "res_mix", "res_mix_se", "res_total"]
    t = t[cols].rename(columns={"repeat_swing_pct": "swing% (repeats)", "swing": "swing (pp)",
                                "called_strike": "called K (pp)", "ball": "ball (pp)", "whiff": "whiff (pp)",
                                "foul": "foul (pp)", "in_play": "in play (pp)", "res_mix": "RV/100 (mix)",
                                "res_mix_se": "± SE", "res_total": "RV/100 (total)"})
    t["repeats"] = t["repeats"].astype(int)
    return sl.fmt(t, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--pitchers", nargs="+", default=sl.DEFAULT_PITCHERS)
    args = ap.parse_args()
    out = os.path.join(sl.HERE, "outputs", f"league_{args.year}", "repeat")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    df = sl.load_league(args.year)
    for c in ["pt", "prev_pt", "prev_result"]:
        sl.CATEGORIES[c] = sorted(df[c].dropna().unique())
    log(f"loaded {len(df):,} pitches")
    probs, contact = cross_fit(df, log=log)
    add_residuals(df, probs, contact, sl.run_value_table(df))
    add_repeat_features(df)
    seq = df[df["has_prev"] & (df["outcome"] >= 0)].copy()
    rep, non = seq[seq["repeat"]], seq[~seq["repeat"]]
    log(f"{len(rep):,} repeated pitches, {len(non):,} non-repeated (both with a previous pitch)")

    # Controls: the model should be unbiased on non-repeats and on first pitches.
    first = df[~df["has_prev"] & (df["outcome"] >= 0)]
    controls = pd.DataFrame({"first pitches": summarize(first), "non-repeats": summarize(non),
                             "repeats": summarize(rep)}).T
    overall = effect(summarize(rep), summarize(non))
    boot = {m: bootstrap_effect(seq, m) for m in ["res_mix", "res_total"]}
    boot["swing"] = bootstrap_effect(seq.assign(y9=seq["swing_a"], p9=seq["swing_p"]), "y9")
    boot["called_strike"] = bootstrap_effect(seq, "y1")
    log("overall effect:\n" + overall.round(3).to_string())
    log(f"bootstrap CIs (by game): {({k: np.round(v, 3).tolist() for k, v in boot.items()})}")

    by_pt = effect_by(seq, "pt").sort_values("repeats", ascending=False)
    by_count = effect_by(seq, "count")
    by_count["order"] = by_count["count"].map({c: i for i, c in enumerate(COUNTS)})
    by_count = by_count.sort_values("order").drop(columns="order")
    by_prev = effect_by(seq, "prev_result")
    spot_rows = []
    for s in ["Same spot (<6 in)", "Nearby (6-12 in)", "Moved (12+ in)"]:
        e = effect(summarize(rep[rep["spot"] == s]), summarize(non))
        e["spot"] = s
        spot_rows.append(e)
    by_spot = pd.DataFrame(spot_rows)
    streak_rows = []
    for s in ["2nd in a row", "3rd in a row", "4th+ in a row"]:
        e = effect(summarize(rep[rep["streak_group"] == s]), summarize(non))
        e["streak"] = s
        streak_rows.append(e)
    by_streak = pd.DataFrame(streak_rows)
    by_fb = effect_by(seq, "fb_group")
    by_pt_count = effect_by(seq, ["pt", "count"])
    by_pitcher = pd.DataFrame([effect(summarize(rep[rep["player_name"] == n]),
                                      summarize(non[non["player_name"] == n])).rename(n) for n in args.pitchers])
    by_pitcher.insert(0, "pitcher", by_pitcher.index)

    for name, t in [("by_pitch_type", by_pt), ("by_count", by_count), ("by_prev_result", by_prev),
                    ("by_spot", by_spot), ("by_streak", by_streak), ("by_pitch_type_count", by_pt_count),
                    ("by_pitcher", by_pitcher), ("by_fastball", by_fb)]:
        t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    controls.to_csv(os.path.join(out, "controls.csv"))

    # Charts
    plot_outcomes(overall, os.path.join(out, "outcome_shift.png"))
    order = [p for p in by_pt["pt"] if p != "OTH"]
    plot_grid(by_pt_count, "swing", "Swing rate change (pp)", os.path.join(out, "swing_by_pitch_count.png"),
              "Repeating a pitch: change in swing rate by pitch type and count", order)
    plot_grid(by_pt_count, "res_mix", "Run value per 100 repeats (pitcher's view)",
              os.path.join(out, "rv_by_pitch_count.png"),
              "Repeating a pitch: run value by pitch type and count", order)
    plot_contexts([("Previous pitch result", by_prev, "prev_result"), ("Where the repeat went", by_spot, "spot"),
                   ("Streak", by_streak, "streak"), ("Pitch group", by_fb, "fb_group")],
                  "res_mix", "Run value per 100 repeated pitches vs. non-repeats (pitcher's view; + is good)",
                  os.path.join(out, "rv_by_context.png"), "When does repeating a pitch help or hurt?")

    # Season scale
    teams = 30
    per_team = len(rep) / teams
    runs_mix = overall["res_mix"] / 100 * per_team
    runs_total = overall["res_total"] / 100 * per_team

    L = [f"# Repeating a pitch type ({args.year})\n",
         "Expected outcomes come from the league model **without** previous-pitch features, cross-fitted "
         "(trained on half the games, predicting the other half). Effects are repeated pitches minus "
         "non-repeated pitches, beyond what each pitch's own type, velo, movement, location, count and "
         "batter predict. Run values are from the pitcher's side (+ = good for the pitcher). **RV (mix)** "
         "uses the shift in outcomes (balls, strikes, whiffs, fouls, contact) and is the less noisy measure; "
         "**RV (total)** also includes contact quality.\n",
         f"{len(rep):,} repeated pitches ({100 * len(rep) / len(seq):.1f}% of pitches with a previous pitch), "
         f"{len(non):,} non-repeated.\n",
         "## Overall\n",
         "| metric | effect | 95% CI (bootstrap by game) |\n|---|---|---|",
         f"| Swing rate | {overall['swing']:+.2f} pp | {boot['swing'][0]:+.2f} to {boot['swing'][1]:+.2f} |",
         f"| Called-strike rate | {overall['called_strike']:+.2f} pp | {boot['called_strike'][0]:+.2f} to {boot['called_strike'][1]:+.2f} |",
         f"| Ball rate | {overall['ball']:+.2f} pp | |",
         f"| Whiff rate (per pitch) | {overall['whiff']:+.2f} pp | |",
         f"| Foul rate | {overall['foul']:+.2f} pp | |",
         f"| In-play rate | {overall['in_play']:+.2f} pp | |",
         f"| Run value per 100 repeats (mix) | {overall['res_mix']:+.3f} | {boot['res_mix'][0]:+.3f} to {boot['res_mix'][1]:+.3f} |",
         f"| Run value per 100 repeats (total) | {overall['res_total']:+.3f} | {boot['res_total'][0]:+.3f} to {boot['res_total'][1]:+.3f} |",
         "",
         f"Scale: a team throws ~{per_team:,.0f} repeated pitches per season, so the observed edge adds up to "
         f"about {runs_mix:+.1f} runs per team-season (mix) or {runs_total:+.1f} (total). That is what repeats "
         "earned beyond expectation, **not** what a team would gain by repeating more: see caveats.\n",
         "![](outcome_shift.png)\n",
         "### Controls (residual = actual - expected, pp; should be near 0 for first pitches and non-repeats)\n",
         sl.fmt(controls[["pitches"] + METRICS].reset_index().rename(columns={"index": "group"}), 3),
         "## By pitch type\n", fmt_effect(by_pt, ["pt"]),
         "## By count\n", fmt_effect(by_count, ["count"]),
         "![](swing_by_pitch_count.png)\n", "![](rv_by_pitch_count.png)\n",
         "## By previous pitch result\n", fmt_effect(by_prev, ["prev_result"]),
         "## By where the repeat went (distance from the previous pitch at the plate)\n", fmt_effect(by_spot, ["spot"]),
         "## By streak length\n", fmt_effect(by_streak, ["streak"]),
         "## Fastballs vs. breaking/offspeed\n", fmt_effect(by_fb, ["fb_group"]),
         "![](rv_by_context.png)\n",
         "## The three pitchers (small samples)\n", fmt_effect(by_pitcher, ["pitcher"]),
         "## Caveats\n",
         "- **Selection.** Pitchers and catchers choose when to repeat, often after seeing the hitter is late "
         "or fooled (the effect is largest after a whiff). The model knows the hitter's season tendencies, not "
         "how he looks today, so part of the edge is good choices rather than an effect of repeating itself.\n"
         "- **Not causal.** \"Repeat more\" is not supported; \"these repeat situations work\" is.\n"
         "- **Per-pitcher numbers** are a few hundred pitches each and within noise.\n"]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
