"""
A pitcher's most effective pitch sequences over his career.

Combines two sources of evidence:
  * League prior - xgboost models trained on a full league season WITHOUT this pitcher:
      base model      outcome probabilities from the pitch itself (stuff, location, count, batter)
      residual model  what the previous pitch(es) add (location change, tunneling, velo change,
                      previous result, pitch-type pattern), boosted from the base model
      contact model   run value of balls in play
  * His own career - what actually happened after each 2- and 3-pitch pattern.

Each pattern's value is a weighted blend: the league model's estimate for exactly those
pitches, pulled toward his actual results as the sample grows (empirical Bayes; the weight
is estimated from the data). Values are run value per 100 pitches above the average pitch
in the same count (pitcher's view, + is good), split into:
  stuff     - the second pitch on its own (base model)
  sequence  - what the league model adds for the previous pitch
  his own   - how much better or worse his results were than the league model expects

Run:  python career_sequences.py --pitcher-id 669373 --name "Skubal, Tarik"
Needs data/pitchers/<last>_<id>.parquet (career pitches) and data/statcast_<year>/ (league).
"""

import argparse
import glob
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sequence_importance as si
import sequencing_league as sl
from sequencing_patterns import INK, INK2, RULE, SERIES, SURFACE, add_colorbar, heatmap

# Fixed categorical order (blue, orange, aqua, yellow, magenta, green, violet, red)
PALETTE8 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MIN_PATTERN = 25     # pitches needed to report a pattern
MIN_USAGE = 0.03     # pitch types below this career share are grouped as "OTH"
REGION_V = {"Up": "up", "Mid": "mid", "Down": "down"}


def region(df):
    """Six regions relative to the batter: height thirds of his zone (extended outside it) x inside/away."""
    side = np.where(df["x_in"] >= 0, "in", "away")
    return df["vband"].map(REGION_V) + "-" + side


# --------------------------------------------------------------------------
# League prior
# --------------------------------------------------------------------------

def train_prior(league, rng, log):
    """Base + contact models on half the league games; residual sequence model on the other half."""
    games = league["game_pk"].unique()
    half = set(rng.choice(games, size=len(games) // 2, replace=False))
    in_a = league["game_pk"].isin(half).values
    sl.add_batter_features(league, pd.Series(in_a, index=league.index))
    rows = (league["outcome"] >= 0).values

    def split(mask):
        g = league.loc[mask, "game_pk"].unique()
        va = set(rng.choice(g, size=len(g) // 10, replace=False))
        is_va = league["game_pk"].isin(va).values
        return league[mask & ~is_va], league[mask & is_va]

    tr, va = split(in_a & rows)
    base = sl.train(tr, va, sl.BASE_FEATURES, "multi:softprob", "outcome")
    contact = sl.train(tr[tr["outcome"] == 4], va[va["outcome"] == 4], sl.BASE_FEATURES, "reg:squarederror", "rv")
    log(f"base model {base.best_iteration + 1} trees, contact model {contact.best_iteration + 1} trees")

    b_rows = ~in_a & rows & league["has_prev"].values
    tr, va = split(b_rows)
    m_tr = np.log(np.clip(sl.predict(base, tr, sl.BASE_FEATURES), 1e-9, None))
    m_va = np.log(np.clip(sl.predict(base, va, sl.BASE_FEATURES), 1e-9, None))
    resid = si.fit_residual(tr, va, si.CONTEXT + si.SEQ_POOL, m_tr, m_va)
    log(f"residual sequence model {resid.best_iteration + 1} trees")
    return base, contact, resid


def score(p, base, contact, resid, rv_table, count_baseline):
    """Expected run value of each pitch with and without sequence information, plus its actual value."""
    probs_b = sl.predict(base, p, sl.BASE_FEATURES)
    probs_f = probs_b.copy()
    hp = p["has_prev"].values
    if hp.any():
        probs_f[hp] = si.predict(resid, p[hp], si.CONTEXT + si.SEQ_POOL, np.log(np.clip(probs_b[hp], 1e-9, None)))
    c = sl.predict(contact, p, sl.BASE_FEATURES)
    b, s = p["balls"].astype(int).values, p["strikes"].astype(int).values
    rv_k = np.column_stack([[rv_table[(bb, ss, k)] for bb, ss in zip(b, s)] for k in range(4)] + [c])
    y = p["outcome"].values
    onehot = np.column_stack([(y == k) for k in range(5)]).astype(float)
    baseline = p["count"].map(count_baseline).values
    p["v_stuff"] = 100 * ((probs_b * rv_k).sum(1) - baseline)
    p["v_model"] = 100 * ((probs_f * rv_k).sum(1) - baseline)
    p["v_actual"] = 100 * ((onehot * rv_k).sum(1) - baseline)        # outcome mix (contact = expected)
    p["v_actual_total"] = 100 * (p["rv"].values - baseline)          # includes contact quality
    p["p_whiff"] = probs_f[:, 2]


# --------------------------------------------------------------------------
# Pattern estimates
# --------------------------------------------------------------------------

def prior_strength(d, key):
    """Empirical-Bayes weight: how many pitches of his own data equal the league model's estimate."""
    r = d["v_actual"] - d["v_model"]
    sigma2 = r.var()
    g = r.groupby(d[key]).agg(["mean", "count"])
    g = g[g["count"] >= 10]
    tau2 = max(np.average((g["mean"] - np.average(g["mean"], weights=g["count"])) ** 2, weights=g["count"])
               - sigma2 / g["count"].mean(), 1e-6)
    return float(np.clip(sigma2 / tau2, 20, 5000)), sigma2


def patterns(d, key, k, sigma2):
    g = d.groupby(key).agg(pitches=("v_actual", "size"), actual=("v_actual", "mean"),
                           actual_total=("v_actual_total", "mean"), model=("v_model", "mean"),
                           stuff=("v_stuff", "mean"), whiff_model=("p_whiff", "mean"),
                           whiff_actual=("whiff", "mean"))
    g["value"] = (g["pitches"] * g["actual"] + k * g["model"]) / (g["pitches"] + k)
    g["sequence"] = g["model"] - g["stuff"]
    g["his_own"] = g["value"] - g["model"]
    g["se"] = np.sqrt(sigma2 / (g["pitches"] + k))
    g[["whiff_model", "whiff_actual"]] *= 100
    return g[g["pitches"] >= MIN_PATTERN].sort_values("value", ascending=False).reset_index()


def stability(d, key, split_year):
    """Do his deviations from the league model repeat? Correlate pattern residuals across career halves."""
    d = d.assign(res=d["v_actual"] - d["v_model"], early=d["season"] < split_year)
    g = d.groupby([key, "early"])["res"].agg(["mean", "count"]).unstack("early")
    g = g.dropna()
    g = g[(g[("count", True)] >= 20) & (g[("count", False)] >= 20)]
    w = np.sqrt(g[("count", True)] * g[("count", False)])
    x, y = g[("mean", True)], g[("mean", False)]
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    r = np.sum(w * (x - xm) * (y - ym)) / np.sqrt(np.sum(w * (x - xm) ** 2) * np.sum(w * (y - ym) ** 2))
    # Does the league model predict his actual pattern results?
    m = d.groupby(key).agg(a=("v_actual", "mean"), m=("v_model", "mean"), n=("v_actual", "size"))
    m = m[m["n"] >= 40]
    r_model = np.corrcoef(m["a"], m["m"])[0, 1]
    return {"patterns_compared": len(g), "residual_corr_across_halves": r, "model_vs_actual_corr": r_model}


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def style(ax):
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_top(tab, label_col, path, title, n=12):
    t = tab.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(t) + 1.6))
    y = np.arange(len(t))
    ax.barh(y, t["value"], xerr=1.96 * t["se"], color=SERIES[0], height=0.6,
            error_kw=dict(ecolor=INK2, lw=1, capsize=2), label="Estimated value (career + league model)")
    ax.plot(t["stuff"], y, "|", color=INK, ms=16, mew=2.5, label="Second pitch on its own (stuff + location)")
    ax.set_yticks(y, [f"{a}   (n={n_})" for a, n_ in zip(t[label_col], t["pitches"])])
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Run value per 100 pitches vs. average pitch in the same count (pitcher's view)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_transition(tab, types, path, title):
    vals = np.full((len(types), len(types)), np.nan)
    cnt = np.zeros_like(vals)
    for _, r in tab.iterrows():
        a, b = r["prev_pt"], r["pt"]
        if a in types and b in types:
            vals[types.index(a), types.index(b)], cnt[types.index(a), types.index(b)] = r["value"], r["pitches"]
    vmax = max(1.0, np.nanmax(np.abs(vals)))
    fig, ax = plt.subplots(figsize=(1.2 * len(types) + 3, 0.75 * len(types) + 2))
    heatmap(ax, vals, cnt, types, types, vmax, min_count=MIN_PATTERN)
    ax.set_xlabel("Second pitch")
    ax.set_ylabel("First pitch")
    add_colorbar(fig, ax, vmax, "Run value per 100 vs. count average")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.01, f"Value of the second pitch. n = pairs; blank if n < {MIN_PATTERN}.", fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_usage(p, types, path, short):
    u = (p[p["pt"].isin(types)].groupby(["season", "pt"]).size().unstack(fill_value=0))
    u = 100 * u.div(p.groupby("season").size(), axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, t in enumerate(types):
        if t in u:
            ax.plot(u.index, u[t], marker="o", color=PALETTE8[i], lw=2, ms=6, label=t)
            ax.text(u.index[-1] + 0.1, u[t].iloc[-1], t, va="center", fontsize=9, color=INK2)
    ax.set_ylabel("% of pitches")
    ax.set_xticks(u.index)
    ax.grid(axis="y", color=RULE, lw=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=len(types), loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    fig.suptitle(f"{short}: pitch mix by season", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pitcher-id", type=int, default=669373)
    ap.add_argument("--name", default="Skubal, Tarik")
    ap.add_argument("--league-year", type=int, default=2026)
    args = ap.parse_args()
    short = args.name.split(",")[0]
    slug = short.lower()
    out = os.path.join(sl.HERE, "outputs", f"career_{slug}")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    # League, without this pitcher
    league = sl.load_league(args.league_year)
    league = league[league["pitcher"] != args.pitcher_id].reset_index(drop=True)
    si.add_candidates(league)
    keep_types = set(league["pt"].unique()) - {"OTH"}

    # Career pitches (regular season + postseason, no spring training)
    raw = pd.read_parquet(glob.glob(os.path.join(sl.HERE, "data", "pitchers", f"*_{args.pitcher_id}.parquet"))[0])
    raw = raw[raw["game_type"].isin(["R", "F", "D", "L", "W"])]
    p = sl.prepare(raw, keep_types=keep_types)
    usage = p["pt"].value_counts(normalize=True)
    minor = [t for t in usage.index if usage[t] < MIN_USAGE]
    p.loc[p["pt"].isin(minor), "pt"] = "OTH"
    p["prev_pt"] = p["prev_pt"].where(~p["prev_pt"].isin(minor), "OTH")
    si.add_candidates(p)
    for c in ["pt", "prev_pt", "prev_result", "prev2_pt"]:
        sl.CATEGORIES[c] = sorted(set(league[c].dropna()) | set(p[c].dropna()))
    log(f"league {len(league):,} pitches (without {short}); {short} career {len(p):,} pitches, "
        f"seasons {sorted(p['season'].unique())}")

    base, contact, resid = train_prior(league, rng, log)
    sl.add_batter_features(p, None, source=league)  # batter traits from the league season
    rv_table = sl.run_value_table(league)
    lg = league[league["outcome"] >= 0]
    b, s = lg["balls"].astype(int).values, lg["strikes"].astype(int).values
    k = lg["outcome"].values
    lg_val = np.array([rv_table[(bb, ss, kk)] if kk < 4 else np.nan for bb, ss, kk in zip(b, s, k)])
    lg_val = np.where(k == 4, lg["rv"].values, lg_val)
    count_baseline = pd.Series(lg_val).groupby(lg["count"].values).mean().to_dict()

    p = p[p["outcome"] >= 0].copy()
    score(p, base, contact, resid, rv_table, count_baseline)
    p["region"] = region(p)
    p["token"] = p["pt"] + " " + p["region"]
    p["prev_region"] = np.where(p["has_prev"], p["prev_vband"].map(REGION_V).fillna("") + "-" +
                                np.where(p["prev_x_in"] >= 0, "in", "away"), "")
    p["prev_token"] = np.where(p["has_prev"], p["prev_pt"] + " " + p["prev_region"], "START")
    p["two_strikes"] = p["strikes"] == 2
    seq = p[p["has_prev"]].copy()
    seq["pair"] = seq["prev_token"] + "  →  " + seq["token"]
    seq["pair_type"] = seq["prev_pt"] + " → " + seq["pt"]
    seq3 = seq[seq["prev2_pt"] != "NONE"].copy()
    seq3["triple"] = seq3["prev2_pt"] + " → " + seq3["prev_pt"] + " → " + seq3["token"]
    log(f"scored {len(p):,} pitches ({len(seq):,} with a previous pitch)")

    # Pattern tables
    k2, s2 = prior_strength(seq, "pair")
    k1, s1 = prior_strength(seq, "pair_type")
    k3, s3 = prior_strength(seq3, "triple")
    tabs = {
        "pairs_all": patterns(seq, "pair", k2, s2),
        "pairs_two_strikes": patterns(seq[seq["two_strikes"]], "pair", k2, s2),
        "pairs_early": patterns(seq[seq["strikes"] < 2], "pair", k2, s2),
        "pair_types": patterns(seq, ["prev_pt", "pt"], k1, s1),
        "triples": patterns(seq3, "triple", k3, s3),
        "triples_two_strikes": patterns(seq3[seq3["two_strikes"]], "triple", k3, s3),
    }
    for name, t in tabs.items():
        t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    log(f"prior strength (pitches): pairs {k2:.0f}, type pairs {k1:.0f}, triples {k3:.0f}")

    # Stability across career halves
    split_year = 2025
    stab = {key: stability(seq, key, split_year) for key in ["pair", "pair_type"]}
    log(f"stability: {stab}")

    # Season view of the top patterns
    top_pairs = tabs["pairs_all"]["pair"].head(5).tolist()
    by_season = (seq[seq["pair"].isin(top_pairs)].groupby(["pair", "season"])
                 .agg(n=("v_actual", "size"), actual=("v_actual", "mean"), model=("v_model", "mean"))
                 .reset_index())
    by_season.to_csv(os.path.join(out, "top_pairs_by_season.csv"), index=False)

    # Charts
    types = [t for t in usage.index if t not in minor]
    plot_top(tabs["pairs_all"], "pair", os.path.join(out, "top_pairs.png"),
             f"{short}: most effective 2-pitch sequences (career, all counts)")
    plot_top(tabs["pairs_two_strikes"], "pair", os.path.join(out, "top_pairs_two_strikes.png"),
             f"{short}: most effective 2-pitch put-away sequences (2 strikes)")
    plot_top(tabs["triples"], "triple", os.path.join(out, "top_triples.png"),
             f"{short}: most effective 3-pitch sequences")
    plot_transition(tabs["pair_types"], types, os.path.join(out, "pitch_type_pairs.png"),
                    f"{short}: value of each pitch-type pair")
    plot_usage(p, types, os.path.join(out, "usage_by_season.png"), short)

    write_report(out, short, p, seq, tabs, stab, (k1, k2, k3), split_year, by_season)
    log(f"wrote {out}")


def write_report(out, short, p, seq, tabs, stab, ks, split_year, by_season):
    cols = ["pitches", "value", "stuff", "sequence", "his_own", "actual", "whiff_actual", "whiff_model"]
    names = {"value": "value", "stuff": "stuff", "sequence": "seq (league)", "his_own": "his own",
             "actual": "raw actual", "whiff_actual": "whiff% actual", "whiff_model": "whiff% model"}

    def show(t, key, n=10):
        x = t.head(n)[[key] + cols].rename(columns=names)
        x["pitches"] = x["pitches"].astype(int)
        return sl.fmt(x, 2)

    seasons = sorted(p["season"].unique())
    L = [f"# {short}: most effective pitch sequences ({seasons[0]}–{seasons[-1]})\n",
         f"{len(p):,} pitches (regular season + postseason), {len(seq):,} with a previous pitch in the at-bat.\n",
         "**Value** = run value per 100 pitches of the pattern's last pitch, above the average pitch in the same "
         "count (pitcher's view; + is good). It blends the league model's estimate for exactly these pitches "
         "with his actual career results, trusting his results more as the sample grows (prior worth "
         f"{ks[1]:.0f} pitches for pairs, {ks[2]:.0f} for triples, {ks[0]:.0f} for type-only pairs). "
         "It splits into **stuff** (the last pitch on its own), **seq (league)** (what the previous pitch adds, "
         "per the league model) and **his own** (how his results differ from what the league model expects). "
         "Locations are relative to the batter: height third of his zone (up/mid/down, extended outside it) "
         "and inside/away.\n",
         "## Most effective 2-pitch sequences (all counts)\n", show(tabs["pairs_all"], "pair"),
         "![](top_pairs.png)\n",
         "## 2-strike put-away sequences\n", show(tabs["pairs_two_strikes"], "pair"),
         "![](top_pairs_two_strikes.png)\n",
         "## Early-count sequences (0 or 1 strike)\n", show(tabs["pairs_early"], "pair"),
         "## 3-pitch sequences\n", show(tabs["triples"], "triple"),
         "![](top_triples.png)\n",
         "## 3-pitch sequences ending with 2 strikes\n", show(tabs["triples_two_strikes"], "triple"),
         "## Pitch-type pairs (ignoring location)\n",
         sl.fmt(tabs["pair_types"][["prev_pt", "pt"] + cols].rename(columns=names), 2),
         "![](pitch_type_pairs.png)\n",
         "## Least effective 2-pitch sequences\n", show(tabs["pairs_all"].iloc[::-1], "pair", 6),
         "## How stable are his own deviations?\n",
         f"Pattern residuals (actual − league model) in seasons before {split_year} vs {split_year} on, "
         "weighted correlation across patterns with 20+ pitches in both halves:\n",
         "| level | patterns | correlation across halves | league model vs. actual (corr) |\n|---|---|---|---|",
         *[f"| {k} | {v['patterns_compared']} | {v['residual_corr_across_halves']:.2f} | {v['model_vs_actual_corr']:.2f} |"
           for k, v in stab.items()],
         "\nA correlation near 0 means his pattern-specific deviations don't repeat, so the league model "
         "(the prior) should carry most of the weight.\n",
         "## Top sequences by season\n", sl.fmt(by_season, 2),
         "![](usage_by_season.png)\n"]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
