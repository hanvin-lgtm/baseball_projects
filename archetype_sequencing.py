"""
Does sequencing work differently for different pitcher archetypes?

Groups (from archetypes.py and archetypes_fourseam.py): the level-1 archetypes, with
the four-seam family replaced by its reproducible 2-way split. Four-seam pitchers also
carry their scores on the three continuous secondary-pitch axes.

Setup (same as sequence_importance.py): a base model with no previous-pitch information
is cross-fitted by game; residual xgboost models start from its predictions
(base_margin) and are trained and tested inside the same base fold.

Six residual models:
    P      current-pitch context                      (placebo)
    P_G    + archetype group
    P_GA   + group + four-seam axes
    F      context + sequence features
    F_G    + archetype group
    F_GA   + group + four-seam axes

Tests (held-out log loss, 95% CI by resampling games)
  1. Sequence value per archetype:  P_G - F_G, within each archetype's pitches.
  2. Do sequence effects differ by archetype?
         (gain of adding the group to F) - (gain of adding it to P)
     The placebo difference removes archetype effects that have nothing to do with
     sequencing.
  3. Do the four-seam axes change sequence effects? Same, F_G -> F_GA vs P_G -> P_GA,
     on four-seam pitchers only.
  4. Which sequence features matter for each archetype (permutation on F_G).
  5. Interpretable effects per archetype: repeating a pitch type, and moving the
     pitch 12+ inches vs. the same spot (run value per 100, from the base residuals).

Run:  python archetype_sequencing.py [--year 2026]   (after archetypes.py and archetypes_fourseam.py)
Writes outputs/archetypes_<year>/sequencing/.
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import repeat_pitch as rp
import sequence_importance as si
import sequencing_league as sl
from sequencing_patterns import INK2, RULE, SERIES, SURFACE

AXES = ["axis1", "axis2", "axis3"]
MIN_ARCH_PITCHES = 5000   # archetypes with fewer test pitches are reported but flagged


def archetype_table(base_dir):
    lvl = pd.read_csv(os.path.join(base_dir, "memberships.csv"), index_col=0)
    desc = pd.read_csv(os.path.join(base_dir, "archetypes.csv"))
    sub = pd.read_csv(os.path.join(base_dir, "fourseam", "memberships.csv"), index_col=0)
    sub_desc = pd.read_csv(os.path.join(base_dir, "fourseam", "subgroups.csv"))
    names = dict(zip(desc["archetype"], desc["name"]))
    sub_names = dict(zip(sub_desc["subgroup"], sub_desc["name"]))
    t = pd.DataFrame(index=lvl.index)
    t["group"] = [names[a] for a in lvl["archetype"]]
    in_sub = t.index.isin(sub.index)
    t.loc[in_sub, "group"] = ["4-seam: " + sub_names[s] for s in sub.loc[t.index[in_sub], "subgroup"]]
    for a in AXES:
        t[a] = sub[a].reindex(t.index)
    return t


def fit_and_score(seq, margin, feats_by_model, log):
    """Train each residual model inside each base fold; return held-out per-row loss and fitted models."""
    rng = np.random.default_rng(1)
    games = seq["game_pk"].unique()
    rsplit = pd.Series(rng.integers(0, 2, len(games)), index=games)
    seq["rsplit"] = seq["game_pk"].map(rsplit).values
    y = seq["outcome"].values.astype(int)
    loss = {m: np.full(len(seq), np.nan) for m in feats_by_model}
    models = {}
    for k in (0, 1):
        in_fold = (seq["fold"] == k).values
        is_tr, is_te = in_fold & (seq["rsplit"] == 0).values, in_fold & (seq["rsplit"] == 1).values
        tr_games = seq.loc[is_tr, "game_pk"].unique()
        va_games = set(rng.choice(tr_games, size=len(tr_games) // 10, replace=False))
        is_va = seq["game_pk"].isin(va_games).values
        a, b = is_tr & ~is_va, is_tr & is_va
        te = seq[is_te]
        for name, feats in feats_by_model.items():
            m = si.fit_residual(seq[a], seq[b], feats, margin[a], margin[b])
            p = si.predict(m, te, feats, margin[is_te])
            loss[name][is_te] = si.loss(p, y[is_te])
            models[(k, name)] = m
            log(f"fold {k} {name}: {m.best_iteration + 1} trees")
    return loss, models


def diff_ci(d, games):
    lo, hi = sl.bootstrap_by_game(d, games)
    return d.mean(), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--perm-rows", type=int, default=30_000)
    args = ap.parse_args()
    base_dir = os.path.join(sl.HERE, "outputs", f"archetypes_{args.year}")
    out = os.path.join(base_dir, "sequencing")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    arch = archetype_table(base_dir)
    df = sl.load_league(args.year)
    si.add_candidates(df)
    df = df.join(arch, on="pitcher")
    sl.CATEGORIES["group"] = sorted(arch["group"].unique())
    for c in ["pt", "prev_pt", "prev_result", "prev2_pt"]:
        sl.CATEGORIES[c] = sorted(df[c].dropna().unique())
    log(f"loaded {len(df):,} pitches; {df['group'].notna().mean():.0%} from the {len(arch)} archetyped pitchers")

    probs, contact = rp.cross_fit(df, log=log)
    rp.add_residuals(df, probs, contact, sl.run_value_table(df))
    margin_all = np.log(np.clip(probs, 1e-9, None))

    rows = (df["has_prev"] & (df["outcome"] >= 0) & df["group"].notna()).values
    seq = df[rows].reset_index(drop=True)
    margin = margin_all[rows]
    P, F = si.CONTEXT, si.CONTEXT + si.SEQ_POOL
    feats = {"P": P, "P_G": P + ["group"], "P_GA": P + ["group"] + AXES,
             "F": F, "F_G": F + ["group"], "F_GA": F + ["group"] + AXES}
    loss, models = fit_and_score(seq, margin, feats, log)
    tested = ~np.isnan(loss["F"])
    games = seq["game_pk"].values
    base_loss = np.full(len(seq), np.nan)
    base_loss[tested] = si.loss(probs[rows][tested], seq["outcome"].values[tested].astype(int))
    is_4s = seq["group"].str.startswith("4-seam").values

    def pct(x, ref):
        return 100 * x / ref

    # Overall controls
    rows_out = []
    t = tested
    ref = base_loss[t].mean()
    for label, a, b in [("placebo vs base", base_loss, loss["P"]), ("sequence vs base", base_loss, loss["F"]),
                        ("sequence vs placebo", loss["P"], loss["F"])]:
        m, lo, hi = diff_ci(a[t] - b[t], games[t])
        rows_out.append({"test": label, "rows": int(t.sum()), "gain_pct": pct(m, ref),
                         "ci_low": pct(lo, ref), "ci_high": pct(hi, ref)})
    # Test 2: archetype x sequence interaction
    d = (loss["F"] - loss["F_G"]) - (loss["P"] - loss["P_G"])
    m, lo, hi = diff_ci(d[t], games[t])
    rows_out.append({"test": "archetype changes sequence effects (interaction)", "rows": int(t.sum()),
                     "gain_pct": pct(m, ref), "ci_low": pct(lo, ref), "ci_high": pct(hi, ref)})
    # Test 3: axes x sequence interaction, four-seam family only
    t4 = t & is_4s
    ref4 = base_loss[t4].mean()
    d = (loss["F_G"] - loss["F_GA"]) - (loss["P_G"] - loss["P_GA"])
    m, lo, hi = diff_ci(d[t4], games[t4])
    rows_out.append({"test": "four-seam axes change sequence effects (interaction)", "rows": int(t4.sum()),
                     "gain_pct": pct(m, ref4), "ci_low": pct(lo, ref4), "ci_high": pct(hi, ref4)})
    tests = pd.DataFrame(rows_out)
    tests.to_csv(os.path.join(out, "tests.csv"), index=False)
    log("tests:\n" + tests.round(4).to_string(index=False))

    # Test 1: sequence value per archetype
    per = []
    for g in sl.CATEGORIES["group"]:
        mask = t & (seq["group"] == g).values
        if mask.sum() == 0:
            continue
        r = base_loss[mask].mean()
        m, lo, hi = diff_ci((loss["P_G"] - loss["F_G"])[mask], games[mask])
        per.append({"group": g, "pitchers": int(seq.loc[mask, "pitcher"].nunique()), "test_pitches": int(mask.sum()),
                    "sequence_gain_pct": pct(m, r), "ci_low": pct(lo, r), "ci_high": pct(hi, r),
                    "small_sample": mask.sum() < MIN_ARCH_PITCHES})
    per = pd.DataFrame(per).sort_values("sequence_gain_pct", ascending=False)
    per.to_csv(os.path.join(out, "sequence_value_by_archetype.csv"), index=False)
    log("sequence value by archetype:\n" + per.round(3).to_string(index=False))

    # Test 4: which sequence features matter, per archetype (permutation on F_G)
    rng = np.random.default_rng(2)
    imp = []
    y = seq["outcome"].values.astype(int)
    for g in per.loc[~per["small_sample"], "group"]:
        for k in (0, 1):
            mask = np.where(t & (seq["group"] == g).values & (seq["fold"] == k).values)[0]
            idx = rng.choice(mask, size=min(args.perm_rows, len(mask)), replace=False)
            sub, msub, ysub = seq.iloc[idx].reset_index(drop=True), margin[idx], y[idx]
            model = models[(k, "F_G")]
            base_l = si.loss(si.predict(model, sub, feats["F_G"], msub), ysub).mean()
            gain = (loss["P_G"][idx] - loss["F_G"][idx]).mean()
            for gname, cols in si.GROUPS.items():
                sh = sub.copy()
                perm = rng.permutation(len(sub))
                for c in cols:
                    sh[c] = sub[c].values[perm]
                l = si.loss(si.predict(model, sh, feats["F_G"], msub), ysub).mean()
                imp.append({"group": g, "fold": k, "feature_group": gname, "increase": l - base_l, "gain": gain})
        log(f"permutation done: {g}")
    imp = pd.DataFrame(imp).groupby(["group", "feature_group"])[["increase", "gain"]].mean().reset_index()
    imp["pct_of_gain"] = 100 * imp["increase"] / imp["gain"]
    imp_wide = imp.pivot(index="feature_group", columns="group", values="pct_of_gain")
    imp_wide.to_csv(os.path.join(out, "importance_by_archetype.csv"))
    log("importance (% of each archetype's sequence gain):\n" + imp_wide.round(0).to_string())

    # Test 5: interpretable effects per archetype (base residuals, run value per 100)
    seq["repeat"] = seq["same_type"] == 1
    eff = []
    for g in per["group"]:
        s = seq[seq["group"] == g]
        rep_, non = s[s["repeat"]], s[~s["repeat"]]
        moved, same = s[s["plate_sep"] >= 12], s[s["plate_sep"] < 6]
        for label, a, b in [("repeat pitch type vs not", rep_, non), ("moved 12+ in vs same spot (<6 in)", moved, same)]:
            dm = 100 * (a["res_mix"].mean() - b["res_mix"].mean())
            se = 100 * np.sqrt(a["res_mix"].var() / len(a) + b["res_mix"].var() / len(b))
            eff.append({"group": g, "effect": label, "rv_per_100": dm, "se": se, "n_a": len(a), "n_b": len(b)})
    eff = pd.DataFrame(eff)
    eff.to_csv(os.path.join(out, "effects_by_archetype.csv"), index=False)
    log("effects:\n" + eff.round(3).to_string(index=False))

    plot_value(per, os.path.join(out, "sequence_value_by_archetype.png"))
    plot_effects(eff, per["group"].tolist(), os.path.join(out, "effects_by_archetype.png"))
    plot_importance(imp_wide, os.path.join(out, "importance_by_archetype.png"))
    write_report(out, tests, per, imp_wide, eff)
    log(f"wrote {out}")


# --------------------------------------------------------------------------
# Charts and report
# --------------------------------------------------------------------------

def style(ax):
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_value(per, path):
    t = per.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(t) + 1.5))
    y = np.arange(len(t))
    ax.errorbar(t["sequence_gain_pct"], y, xerr=[t["sequence_gain_pct"] - t["ci_low"], t["ci_high"] - t["sequence_gain_pct"]],
                fmt="o", color=SERIES[0], ms=7, lw=1.8, markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_yticks(y, [f"{g}  ({p} pitchers)" for g, p in zip(t["group"], t["pitchers"])])
    ax.set_xlabel("Log-loss improvement from sequence features (%, 95% CI by game)")
    fig.suptitle("How much the previous pitch helps predict outcomes, by archetype", x=0.01, ha="left", fontweight="bold")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_effects(eff, order, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(order) + 1.8), sharey=True)
    for ax, label in zip(axes, ["repeat pitch type vs not", "moved 12+ in vs same spot (<6 in)"]):
        t = eff[eff["effect"] == label].set_index("group").reindex(order[::-1])
        y = np.arange(len(t))
        ax.errorbar(t["rv_per_100"], y, xerr=1.96 * t["se"], fmt="o", color=SERIES[0], ms=7, lw=1.8,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.axvline(0, color=INK2, lw=1, ls="--")
        ax.set_yticks(y, t.index)
        ax.set_title(label.capitalize(), loc="left", fontsize=10)
        ax.set_xlabel("Run value per 100 pitches (pitcher's view)")
        style(ax)
    fig.suptitle("Interpretable sequencing effects by archetype (beyond each pitch's own stuff)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_importance(w, path):
    from sequencing_patterns import add_colorbar, heatmap
    vals = w.values
    vmax = max(50.0, np.nanmax(np.abs(vals)))
    fig, ax = plt.subplots(figsize=(2.0 * w.shape[1] + 4, 0.6 * w.shape[0] + 2.4))
    heatmap(ax, vals, np.full(vals.shape, 999), [r.split(" (")[0] for r in w.index],
            [c.replace("4-seam: ", "4-seam:\n") for c in w.columns], vmax, min_count=1)
    for tx in ax.texts:
        tx.set_text(tx.get_text().split("\n")[0].replace("+", "") + "%" if tx.get_text() != "–" else "–")
    ax.tick_params(axis="x", labelsize=8)
    add_colorbar(fig, ax, vmax, "% of that archetype's sequence gain lost when shuffled")
    fig.suptitle("Which sequence features matter for each archetype", x=0.01, ha="left", fontweight="bold")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_report(out, tests, per, imp_wide, eff):
    L = ["# Sequencing by pitcher archetype\n",
         "Residual models start from a base model with no previous-pitch information (cross-fitted by game) and "
         "are trained and tested inside the same base fold. Gains are held-out log-loss improvements in %, 95% CI "
         "from resampling games.\n",
         "## Main tests\n", sl.fmt(tests, 3),
         "Reading the interaction rows: positive means knowing the archetype (or the four-seam axes) makes the "
         "sequence features more useful, beyond what the archetype adds without them. A CI including 0 means "
         "sequence effects look the same across archetypes.\n",
         "## Sequence value within each archetype\n",
         sl.fmt(per, 3), "![](sequence_value_by_archetype.png)\n",
         "## Which sequence features matter, by archetype\n",
         "% of that archetype's sequence gain lost when a feature group is shuffled (groups overlap, so columns "
         "can sum past 100%).\n",
         sl.fmt(imp_wide.round(0).reset_index(), 0), "![](importance_by_archetype.png)\n",
         "## Interpretable effects (run value per 100 pitches, pitcher's view)\n",
         sl.fmt(eff, 3), "![](effects_by_archetype.png)\n"]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
