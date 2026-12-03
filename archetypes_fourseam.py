"""
Second-level archetypes inside the four-seam family.

archetypes.py found that four-seam pitchers form one broad continuum, split only by arm
angle. This script clusters just those pitchers again, using only what they throw
besides their primary fastball:
  secondary movement map  where each non-fastball pitch moves RELATIVE to his own fastball
                          (arm-side break gap x vertical break gap), smoothed and
                          usage-weighted over ALL his pitches, so it encodes both the
                          shapes and how often he throws secondaries
  speed-gap map           how far below his fastball those pitches are, same weighting
No arm angle, no fastball traits (those drove the first level).

Same method as level 1: Hellinger (square-root) maps, PCA per block, equal block
weights, Gaussian mixture with BIC over k and covariance shape, bootstrap Jaccard
stability, k-means comparison.

Run:  python archetypes_fourseam.py [--year 2026]   (after archetypes.py)
Writes outputs/archetypes_<year>/fourseam/.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

import archetypes as ar
import sequencing_league as sl
from sequencing_patterns import INK2

HB_GAP = np.arange(-30, 13, 6)    # arm-side break relative to fastball (in); negative = glove side
IVB_GAP = np.arange(-36, 7, 6)    # vertical break relative to fastball (in)
SPEED_GAP = np.array([0, -4, -8, -12, -16, -20])
SIGMA_MOVE, SIGMA_SPEED = 4.0, 2.0
K_RANGE = range(1, 11)
FORCED_K = 2   # used only if BIC prefers a single group


def secondary_profiles(df, family, fb_type):
    d = df[df["pitcher"].isin(family)].dropna(subset=["hb_vs_fb", "ivb_vs_fb", "velo_vs_fb"])
    is_sec = (d["pt"].values != d["pitcher"].map(fb_type).values).astype(float)[:, None]
    pid = d["pitcher"].values
    gx, gy = np.meshgrid(HB_GAP, IVB_GAP)
    centers = np.column_stack([gx.ravel(), gy.ravel()])
    move = pd.DataFrame(ar.kernel_map(d[["hb_vs_fb", "ivb_vs_fb"]].values, centers, SIGMA_MOVE) * is_sec)
    move = move.groupby(pid).mean()
    speed = pd.DataFrame(ar.kernel_map(d[["velo_vs_fb"]].values, SPEED_GAP[:, None], SIGMA_SPEED) * is_sec)
    speed = speed.groupby(pid).mean()
    sec = d[is_sec[:, 0] == 1]
    usage = d.groupby(["pitcher", "pt"]).size().unstack(fill_value=0)
    usage = usage.div(usage.sum(1), axis=0)
    stats = pd.DataFrame({
        "secondary_share": is_sec[:, 0].astype(float),
    }).groupby(pid).mean()
    stats["sec_speed_gap"] = sec.groupby("pitcher")["velo_vs_fb"].mean()
    stats["sec_hb_gap"] = sec.groupby("pitcher")["hb_vs_fb"].mean()
    stats["sec_ivb_gap"] = sec.groupby("pitcher")["ivb_vs_fb"].mean()
    return move, speed, usage, stats


def embed(move, speed):
    blocks = []
    for X in (np.sqrt(move), np.sqrt(speed)):
        Z = PCA(0.9, random_state=ar.SEED).fit_transform((X - X.mean()).values)
        blocks.append(Z / np.sqrt(Z.var(0).sum()))
    Z = np.hstack(blocks)
    return PCA(0.9, random_state=ar.SEED).fit_transform(Z)


def name_groups(usage, stats, info, labels, probs):
    fam_mix = usage.mean()
    rows = []
    for c in sorted(np.unique(labels)):
        m = labels == c
        u = usage[m].mean()
        sec = u.drop(["FF"], errors="ignore")
        lift = (sec / fam_mix.reindex(sec.index)).sort_values(ascending=False)
        top = [ar.PITCH_NAMES.get(p, p) for p in lift.index if u[p] >= 0.08 and p != "OTH"][:2]
        if not top:
            top = [ar.PITCH_NAMES.get(p, p) for p in sec.sort_values(ascending=False).index[:2]]
        st = stats[m].mean()
        heavy = "fastball-heavy" if st["secondary_share"] < stats["secondary_share"].quantile(1 / 3) else (
            "secondary-heavy" if st["secondary_share"] > stats["secondary_share"].quantile(2 / 3) else "")
        name = " + ".join(top) + (f" ({heavy})" if heavy else "")
        sub = info.loc[m].assign(p=probs[m, c]).sort_values(["p", "pitches"], ascending=False)
        rows.append({
            "subgroup": c, "name": name, "pitchers": int(m.sum()),
            "lefty_pct": 100 * (sub["throws"] == "L").mean(),
            "secondary_pct": 100 * st["secondary_share"], "speed_gap": st["sec_speed_gap"],
            "hb_gap": st["sec_hb_gap"], "ivb_gap": st["sec_ivb_gap"],
            "mix": ", ".join(f"{p} {100 * v:.0f}%" for p, v in u.sort_values(ascending=False).head(5).items()),
            "examples": "; ".join(sub["name"].head(6)),
        })
    return pd.DataFrame(rows)


def plot_maps(move, labels, names, path):
    k = len(names)
    cols = min(4, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.5 * rows + 0.7), squeeze=False)
    grids = [move[labels == c].mean().values.reshape(len(IVB_GAP), len(HB_GAP)) for c in range(k)]
    vmax = max(g.max() for g in grids)
    for c in range(k):
        ax = axes[c // cols][c % cols]
        ax.imshow(grids[c], origin="lower", cmap="Blues", vmin=0, vmax=vmax,
                  extent=[HB_GAP[0] - 3, HB_GAP[-1] + 3, IVB_GAP[0] - 3, IVB_GAP[-1] + 3])
        ax.plot([0], [0], marker="*", ms=10, color="#eb6834")
        ax.set_title(f"{c}: {names[c]}\n(n={int((labels == c).sum())})", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        ax.set_xlabel("← glove side   vs. his fastball   arm side →", fontsize=7)
        ax.set_ylabel("vertical break vs. fastball (in)", fontsize=7)
    for j in range(k, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Four-seam subgroups: secondaries vs. the fastball (star)",
                 x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.005, "Darker = more pitches. Usage-weighted over all pitches, so lighter maps also mean "
             "fewer secondaries.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    args = ap.parse_args()
    base = os.path.join(sl.HERE, "outputs", f"archetypes_{args.year}")
    out = os.path.join(base, "fourseam")
    os.makedirs(out, exist_ok=True)

    level1 = pd.read_csv(os.path.join(base, "memberships.csv"), index_col=0)
    desc1 = pd.read_csv(os.path.join(base, "archetypes.csv"))
    fourseam_ids = desc1.loc[desc1["name"].str.contains("4-seam"), "archetype"].tolist()
    family = level1[level1["archetype"].isin(fourseam_ids)]
    print(f"four-seam archetypes {fourseam_ids}: {len(family)} pitchers")

    df = sl.load_league(args.year)
    move, speed, usage, stats = secondary_profiles(df, family.index, family["fb_type"])
    info = family.loc[move.index]
    X = embed(move, speed)
    print(f"profile has {X.shape[1]} components")

    ar.K_RANGE = K_RANGE
    bic, k, cov = ar.select_model(X)
    bic.to_csv(os.path.join(out, "bic.csv"), index=False)
    gmm = ar.fit_gmm(X, k, cov)
    labels, probs = gmm.predict(X), gmm.predict_proba(X)
    order = np.argsort(-np.bincount(labels, minlength=k))
    labels = np.array([{o: n for n, o in enumerate(order)}[l] for l in labels])
    probs = probs[:, order]
    jac, ari = ar.jaccard_stability(X, labels, k, cov)
    km = KMeans(k, n_init=20, random_state=ar.SEED).fit_predict(X) if k > 1 else labels
    km_ari = adjusted_rand_score(labels, km)
    print(f"BIC picks k={k}, {cov}; bootstrap ARI {ari:.2f}; k-means ARI {km_ari:.2f}; Jaccard {np.round(jac, 2)}")

    bic_k, bic_cov = k, cov
    if k == 1:
        # No natural subgroups. Check whether a forced 2-way split is at least reproducible.
        k, cov = FORCED_K, "diag"
        gmm = ar.fit_gmm(X, k, cov)
        labels, probs = gmm.predict(X), gmm.predict_proba(X)
        order = np.argsort(-np.bincount(labels, minlength=k))
        labels = np.array([{o: n for n, o in enumerate(order)}[l] for l in labels])
        probs = probs[:, order]
        jac, ari = ar.jaccard_stability(X, labels, k, cov)
        km = KMeans(k, n_init=20, random_state=ar.SEED).fit_predict(X)
        km_ari = adjusted_rand_score(labels, km)
        print(f"forced k={k}: bootstrap ARI {ari:.2f}; k-means ARI {km_ari:.2f}; Jaccard {np.round(jac, 2)}")
    sil = silhouette_score(X, labels) if k > 1 else float("nan")

    # Continuous description: the main directions of variation, and what they mean.
    axes = pd.DataFrame(X[:, :3], index=move.index, columns=["axis1", "axis2", "axis3"])
    interp_cols = ["secondary_share", "sec_speed_gap", "sec_hb_gap", "sec_ivb_gap"]
    pitch_cols = [c for c in ["CH", "FS", "SL", "ST", "CU", "KC", "SI", "FC"] if c in usage]
    meaning = pd.concat([axes, stats[interp_cols], usage[pitch_cols].fillna(0)], axis=1).corr().loc[
        interp_cols + pitch_cols, ["axis1", "axis2", "axis3"]]
    meaning.to_csv(os.path.join(out, "axis_meaning.csv"))
    var_share = PCA().fit(X).explained_variance_ratio_[:3]

    desc = name_groups(usage, stats, info, labels, probs)
    desc["jaccard"] = jac
    desc.to_csv(os.path.join(out, "subgroups.csv"), index=False)
    names = desc["name"].tolist()

    member = info[["name", "throws", "pitches", "archetype", "archetype_name"]].copy()
    member["subgroup"] = labels
    member["subgroup_name"] = [names[l] for l in labels]
    member["prob"] = probs.max(1)
    if k > 1:
        second = np.argsort(-probs, axis=1)[:, 1]
        member["second"], member["second_prob"] = second, probs[np.arange(len(probs)), second]
    member["kmeans"] = km
    member = member.join(stats).join(axes)
    member.sort_values(["subgroup", "prob"], ascending=[True, False]).to_csv(os.path.join(out, "memberships.csv"))
    print(desc[["subgroup", "name", "pitchers", "lefty_pct", "secondary_pct", "speed_gap", "jaccard",
                "examples"]].round(2).to_string(index=False))
    notable = member[member["name"].isin(ar.NOTABLE)]
    print(notable.drop(columns=["kmeans"]).round(2).to_string())
    cross = pd.crosstab(member["subgroup"], member["archetype"])
    cross.columns = [f"level-1 #{c}" for c in cross.columns]
    print("subgroup x level-1 archetype:\n", cross)

    ar.plot_bic(bic, k, cov, os.path.join(out, "bic.png"))
    plot_maps(move, labels, names, os.path.join(out, "secondary_maps.png"))
    ar.plot_stability(desc.rename(columns={"subgroup": "archetype"}), os.path.join(out, "stability.png"))

    soft = (probs.max(1) < 0.8).mean()
    forced = bic_k == 1
    L = ["# Four-seam family: second-level archetypes\n",
         f"{len(info)} pitchers from level-1 four-seam archetypes {fourseam_ids}, clustered only on secondary pitches "
         f"(movement relative to their fastball + speed gap, usage-weighted). BIC picked **{bic_k} subgroup(s)** "
         f"with **{bic_cov}** covariance.\n",
         *(["**No natural subgroups:** BIC prefers a single group, so secondary arsenals vary continuously. "
            f"Below is a forced {k}-way split (diag covariance) to test whether a cut is at least reproducible. "
            f"Silhouette {sil:.2f} (below ~0.25 means weak separation). Treat it as a consistent cut through "
            "a continuum, not as distinct types.\n"] if forced else []),
         f"- Bootstrap stability: mean adjusted Rand index {ari:.2f} across {ar.N_BOOT} refits.",
         f"- Agreement with k-means (same k): adjusted Rand index {km_ari:.2f}.",
         f"- {100 * soft:.0f}% of pitchers have no subgroup with 80%+ membership.\n",
         "Gaps are secondary pitches minus the fastball (speed in mph, break in inches; negative horizontal "
         "gap = glove side).\n",
         sl.fmt(desc[["subgroup", "name", "pitchers", "lefty_pct", "secondary_pct", "speed_gap", "hb_gap",
                      "ivb_gap", "jaccard"]], 1),
         "## Pitch mix and examples\n", sl.fmt(desc[["subgroup", "mix", "examples"]], 1),
         "## Continuous axes (alternative to groups)\n",
         "The first three principal directions of the secondary-pitch profile explain "
         f"{100 * var_share[0]:.0f}%, {100 * var_share[1]:.0f}% and {100 * var_share[2]:.0f}% of the variation. "
         "Correlations with interpretable traits show what each means. Each pitcher's scores are in "
         "memberships.csv (axis1-3) and can be used as features instead of groups.\n",
         sl.fmt(meaning.reset_index().rename(columns={"index": "trait"}), 2),
         "![](secondary_maps.png)\n", "![](stability.png)\n", "![](bic.png)\n",
         "## Subgroup vs. level-1 archetype (counts)\n",
         sl.fmt(cross.reset_index().rename(columns={"subgroup": "subgroup \\ level 1"}), 0),
         "## Notable pitchers\n",
         sl.fmt(notable[["name", "archetype_name", "subgroup", "subgroup_name", "prob", "axis1", "axis2", "axis3"]], 2)]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
