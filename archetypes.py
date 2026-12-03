"""
Pitcher archetypes from arsenal shape, with a Gaussian mixture model.

Each pitcher (500+ pitches in the season) is described by four blocks, weighted equally:
  delivery        arm angle, release height, release side (arm side +), extension
  fastball        primary fastball velocity, induced vertical break, arm-side break
  movement map    where his pitches sit in movement space (arm-side break x induced
                  vertical break), as a smoothed, usage-weighted 7x7 map. No pitch-type
                  labels, so "slider vs sweeper" tagging can't decide the groups.
  speed map       how far his pitches sit below his fastball velocity, smoothed

Left-handers are mirrored so arm side is always positive. The maps are square-root
transformed (Hellinger distance) and compressed with PCA, each block is scaled to the
same total variance, and a final PCA keeps 90% of the variance.

A Gaussian mixture is fit for k = 1..14 and four covariance shapes; BIC picks the
model. Every pitcher gets a membership probability for each archetype. Stability is
checked by refitting on bootstrap resamples of pitchers (Jaccard similarity of each
archetype across refits), and k-means with the same k is the comparison baseline.
Pitch-type labels are used only afterward, to describe and name each group.

Run:  python archetypes.py [--year 2026]
Writes outputs/archetypes_<year>/.
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import sequencing_league as sl
from sequencing_patterns import INK, INK2, RULE, SURFACE

MIN_PITCHES = 500
HB_CENTERS = np.arange(-18, 19, 6)    # arm-side break, inches
IVB_CENTERS = np.arange(-12, 25, 6)   # induced vertical break, inches
VELO_CENTERS = np.array([0, -5, -10, -15, -20])  # mph relative to primary fastball
SIGMA_MOVE, SIGMA_VELO = 4.0, 2.5
K_RANGE = range(1, 15)
COV_TYPES = ["full", "tied", "diag", "spherical"]
N_BOOT = 100
SEED = 0
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
PITCH_NAMES = {"FF": "4-seam", "SI": "sinker", "FC": "cutter", "SL": "slider", "ST": "sweeper",
               "CH": "changeup", "FS": "splitter", "CU": "curveball", "KC": "knuckle-curve",
               "SV": "slurve", "OTH": "other"}
NOTABLE = ["Skubal, Tarik", "Skenes, Paul", "Yamamoto, Yoshinobu", "Gilbert, Logan", "Kirby, George",
           "Woo, Bryan", "Castillo, Luis", "Miller, Bryce", "Muñoz, Andrés"]


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------

def kernel_map(values_2d, centers_2d, sigma):
    d2 = ((values_2d[:, None, :] - centers_2d[None, :, :]) ** 2).sum(-1)
    w = np.exp(-d2 / (2 * sigma ** 2))
    return w / w.sum(1, keepdims=True)


def pitcher_profiles(df):
    n = df.groupby("pitcher").size()
    d = df[df["pitcher"].isin(n[n >= MIN_PITCHES].index)].dropna(subset=["hb_arm", "ivb", "velo_vs_fb"])
    pid = d["pitcher"].values

    gx, gy = np.meshgrid(HB_CENTERS, IVB_CENTERS)
    centers = np.column_stack([gx.ravel(), gy.ravel()])
    move = pd.DataFrame(kernel_map(d[["hb_arm", "ivb"]].values, centers, SIGMA_MOVE)).groupby(pid).mean()
    move.columns = [f"m_{x}_{y}" for x, y in centers]
    velo = pd.DataFrame(kernel_map(d[["velo_vs_fb"]].values, VELO_CENTERS[:, None], SIGMA_VELO)).groupby(pid).mean()
    velo.columns = [f"v_{c}" for c in VELO_CENTERS]

    g = d.groupby("pitcher")
    info = pd.DataFrame({
        "name": g["player_name"].first(), "throws": g["p_throws"].first(), "pitches": g.size(),
        "arm_angle": g["arm_angle"].mean(), "release_height": g["release_pos_z"].mean(),
        "release_side": g["rel_x_arm"].mean(), "extension": g["release_extension"].mean(),
        "fb_velo": (d["release_speed"] - d["velo_vs_fb"]).groupby(pid).mean(),
        "fb_ivb": (d["ivb"] - d["ivb_vs_fb"]).groupby(pid).mean(),
        "fb_hb": (d["hb_arm"] - d["hb_vs_fb"]).groupby(pid).mean(),
    })
    fb = d[d["pt"].isin(["FF", "SI", "FC"])].groupby(["pitcher", "pt"]).size().unstack(fill_value=0)
    info["fb_type"] = fb.idxmax(axis=1)
    usage = d.groupby(["pitcher", "pt"]).size().unstack(fill_value=0)
    usage = usage.div(usage.sum(1), axis=0)
    keep = info.dropna().index
    return info.loc[keep], move.loc[keep], velo.loc[keep], usage.loc[keep]


def embed(info, move, velo):
    """Equal-weight blocks -> final PCA. Returns the matrix GMM is fit on."""
    blocks = []
    for X, standardize in [(info[["arm_angle", "release_height", "release_side", "extension"]], True),
                           (info[["fb_velo", "fb_ivb", "fb_hb"]], True),
                           (np.sqrt(move), False), (np.sqrt(velo), False)]:
        Z = StandardScaler().fit_transform(X) if standardize else (X - X.mean()).values
        if not standardize:
            Z = PCA(0.9, random_state=SEED).fit_transform(Z)
        Z = Z / np.sqrt(Z.var(0).sum())        # each block: total variance 1
        blocks.append(Z)
    Z = np.hstack(blocks)
    pca = PCA(0.9, random_state=SEED).fit(Z)
    return pca.transform(Z), pca


# --------------------------------------------------------------------------
# Model selection and stability
# --------------------------------------------------------------------------

def fit_gmm(X, k, cov, seed=SEED):
    return GaussianMixture(k, covariance_type=cov, n_init=10, reg_covar=1e-3, random_state=seed).fit(X)


def select_model(X):
    rows = []
    for cov in COV_TYPES:
        for k in K_RANGE:
            rows.append({"cov": cov, "k": k, "bic": fit_gmm(X, k, cov).bic(X)})
    bic = pd.DataFrame(rows)
    best = bic.loc[bic["bic"].idxmin()]
    return bic, int(best["k"]), best["cov"]


def jaccard_stability(X, labels, k, cov):
    """Hennig-style bootstrap: for each archetype, best Jaccard match among refit clusters."""
    rng = np.random.default_rng(SEED)
    n = len(X)
    jac = np.zeros((N_BOOT, k))
    aris = []
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        uniq = np.unique(idx)
        m = fit_gmm(X[idx], k, cov, seed=b + 1)
        boot = m.predict(X[uniq])
        orig = labels[uniq]
        aris.append(adjusted_rand_score(orig, boot))
        for c in range(k):
            a = set(np.where(orig == c)[0])
            if not a:
                jac[b, c] = np.nan
                continue
            jac[b, c] = max(len(a & set(np.where(boot == j)[0])) / len(a | set(np.where(boot == j)[0]))
                            for j in range(k))
    return np.nanmean(jac, 0), float(np.mean(aris))


# --------------------------------------------------------------------------
# Naming
# --------------------------------------------------------------------------

def describe(info, usage, labels, probs):
    t_slot = info["arm_angle"].quantile([1 / 3, 2 / 3]).values
    t_velo = info["fb_velo"].quantile(2 / 3)
    t_ride = info.loc[info["fb_type"] == "FF", "fb_ivb"].quantile(2 / 3)
    league_mix = usage.mean()
    rows = []
    for c in sorted(np.unique(labels)):
        m = labels == c
        sub = info[m]
        u = usage[m].mean().sort_values(ascending=False)
        fb_type = sub["fb_type"].mode()[0]
        fb_share = (sub["fb_type"] == fb_type).mean()
        slot = ("high slot" if sub["arm_angle"].mean() > t_slot[1] else
                "low slot" if sub["arm_angle"].mean() < t_slot[0] else "mid slot")
        fb_word = {"FF": "4-seam", "SI": "sinker", "FC": "cutter"}[fb_type]
        if fb_type == "FF" and sub["fb_ivb"].mean() > t_ride:
            fb_word = "riding 4-seam"
        power = "power " if sub["fb_velo"].mean() > t_velo else ""
        # Name by what the group throws MORE than the league (lift), among pitches it uses 8%+ of the time.
        lift = (u / league_mix).sort_values(ascending=False)
        secondaries = [PITCH_NAMES.get(p, p) for p in lift.index
                       if p not in ("FF", "SI", "OTH", fb_type) and u[p] >= 0.08][:2]
        name = f"{power}{slot} {fb_word} + {' / '.join(secondaries)}"
        top = sub.assign(p=probs[m, c]).sort_values(["p", "pitches"], ascending=False)
        rows.append({
            "archetype": c, "name": name, "pitchers": int(m.sum()), "lefty_pct": 100 * (sub["throws"] == "L").mean(),
            "arm_angle": sub["arm_angle"].mean(), "fb_velo": sub["fb_velo"].mean(), "fb_ivb": sub["fb_ivb"].mean(),
            "fb_hb": sub["fb_hb"].mean(), "primary_fb": f"{fb_word} ({100 * fb_share:.0f}%)",
            "mix": ", ".join(f"{p} {100 * v:.0f}%" for p, v in u.head(5).items()),
            "examples": "; ".join(top["name"].head(5)),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def plot_bic(bic, k, cov, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, c in enumerate(COV_TYPES):
        s = bic[bic["cov"] == c]
        ax.plot(s["k"], s["bic"], marker="o", ms=5, lw=2, color=CATEGORICAL[i], label=c)
        ax.text(s["k"].iloc[-1] + 0.2, s["bic"].iloc[-1], c, va="center", fontsize=8, color=INK2)
    best = bic[(bic["cov"] == cov) & (bic["k"] == k)]["bic"].iloc[0]
    ax.plot([k], [best], "o", ms=12, mfc="none", mec=INK, mew=1.5)
    ax.annotate(f"chosen: k={k}, {cov}", (k, best), xytext=(10, -18), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Number of archetypes (k)")
    ax.set_ylabel("BIC (lower is better)")
    ax.grid(color=RULE, lw=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, title="Covariance", fontsize=8)
    fig.suptitle("Choosing the number of archetypes", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_maps(move, labels, names, path):
    k = len(names)
    cols = min(4, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.4 * rows + 0.6), squeeze=False)
    vmax = max(move[labels == c].mean().max() for c in range(k))
    for c in range(k):
        ax = axes[c // cols][c % cols]
        grid = move[labels == c].mean().values.reshape(len(IVB_CENTERS), len(HB_CENTERS))
        ax.imshow(grid, origin="lower", cmap="Blues", vmin=0, vmax=vmax,
                  extent=[HB_CENTERS[0] - 3, HB_CENTERS[-1] + 3, IVB_CENTERS[0] - 3, IVB_CENTERS[-1] + 3])
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(f"{c}: {names[c]}\n(n={int((labels == c).sum())})", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        ax.set_xlabel("← glove side    arm side →", fontsize=7)
        ax.set_ylabel("induced vertical break (in)", fontsize=7)
    for j in range(k, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Where each archetype's pitches move (usage-weighted, darker = more pitches)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_space(X, labels, names, info, path):
    k = len(names)
    cols = min(4, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.1 * rows + 0.6), squeeze=False,
                             sharex=True, sharey=True)
    notable = info["name"].isin(NOTABLE).values
    for c in range(k):
        ax = axes[c // cols][c % cols]
        ax.scatter(X[:, 0], X[:, 1], s=8, color="#d9d8d3", lw=0)
        m = labels == c
        ax.scatter(X[m, 0], X[m, 1], s=12, color=CATEGORICAL[0], lw=0)
        for i in np.where(m & notable)[0]:
            ax.annotate(info["name"].iloc[i].split(",")[0], (X[i, 0], X[i, 1]), fontsize=7, color=INK,
                        xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"{c}: {names[c]}", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    for j in range(k, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.supxlabel("Profile component 1", fontsize=9)
    fig.supylabel("Profile component 2", fontsize=9)
    fig.suptitle("Pitchers in profile space, one archetype highlighted per panel", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_stability(desc, path):
    t = desc.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(t) + 1.4))
    ax.barh([f"{a}: {n}" for a, n in zip(t["archetype"], t["name"])], t["jaccard"], color=CATEGORICAL[0], height=0.6)
    ax.axvline(0.75, color=INK2, lw=1, ls="--")
    ax.text(0.75, len(t) - 0.4, " stable (0.75)", fontsize=8, color=INK2)
    ax.axvline(0.6, color=INK2, lw=1, ls=":")
    ax.text(0.6, len(t) - 0.4, " weak (0.6)", fontsize=8, color=INK2, ha="right")
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Mean Jaccard similarity across {N_BOOT} bootstrap refits")
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    fig.suptitle("Do the archetypes hold up when pitchers are resampled?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    args = ap.parse_args()
    out = os.path.join(sl.HERE, "outputs", f"archetypes_{args.year}")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    df = sl.load_league(args.year)
    info, move, velo, usage = pitcher_profiles(df)
    X, pca = embed(info, move, velo)
    log(f"{len(info)} pitchers with {MIN_PITCHES}+ pitches; profile has {X.shape[1]} components")

    bic, k, cov = select_model(X)
    bic.to_csv(os.path.join(out, "bic.csv"), index=False)
    log(f"BIC picks k={k}, covariance={cov}")
    gmm = fit_gmm(X, k, cov)
    labels, probs = gmm.predict(X), gmm.predict_proba(X)
    # Order archetypes by size so numbering is stable and readable.
    order = np.argsort(-np.bincount(labels, minlength=k))
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[l] for l in labels])
    probs = probs[:, order]

    jac, ari = jaccard_stability(X, labels, k, cov)
    km = KMeans(k, n_init=20, random_state=SEED).fit_predict(X)
    km_ari = adjusted_rand_score(labels, km)
    log(f"bootstrap ARI {ari:.2f}; k-means vs GMM ARI {km_ari:.2f}; Jaccard by archetype {np.round(jac, 2)}")

    desc = describe(info, usage, labels, probs)
    desc["jaccard"] = jac
    desc.to_csv(os.path.join(out, "archetypes.csv"), index=False)
    names = desc["name"].tolist()

    member = info[["name", "throws", "pitches", "fb_type", "fb_velo", "arm_angle"]].copy()
    member["archetype"] = labels
    member["archetype_name"] = [names[l] for l in labels]
    member["prob"] = probs.max(1)
    second = np.argsort(-probs, axis=1)[:, 1] if k > 1 else labels
    member["second"] = second
    member["second_prob"] = probs[np.arange(len(probs)), second] if k > 1 else 0.0
    member["kmeans"] = km
    for c in range(k):
        member[f"p{c}"] = probs[:, c]
    member.sort_values(["archetype", "prob"], ascending=[True, False]).to_csv(
        os.path.join(out, "memberships.csv"))
    log("archetypes:\n" + desc[["archetype", "name", "pitchers", "lefty_pct", "fb_velo", "arm_angle",
                               "jaccard", "examples"]].round(2).to_string(index=False))
    notable = member[member["name"].isin(NOTABLE)]
    log("notable pitchers:\n" + notable[["name", "archetype", "prob", "second", "second_prob"]].round(2).to_string())

    plot_bic(bic, k, cov, os.path.join(out, "bic.png"))
    plot_maps(move, labels, names, os.path.join(out, "arsenal_maps.png"))
    plot_space(X, labels, names, info, os.path.join(out, "profile_space.png"))
    plot_stability(desc, os.path.join(out, "stability.png"))

    soft = (probs.max(1) < 0.8).mean()
    L = [f"# Pitcher archetypes ({args.year})\n",
         f"{len(info)} pitchers with {MIN_PITCHES}+ pitches. Gaussian mixture on arsenal shape "
         f"({X.shape[1]} profile components: delivery, primary fastball, movement map, speed map; "
         "equal weight per block). BIC picked "
         f"**{k} archetypes** with **{cov}** covariance.\n",
         f"- Bootstrap stability: mean adjusted Rand index {ari:.2f} across {N_BOOT} refits "
         "(1 = identical groupings).",
         f"- Agreement with k-means (same k): adjusted Rand index {km_ari:.2f}.",
         f"- {100 * soft:.0f}% of pitchers have no archetype with 80%+ membership (they sit between groups).\n",
         "Jaccard per archetype: above 0.75 is stable, 0.6–0.75 is a real pattern with fuzzy edges, below 0.6 "
         "is not reliable. Names are generated from each group's averages (slot and velocity are relative "
         "to this season's pitchers).\n",
         sl.fmt(desc[["archetype", "name", "pitchers", "lefty_pct", "arm_angle", "fb_velo", "fb_ivb", "fb_hb",
                      "primary_fb", "jaccard"]], 1),
         "## Pitch mix and examples\n",
         sl.fmt(desc[["archetype", "mix", "examples"]], 1),
         "![](arsenal_maps.png)\n", "![](profile_space.png)\n", "![](stability.png)\n", "![](bic.png)\n",
         "## Notable pitchers\n",
         sl.fmt(notable[["name", "archetype", "archetype_name", "prob", "second", "second_prob"]], 2)]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
