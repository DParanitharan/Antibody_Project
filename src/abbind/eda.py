"""Exploratory figures. Generated, never hand-edited.

Static, so no hover layer and no dark mode. Palette is the validated three-slot
categorical set, a one-hue sequential ramp and a blue-red diverging pair with a
gray midpoint. Aqua sits below 3:1 on this surface, so every figure carries
direct labels and ships beside its CSV.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from abbind import artifacts, paths

SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
SEQ = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
DIVERGING = ("#2a78d6", "#f0efec", "#d03b3b")
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
GOOD, CRITICAL = "#0ca30c", "#d03b3b"


def _style(ax, title=None, xlabel=None, ylabel=None):
    """Recessive chrome: hairline grid, no top or right spine, muted ticks."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, axis="y", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    return ax


def _save(fig, name: str, tight: bool = True):
    target = paths.FIGURES / f"{name}.png"
    fig.patch.set_facecolor(SURFACE)
    if tight:
        fig.tight_layout()
    artifacts.atomic_write(target, lambda p: fig.savefig(
        p, dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25))
    plt.close(fig)
    return target


def depth_and_ties(work: pd.DataFrame) -> list:
    """Depth per group against its tie fraction: how much order each fold carries."""
    rows = []
    for group, part in work.groupby("system_group"):
        counts = part["pkd"].round(6).value_counts()
        tied = int(counts[counts > 1].sum())
        rows.append({
            "group": int(group),
            "structures": "+".join(sorted(part["pdb"].unique())),
            "n": len(part),
            "distinct": len(counts),
            "tie_fraction": tied / len(part),
        })
    table = pd.DataFrame(rows).sort_values("n", ascending=False)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    y = np.arange(len(table))
    left.barh(y, table["n"], color=SERIES[0], height=0.62, zorder=2)
    left.set_yticks(y, table["structures"], fontsize=8)
    left.invert_yaxis()
    _style(left, "Usable variants per R5a fold", "variants")
    for i, value in enumerate(table["n"]):
        left.text(value + 1.5, i, str(value), va="center", color=INK2, fontsize=8)

    colours = [CRITICAL if f > 0.5 else SERIES[0] for f in table["tie_fraction"]]
    right.barh(y, table["tie_fraction"], color=colours, height=0.62, zorder=2)
    right.set_yticks(y, table["structures"], fontsize=8)
    right.invert_yaxis()
    right.set_xlim(0, 1)
    _style(right, "Share of rows tied in the label", "tie fraction")
    for i, value in enumerate(table["tie_fraction"]):
        right.text(value + 0.015, i, f"{value:.0%}", va="center", color=INK2, fontsize=8)
    right.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    return [_save(fig, "eda_depth_and_ties"), table]


def affinity_by_structure(work: pd.DataFrame, censored: dict) -> list:
    """pKd spread per structure, with any censored structure marked."""
    order = work.groupby("pdb")["pkd"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, pdb in enumerate(order):
        values = work.loc[work["pdb"] == pdb, "pkd"].to_numpy()
        jitter = np.random.default_rng(i).normal(0, 0.07, len(values))
        flagged = str(pdb) in censored
        ax.scatter(np.full(len(values), i) + jitter, values, s=12,
                   color=CRITICAL if flagged else SERIES[0], alpha=0.75,
                   linewidths=0.5, edgecolors=SURFACE, zorder=3)
        ax.hlines(np.median(values), i - 0.3, i + 0.3, color=INK, linewidth=1.6, zorder=4)
    ax.set_xticks(range(len(order)), order, fontsize=8, rotation=45, ha="right")
    _style(ax, "Affinity spread per structure (red = detection ceiling)", None, "pKd")
    return [_save(fig, "eda_affinity_by_structure")]


def noise_floor_figure(resolved: pd.DataFrame) -> list:
    """Duplicate-key disagreement: the only replicate information in the data."""
    grouped = resolved.groupby(["pdb", "condition"])["pkd"]
    spreads = np.array([
        values.max() - values.min() for _, values in grouped if len(values) > 1
    ])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(spreads, bins=np.arange(0, spreads.max() + 0.12, 0.08),
            color=SERIES[0], edgecolor=SURFACE, linewidth=0.8, zorder=2)
    ax.axvline(0.268, color=CRITICAL, linewidth=1.4)
    ax.text(0.278, ax.get_ylim()[1] * 0.92, "pooled replicate SD 0.268",
            color=CRITICAL, fontsize=8)
    exact = int((spreads == 0).sum())
    ax.text(0.02, ax.get_ylim()[1] * 0.75,
            f"{exact} keys agree exactly\n(copies, not replicates)",
            color=INK2, fontsize=8)
    _style(ax, "Spread within repeated (structure, mutation) keys",
           "pKd spread within a key", "keys")
    return [_save(fig, "eda_noise_floor")]


def censoring_figure(resolved: pd.DataFrame, pdb: str = "4i77") -> list:
    """The pile-up that marks a detection limit rather than a measurement."""
    part = resolved[resolved["pdb"] == pdb]
    if part.empty:
        return []
    counts = part["affinity_molar"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    colours = [CRITICAL if i == 0 else SERIES[0] for i in range(len(counts))]
    ax.bar(range(len(counts)), counts.to_numpy(), color=colours, zorder=2)
    ax.set_xticks(range(len(counts)), [f"{v:.0e}" for v in counts.index],
                  rotation=45, ha="right", fontsize=7)
    top = counts.iloc[0]
    ax.text(0, top + 0.15, f"{top} rows at the tightest value",
            color=CRITICAL, fontsize=8, ha="left")
    _style(ax, f"{pdb}: measured affinities (red = assay limit)",
           "Kd (molar)", "rows")
    return [_save(fig, "eda_censoring")]


def polarity_figure(table: pd.DataFrame) -> list:
    """Structure-anchored polarity for every system, admitted or not."""
    part = table[table["polarity_rho"].notna()].copy()
    part = part.sort_values("polarity_rho")
    # Colour by the manifest's verdict, not by the sign of rho: a value near
    # zero is "unclear", which is not the same claim as "inverted".
    palette = {"normal": MUTED, "inverted": CRITICAL, "contradicted": CRITICAL}
    colours = [
        GOOD if admitted == "yes" else palette.get(polarity, BASELINE)
        for admitted, polarity in zip(part["admitted"], part["polarity"], strict=True)
    ]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    y = np.arange(len(part))
    ax.barh(y, part["polarity_rho"], color=colours, height=0.62, zorder=2)
    ax.set_yticks(y, part["system"], fontsize=8)
    ax.axvline(0, color=INK, linewidth=1.0)
    _style(ax, "Polarity: rho(distance from crystal, score)",
           "negative = normal polarity", None)
    fig.text(0.01, 0.015,
             "green admitted    grey normal, not admitted    "
             "red inverted or contradicted    pale unclear",
             color=INK2, fontsize=8)
    fig.subplots_adjust(bottom=0.16)
    return [_save(fig, "eda_polarity", tight=False)]


def mutation_counts(work: pd.DataFrame) -> list:
    """How many mutations each variant carries, per structure."""
    pivot = (
        work.assign(bucket=work["n_mut"].clip(upper=6))
        .pivot_table(index="pdb", columns="bucket", values="pkd", aggfunc="size")
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(pivot))
    for i, column in enumerate(sorted(pivot.columns)):
        values = pivot[column].to_numpy()
        ax.bar(range(len(pivot)), values, bottom=bottom, zorder=2,
               color=SEQ[min(i + 1, len(SEQ) - 1)], edgecolor=SURFACE, linewidth=1.2,
               label=f"{int(column)}" + ("+" if column == 6 else ""))
        bottom += values
    ax.set_xticks(range(len(pivot)), pivot.index, rotation=45, ha="right", fontsize=8)
    _style(ax, "Mutations per variant", None, "variants")
    legend = ax.legend(title="mutations", fontsize=8, title_fontsize=8,
                       frameon=False, loc="upper right")
    plt.setp(legend.get_texts(), color=INK2)
    plt.setp(legend.get_title(), color=INK2)
    return [_save(fig, "eda_mutation_counts")]


def leakage_figure(probe: pd.DataFrame, top: int = 18) -> list:
    """Features that mostly encode which system a row came from."""
    part = probe.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(part))
    colours = [CRITICAL if r > 2 else SERIES[0] for r in part["ratio"]]
    ax.barh(y, part["ratio"], color=colours, height=0.62, zorder=2)
    ax.set_yticks(y, part.index, fontsize=7)
    ax.axvline(1.0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    _style(ax, "Leakage probe: between-system over within-system spread",
           "ratio (red > 2: mostly a system label)", None)
    return [_save(fig, "eda_leakage")]


def similarity_heatmap(matrix: pd.DataFrame, name: str, title: str) -> list:
    """Sequential one-hue heatmap of pairwise k-mer Jaccard."""
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(matrix.to_numpy(), cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix)), matrix.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(matrix)), matrix.index, fontsize=8)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            value = matrix.iloc[i, j]
            if i != j and value >= 0.8:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        color="#ffffff", fontsize=7)
    bar = fig.colorbar(image, ax=ax, fraction=0.046)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc="left", pad=8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    return [_save(fig, name)]


ARM_COLOURS = {"neither": MUTED, "probability": SERIES[1],
               "embedding": SERIES[0], "both": SERIES[2]}
ARM_LABELS = {"neither": "chemistry only", "probability": "+ probability (LLR)",
              "embedding": "+ embedding", "both": "+ both"}


def arm_category(arm: str) -> str:
    """Which representations an arm carries, for colour and for reading order."""
    has_llr, has_embedding = "llr" in arm, "emb:" in arm
    if has_llr and has_embedding:
        return "both"
    if has_embedding:
        return "embedding"
    if has_llr:
        return "probability"
    return "neither"


def arm_comparison(summary: pd.DataFrame, baselines: pd.DataFrame, rung: str,
                   prior: float | None = None, name: str | None = None) -> list:
    """Dot-and-whisker of every arm's best family, against baseline and prior.

    Dots rather than bars: the interval is the point, and a bar invites reading
    its length instead of the overlap.
    """
    part = (summary[summary["rung"] == rung]
            .sort_values("mean_spearman", ascending=False)
            .groupby("arm", as_index=False).first()
            .sort_values("mean_spearman"))
    best_baseline = None
    if baselines is not None and not baselines.empty:
        rows = baselines[baselines["rung"] == rung]
        if not rows.empty:
            best_baseline = rows.loc[rows["mean_spearman"].idxmax()]

    height = max(3.2, 0.34 * len(part) + 1.6)
    fig, ax = plt.subplots(figsize=(8.4, height))
    _style(ax, title=f"{rung}: within-complex Spearman by feature arm",
           xlabel="mean Spearman over held-out complexes (95% CI over groups)")
    ax.grid(True, color=GRID, linewidth=0.6, axis="x", zorder=0)
    ax.grid(False, axis="y")
    ax.axvline(0.0, color=BASELINE, linewidth=1.0, zorder=1)

    seen = []
    for y, row in enumerate(part.itertuples()):
        category = arm_category(row.arm)
        colour = ARM_COLOURS[category]
        ax.plot([row.ci_low, row.ci_high], [y, y], color=colour, linewidth=2.0,
                solid_capstyle="round", zorder=3)
        ax.plot([row.mean_spearman], [y], marker="o", markersize=7, color=colour,
                markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=4,
                label=ARM_LABELS[category] if category not in seen else None)
        seen.append(category)
        ax.text(row.ci_high + 0.012, y, f"{row.mean_spearman:+.3f}", color=INK,
                fontsize=7.5, va="center")

    ax.set_yticks(range(len(part)))
    ax.set_yticklabels([f"{r.arm}  ({r.family})" for r in part.itertuples()],
                       fontsize=7.5, color=INK2)
    ax.set_ylim(-0.8, len(part) + 0.1)
    span = float(part["ci_high"].max() - part["ci_low"].min())
    ax.set_xlim(float(part["ci_low"].min()) - 0.05,
                float(part["ci_high"].max()) + 0.10 * max(span, 0.4))

    # Drawn after the limits are fixed, because a reference far below every arm
    # falls outside them. Its line would then be clipped while its label still
    # rendered, leaving text pointing at nothing. Off-scale references are named
    # at the edge they sit beyond, carrying their value.
    # The bottom margin is free: the legend takes the top left and the longest
    # arm names take the top right.
    floor = -0.55
    low, high = ax.get_xlim()

    def reference(value: float, label: str, colour: str, style: str) -> None:
        if low <= value <= high:
            ax.axvline(value, color=colour, linewidth=1.2, linestyle=style, zorder=2)
            ax.text(value - 0.008, floor, f"{label}  ", color=colour,
                    fontsize=7.5, va="center", ha="right")
            return
        beyond_left = value < low
        ax.text(low + 0.008 if beyond_left else high - 0.008, floor,
                f"{'<- ' if beyond_left else ''}{label}{'' if beyond_left else ' ->'}",
                color=colour, fontsize=7.5, va="center",
                ha="left" if beyond_left else "right")

    if best_baseline is not None:
        reference(float(best_baseline["mean_spearman"]),
                  f"best baseline ({best_baseline['baseline']}) "
                  f"{float(best_baseline['mean_spearman']):+.3f}", CRITICAL, "--")
    if prior is not None:
        reference(prior, f"measured prior {prior:+.3f}", INK2, ":")
    # Upper left: the best arms sit far right, so that corner is empty in both
    # panels, while the lower left carries the weakest arms' whiskers.
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK2,
              handletextpad=0.6, borderaxespad=0.8)
    return [_save(fig, name or f"results_arms_{rung.lower()}")]


# The adapted model has nothing to adapt on at k = 0, so the source model
# stands in there. Mixing the two is what the slide's caption describes.
TRANSFER_SUBSETS = (("heavy_only", "Heavy-chain candidates", SERIES[0]),
                    ("light_involving", "Light-chain candidates", CRITICAL))


def transfer_curve(summary: pd.DataFrame,
                   arm: str = "tabular+llr+emb:whole_absolute",
                   name: str = "results_transfer_by_chain") -> list:
    """R5+k by chain: what k purchased assays buy on a new complex.

    One arm of twelve, so the arm is named in the title: the by-chain gap is
    largest on the chemistry-only arm and narrows or reverses wherever an
    embedding is present. The default is the arm with the strongest transfer
    curve, so the figure cannot be read as the headline while showing a weaker
    cell (Principle 76).
    """
    if arm not in set(summary["arm"]):
        raise ValueError(f"no arm {arm!r} in summary; have {sorted(set(summary['arm']))}")
    part = summary[summary["arm"] == arm]
    ks = sorted(part["k"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    width = 0.36
    for offset, (subset, label, colour) in zip((-width / 2, width / 2),
                                               TRANSFER_SUBSETS, strict=True):
        values = []
        for k in ks:
            rows = part[(part["k"] == k) & (part["subset"] == subset)]
            wanted = "source_only" if k == 0 else "transfer"
            match = rows[rows["estimator"] == wanted]["mean_spearman"]
            values.append(float(match.iloc[0]) if len(match) else float("nan"))
        positions = [i + offset for i in range(len(ks))]
        ax.bar(positions, values, width, color=colour, label=label, zorder=3)
        for x, v in zip(positions, values, strict=True):
            ax.text(x, v + (0.022 if v >= 0 else -0.022), f"{v:+.3f}",
                    ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=8, color=INK)

    ax.axhline(0, color=BASELINE, linewidth=1.0, zorder=2)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"k = {int(k)}" for k in ks], fontsize=9, color=INK2)
    ax.set_ylim(-0.32, 0.52)
    _style(ax, title=f"Adapted model, within-complex Spearman  ({arm})",
           ylabel="mean Spearman")
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK2,
              handletextpad=0.6, borderaxespad=0.4)
    return [_save(fig, name)]
