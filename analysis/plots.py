"""Slide-ready figure generator for Member D (CPU-only, reads from analysis/tables/ and results/).

Exports high-resolution PNG (300 dpi) and PDF figures to ``analysis/figures/`` with a
consistent slide-friendly typography and colorblind-safe palette.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .utils import (
        DEFAULT_FIGURES_DIR,
        DEFAULT_TABLES_DIR,
        load_external_results,
        load_reproduce_results,
    )
except ImportError:
    from utils import (  # type: ignore
        DEFAULT_FIGURES_DIR,
        DEFAULT_TABLES_DIR,
        load_external_results,
        load_reproduce_results,
    )


PALETTE = {
    "vanilla_last": "#64748B",  # Slate
    "vanilla_ee": "#2563EB",    # Blue
    "tp_last": "#D97706",       # Amber
    "tp_ee": "#059669",         # Emerald
    "pos": "#059669",
    "neg": "#DC2626",
    "accent": "#7C3AED",
}


def apply_slide_style() -> None:
    """Configure consistent, readable Matplotlib defaults for presentation slides."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.labelweight": "bold",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10.5,
            "figure.titlesize": 15,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def save_fig(fig: plt.Figure, figures_dir: Path, name: str) -> List[Path]:
    """Save figure as 300-dpi PNG and vector PDF."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{name}.png"
    pdf_path = figures_dir / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]


# ---------------------------------------------------------------------------
# Figure 1: 2x2 Ablation Bar Chart + Component Decomposition
# ---------------------------------------------------------------------------

def plot_ablation_2x2(tables_dir: Path, figures_dir: Path) -> List[str]:
    generated: List[str] = []
    sts_path = tables_dir / "ablation_2x2_sts.csv"
    ext_path = tables_dir / "ablation_2x2_external.csv"

    panels = []
    if sts_path.exists():
        df_sts = pd.read_csv(sts_path)
        for prompt in df_sts["prompt"].unique():
            sub = df_sts[(df_sts["prompt"] == prompt) & (df_sts["dataset"] == "STS Avg.")]
            if not sub.empty:
                panels.append((f"7 STS Avg. ({prompt})", sub.iloc[0]))
    if ext_path.exists():
        df_ext = pd.read_csv(ext_path)
        for _, row in df_ext.iterrows():
            ds_label = f"{row['dataset']}*" if row["dataset"] == "STS22-en" else str(row["dataset"])
            panels.append((f"{ds_label} ({row['prompt']})", row))

    if not panels:
        return generated

    # 1A: 4-config grouped bar chart
    labels = [p[0] for p in panels]
    v1 = [float(p[1]["vanilla_last"]) for p in panels]
    v2 = [float(p[1]["vanilla_ee"]) for p in panels]
    t1 = [float(p[1]["tp_last"]) for p in panels]
    t2 = [float(p[1]["tp_ee"]) for p in panels]

    x = np.arange(len(labels))
    w = 0.19
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(max(14, 2.3 * len(labels) + 5), 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    bars1 = ax1.bar(x - 1.5 * w, v1, w, label="Vanilla (L28 / -1)", color=PALETTE["vanilla_last"])
    bars2 = ax1.bar(x - 0.5 * w, v2, w, label="Vanilla + EE (L27 / -2)", color=PALETTE["vanilla_ee"])
    bars3 = ax1.bar(x + 0.5 * w, t1, w, label="TP (L28 / -1)", color=PALETTE["tp_last"])
    bars4 = ax1.bar(x + 1.5 * w, t2, w, label="TP + EE (L27 / -2)", color=PALETTE["tp_ee"])

    for bars in (bars1, bars2, bars3, bars4):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Spearman Correlation (×100)")
    ax1.set_title("2×2 Ablation: Token Prepending vs Early-Exit")
    ax1.set_ylim(min(min(v1 + v2 + t1 + t2) - 8, 30), max(v1 + v2 + t1 + t2) + 9)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=True)

    # 1B: Decomposition (Δ_TP, Δ_EE, Interaction)
    d_tp = [float(p[1]["delta_tp_only"]) for p in panels]
    d_ee = [float(p[1]["delta_ee_only"]) for p in panels]
    inter = [float(p[1]["interaction"]) for p in panels]
    w2 = 0.25
    ax2.bar(x - w2, d_tp, w2, label="TP only: TP(-1) − V(-1)", color=PALETTE["tp_last"])
    ax2.bar(x, d_ee, w2, label="EE only: V(-2) − V(-1)", color=PALETTE["vanilla_ee"])
    ax2.bar(x + w2, inter, w2, label="Interaction (Synergy)", color=PALETTE["accent"])
    ax2.axhline(0, color="#111827", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.set_ylabel("Δ Spearman (×100)")
    ax2.set_title("Effect Decomposition (Main Effects & Synergy)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=True)

    fig.suptitle("Qwen2-7B Ablation Study: Contributions of Token Prepending & Early-Exit", y=1.02)
    fig.text(
        0.5,
        -0.08,
        "*STS22-en (n=197, Member C raw newlines: Δ_total = −3.45) is preprocessing-sensitive & small-sample; see Fig. 4 & README (inconclusive).",
        ha="center",
        fontsize=9.5,
        style="italic",
        color="#475569",
    )
    fig.subplots_adjust(wspace=0.26, bottom=0.26)
    save_fig(fig, figures_dir, "fig1_ablation_2x2")
    generated.append("fig1_ablation_2x2")
    return generated


# ---------------------------------------------------------------------------
# Figure 2: Sweep of k (tp_exiting_index) and start_layer (Figure 4c)
# ---------------------------------------------------------------------------

def plot_sweep_k_and_start(tables_dir: Path, figures_dir: Path) -> List[str]:
    k_path = tables_dir / "ablation_sweep_k.csv"
    st_path = tables_dir / "ablation_sweep_start.csv"
    if not k_path.exists():
        return []

    df_k = pd.read_csv(k_path)
    has_start = st_path.exists()
    fig, axes = plt.subplots(1, 2 if has_start else 1, figsize=(13 if has_start else 7.5, 4.8))
    ax_k = axes[0] if has_start else axes

    for ds, color, marker in [("Avg.", PALETTE["tp_ee"], "o"), ("STS-B", PALETTE["vanilla_ee"], "s"), ("SICK-R", PALETTE["tp_last"], "^")]:
        sub = df_k[df_k["dataset"] == ds].sort_values("tp_exit_0based")
        if sub.empty:
            continue
        ax_k.plot(sub["tp_exit_0based"], sub["spearman_layer_m2"], marker=marker, linewidth=2.2, label=f"{ds} (Layer 27 / -2)", color=color)
        if ds == "Avg.":
            ax_k.plot(sub["tp_exit_0based"], sub["spearman_layer_m1"], marker=marker, linestyle="--", linewidth=1.6, alpha=0.8, label=f"{ds} (Layer 28 / -1)", color=color)

    ax_k.axvline(6, color="#DC2626", linestyle=":", linewidth=1.6, label="Default tp_exit=6 (1-based L7)")
    ticks = sorted(df_k["tp_exit_0based"].unique())
    ax_k.set_xticks(ticks)
    ax_k.set_xticklabels([f"{t}\n(L{t+1})" for t in ticks])
    ax_k.set_xlabel("tp_exiting_index (0-based) / 1-based Exit Layer")
    ax_k.set_ylabel("Spearman Correlation (×100)")
    ax_k.set_title("Effect of TP End Layer k (tp_start = 1)")
    ax_k.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True)

    if has_start:
        df_st = pd.read_csv(st_path)
        ax_s = axes[1]
        for ds, color, marker in [("Avg.", PALETTE["tp_ee"], "o"), ("STS-B", PALETTE["vanilla_ee"], "s"), ("SICK-R", PALETTE["tp_last"], "^")]:
            sub = df_st[df_st["dataset"] == ds].sort_values("tp_start_0based")
            if sub.empty:
                continue
            ax_s.plot(sub["tp_start_0based"], sub["spearman_layer_m2"], marker=marker, linewidth=2.2, label=f"{ds} (L27 / -2)", color=color)
        st_ticks = sorted(df_st["tp_start_0based"].unique())
        ax_s.set_xticks(st_ticks)
        ax_s.set_xticklabels([f"{t}\n(L{t+1})" for t in st_ticks])
        ax_s.set_xlabel("tp_starting_index (0-based) / 1-based First TP Layer")
        ax_s.set_ylabel("Spearman Correlation (×100)")
        ax_s.set_title("Effect of TP Start Layer (tp_exit = 6)")
        ax_s.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True)

    fig.suptitle("Intermediate TP Scope Sensitivity (Reproducing Paper Figure 4c Trend)", y=1.02)
    fig.subplots_adjust(wspace=0.25, bottom=0.24)
    save_fig(fig, figures_dir, "fig2_sweep_k_start")
    return ["fig2_sweep_k_start"]


# ---------------------------------------------------------------------------
# Figure 3: Sweep of Exit Layer M (Figure 4d)
# ---------------------------------------------------------------------------

def plot_sweep_exit_layer_m(tables_dir: Path, figures_dir: Path) -> List[str]:
    m_path = tables_dir / "ablation_sweep_M.csv"
    if not m_path.exists():
        return []
    df_m = pd.read_csv(m_path)
    prompts = list(df_m["prompt"].unique())
    fig, axes = plt.subplots(1, len(prompts), figsize=(6.8 * len(prompts), 4.8), squeeze=False)

    for idx, prompt in enumerate(prompts):
        ax = axes[0, idx]
        sub = df_m[(df_m["prompt"] == prompt) & (df_m["dataset"] == "STS Avg.")].sort_values("layer_1based")
        if sub.empty:
            continue
        ax.plot(sub["layer_1based"], sub["vanilla"], marker="o", linewidth=2.2, color=PALETTE["vanilla_last"], label="Vanilla")
        ax.plot(sub["layer_1based"], sub["tp"], marker="s", linewidth=2.4, color=PALETTE["tp_ee"], label="Token Prepending")
        ax.fill_between(sub["layer_1based"], sub["vanilla"], sub["tp"], alpha=0.14, color=PALETTE["tp_ee"])

        layers = sub["layer_1based"].to_list()
        negs = sub["output_layer_neg"].to_list()
        ax.set_xticks(layers)
        ax.set_xticklabels([f"L{l}\n({n})" for l, n in zip(layers, negs)], fontsize=9.5)
        ax.set_xlabel("1-based Layer Index (Python negative index)")
        ax.set_ylabel("7-STS Avg. Spearman (×100)")
        ax.set_title(f"Exit Layer M Sweep — {prompt.upper()}")
        ax.legend(loc="best", frameon=True)

    fig.suptitle("Qwen2-7B (28 Layers): Early-Exit Layer M Trend (L28 = Post-RMSNorm)", y=1.02)
    save_fig(fig, figures_dir, "fig3_sweep_exit_layer_M")
    return ["fig3_sweep_exit_layer_M"]


# ---------------------------------------------------------------------------
# Figure 4: Δ (TP − Vanilla) Across All Datasets (+ 95% Bootstrap CI)
# ---------------------------------------------------------------------------

def plot_delta_by_dataset(tables_dir: Path, figures_dir: Path) -> List[str]:
    stats_path = tables_dir / "stats_significance.csv"
    rows = []

    if stats_path.exists():
        df_s = pd.read_csv(stats_path)
        sub = df_s[df_s["comparison"] == "TP(-2) vs Vanilla(-1) [TP + EE]"]
        if sub.empty:
            sub = df_s[df_s["comparison"] == "TP(-2) vs Vanilla(-2)"]
        for _, r in sub.iterrows():
            is_sts22 = str(r["dataset"]) == "STS22-en"
            ds_label = (
                f"STS22-en* (n={int(r['n_pairs'])}, inconclusive)"
                if is_sts22
                else f"{r['dataset']} (n={int(r['n_pairs'])})"
            )
            rows.append(
                {
                    "dataset": ds_label,
                    "delta": float(r["delta"]),
                    "err_low": float(r["delta"] - r["ci_low"]),
                    "err_high": float(r["ci_high"] - r["delta"]),
                    "has_ci": True,
                    "inconclusive": is_sts22,
                }
            )
    else:
        # Fallback to existing verified results on disk (no fabricated numbers)
        repro = load_reproduce_results()
        if len(repro) >= 2:
            for col in ["STS12", "STS13", "STS14", "STS15", "STS16", "STS-B", "SICK-R"]:
                rows.append(
                    {
                        "dataset": col,
                        "delta": float(repro.iloc[1][col] - repro.iloc[0][col]),
                        "err_low": 0.0,
                        "err_high": 0.0,
                        "has_ci": False,
                        "inconclusive": False,
                    }
                )
        ext = load_external_results()
        if not ext.empty:
            for ds in ["STS17-en", "SemRel-eng", "STS22-en"]:
                sub = ext[ext["dataset_name"] == ds]
                v1 = sub[(sub["plan"] == "vanilla") & (sub["output_layer"] == -1)]["spearman_x100"]
                t2 = sub[(sub["plan"] == "tp") & (sub["output_layer"] == -2)]["spearman_x100"]
                if len(v1) == 1 and len(t2) == 1:
                    n = int(sub["n"].iloc[0])
                    is_sts22 = ds == "STS22-en"
                    rows.append(
                        {
                            "dataset": f"{ds}* (n={n}, inconclusive)" if is_sts22 else f"{ds} (n={n})",
                            "delta": float(t2.iloc[0] - v1.iloc[0]),
                            "err_low": 0.0,
                            "err_high": 0.0,
                            "has_ci": False,
                            "inconclusive": is_sts22,
                        }
                    )

    if not rows:
        return []

    df = pd.DataFrame(rows).sort_values("delta", ascending=True)
    y = np.arange(len(df))
    colors = [
        "#94A3B8" if inc else (PALETTE["pos"] if d >= 0 else PALETTE["neg"])
        for d, inc in zip(df["delta"], df["inconclusive"])
    ]

    fig, ax = plt.subplots(figsize=(10.8, max(5.2, 0.54 * len(df) + 1.8)))
    bars = ax.barh(y, df["delta"], color=colors, height=0.62, alpha=0.92)
    for bar, inc in zip(bars, df["inconclusive"]):
        if inc:
            bar.set_hatch("//")
            bar.set_edgecolor("#475569")
    if df["has_ci"].any():
        ax.errorbar(
            df["delta"],
            y,
            xerr=[df["err_low"], df["err_high"]],
            fmt="none",
            ecolor="#111827",
            elinewidth=1.5,
            capsize=4,
        )
    ax.axvline(0, color="#111827", linewidth=1.1)

    max_right = float((df["delta"] + df["err_high"]).max())
    min_left = float((df["delta"] - df["err_low"]).min())
    span = max(max_right - min_left, 1.0)
    ax.set_xlim(min(min_left - 0.14 * span, -1.0), max_right + 0.24 * span)

    for yi, (_, r) in enumerate(df.iterrows()):
        d = r["delta"]
        offset = (r["err_high"] + 0.02 * span) if d >= 0 else -(r["err_low"] + 0.02 * span)
        lbl = f"{d:+.2f} (norm*)" if r["inconclusive"] and r["has_ci"] else f"{d:+.2f}"
        ax.text(d + offset, yi, lbl, va="center", ha="left" if d >= 0 else "right", fontsize=10.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(df["dataset"])
    ax.set_xlabel("Δ Spearman (×100): TP + EE (L27) − Vanilla (L28)")
    title_suffix = "with 95% Paired Bootstrap CI" if df["has_ci"].any() else "(Point Estimates from Existing Results)"
    ax.set_title(f"Per-Dataset Performance Gain/Drop {title_suffix}")
    if df["inconclusive"].any():
        fig.text(
            0.5,
            -0.02,
            "*STS22-en (n=197) is inconclusive: Member D whitespace-normalized = +10.18 (CI width 15.5) vs Member C raw newlines = −3.45.",
            ha="center",
            fontsize=9.5,
            style="italic",
            color="#475569",
        )
    save_fig(fig, figures_dir, "fig4_delta_by_dataset")
    return ["fig4_delta_by_dataset"]


# ---------------------------------------------------------------------------
# Figure 5: <PST> Position, Count, and Lifecycle Ablations (Table 3 & 14)
# ---------------------------------------------------------------------------

def plot_pst_variants(tables_dir: Path, figures_dir: Path) -> List[str]:
    p_path = tables_dir / "ablation_pst_variants.csv"
    if not p_path.exists():
        return []
    df = pd.read_csv(p_path)
    df_avg = df[df["dataset"] == "Avg."]
    groups = [("pst_position", "<PST> Position"), ("pst_count", "Number of <PST> Tokens"), ("pst_lifecycle", "<PST> Lifecycle (Before/After TP)")]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, (grp, title) in zip(axes, groups):
        sub = df_avg[df_avg["group"] == grp]
        if sub.empty:
            continue
        x = np.arange(len(sub))
        w = 0.35
        ax.bar(x - w / 2, sub["spearman_layer_m1"], w, label="Layer 28 (-1)", color=PALETTE["tp_last"])
        ax.bar(x + w / 2, sub["spearman_layer_m2"], w, label="Layer 27 (-2)", color=PALETTE["tp_ee"])
        for xi, (_, r) in enumerate(sub.iterrows()):
            ax.text(xi + w / 2, r["spearman_layer_m2"] + 0.3, f"{r['spearman_layer_m2']:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["variant"], rotation=22, ha="right", fontsize=9.5)
        ax.set_ylabel("Avg. Spearman (×100)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("<PST> Design Ablations (Reproducing Paper Table 3 & Table 14)", y=1.02)
    save_fig(fig, figures_dir, "fig5_pst_ablations")
    return ["fig5_pst_ablations"]


# ---------------------------------------------------------------------------
# Figure 6: Error Analysis Subgroup Breakdown
# ---------------------------------------------------------------------------

def plot_error_subgroups(tables_dir: Path, figures_dir: Path) -> List[str]:
    sub_path = tables_dir / "error_subgroups_all.csv"
    if not sub_path.exists():
        return []
    df = pd.read_csv(sub_path)
    generated: List[str] = []

    for ds in df["dataset"].unique():
        sub = df[df["dataset"] == ds].copy()
        features = list(sub["feature"].unique())
        n_feat = len(features)
        cols = 3
        rows = int(np.ceil(n_feat / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(18.5, 4.9 * rows))
        axes_flat = np.atleast_1d(axes).ravel()
        dropped_nan: List[str] = []

        for ax, feat in zip(axes_flat, features):
            fsub_raw = sub[sub["feature"] == feat]
            nan_rows = fsub_raw[fsub_raw["delta_spearman"].isna()]
            for _, nr in nan_rows.iterrows():
                dropped_nan.append(f"{nr['subgroup']} (n={int(nr['n_pairs'])})")
            fsub = fsub_raw[fsub_raw["delta_spearman"].notna()].copy()
            if fsub.empty:
                ax.axis("off")
                continue
            y = np.arange(len(fsub))
            vals = fsub["delta_spearman"].to_numpy(dtype=float)
            bar_colors = [PALETTE["pos"] if v >= 0 else PALETTE["neg"] for v in vals]
            ax.barh(y, vals, color=bar_colors, height=0.55)
            ax.axvline(0, color="#111827", linewidth=1.0)
            ax.set_yticks(y)
            ax.set_yticklabels([f"{s}\n(n={int(n)})" for s, n in zip(fsub["subgroup"], fsub["n_pairs"])], fontsize=9.5)
            ax.set_xlabel("Δ Spearman (TP − Vanilla)", fontsize=10.5)
            ax.set_title(feat.replace("_", " ").title(), pad=10)

            lo, hi = float(min(0.0, vals.min())), float(max(0.0, vals.max()))
            span = max(hi - lo, 1.0)
            ax.set_xlim(lo - 0.28 * span if lo < 0 else -0.05 * span, hi + 0.28 * span if hi > 0 else 0.05 * span)
            pad = 0.03 * span
            for yi, v in enumerate(vals):
                ax.text(v + (pad if v >= 0 else -pad), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9.5, fontweight="bold")

        for ax in axes_flat[n_feat:]:
            ax.axis("off")

        fig.suptitle(f"Error Analysis by Feature Subgroup — {ds}", y=0.99)
        if dropped_nan:
            fig.text(
                0.5,
                0.01,
                f"Omitted subgroups with n < 5 (undefined Spearman): {', '.join(dropped_nan)}",
                ha="center",
                fontsize=9.5,
                style="italic",
                color="#475569",
            )
        fig.subplots_adjust(wspace=0.68, hspace=0.52, top=0.90, bottom=0.09)
        fname = f"fig6_error_subgroups_{ds.replace('-', '_')}"
        save_fig(fig, figures_dir, fname)
        generated.append(fname)

    return generated


# ---------------------------------------------------------------------------
# Figure 7: Optional Section 5.9 / Figure 5 Pivot Token Spearman
# ---------------------------------------------------------------------------

def plot_pivot_spearman(tables_dir: Path, figures_dir: Path) -> List[str]:
    p_path = tables_dir / "pivot_spearman_by_layer.csv"
    if not p_path.exists():
        return []
    df = pd.read_csv(p_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    for plan, color, marker in [("vanilla", PALETTE["vanilla_last"], "o"), ("tp", PALETTE["tp_ee"], "s")]:
        sub = df[df["plan"] == plan].sort_values("layer_1based")
        ax1.plot(sub["layer_1based"], sub["spearman_pivot_vs_sent_x100"], marker=marker, linewidth=2.2, color=color, label=plan.upper())
        ax2.plot(sub["layer_1based"], sub["mean_cos_pivot_to_sent_tokens"], marker=marker, linewidth=2.2, color=color, label=plan.upper())

    ax1.set_xlabel("Layer (1-based)")
    ax1.set_ylabel("Spearman (Pivot vs Mean Sentence Tokens, ×100)")
    ax1.set_title("Pivot-to-Sentence Semantic Alignment")
    ax1.legend(frameon=True)

    ax2.set_xlabel("Layer (1-based)")
    ax2.set_ylabel("Mean Cosine Similarity (Pivot ↔ Sentence Tokens)")
    ax2.set_title("Intra-Sentence Pivot-Token Cosine")
    ax2.legend(frameon=True)

    fig.suptitle("Section 5.9 / Figure 5: Layer-wise Pivot Token Alignment (Vanilla vs TP)", y=1.02)
    save_fig(fig, figures_dir, "fig7_pivot_spearman")
    return ["fig7_pivot_spearman"]


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate slide-ready figures from analysis tables")
    parser.add_argument("--tables_dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--figures_dir", type=Path, default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args(argv)

    apply_slide_style()
    generated: List[str] = []
    generated += plot_ablation_2x2(args.tables_dir, args.figures_dir)
    generated += plot_sweep_k_and_start(args.tables_dir, args.figures_dir)
    generated += plot_sweep_exit_layer_m(args.tables_dir, args.figures_dir)
    generated += plot_delta_by_dataset(args.tables_dir, args.figures_dir)
    generated += plot_pst_variants(args.tables_dir, args.figures_dir)
    generated += plot_error_subgroups(args.tables_dir, args.figures_dir)
    generated += plot_pivot_spearman(args.tables_dir, args.figures_dir)

    print(f"[PLOTS] Generated {len(generated)} figure(s) in {args.figures_dir}: {generated}", flush=True)


if __name__ == "__main__":
    main()
