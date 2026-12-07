"""Statistical significance testing for Token Prepending vs Vanilla (Member D).

Computes paired bootstrap confidence intervals (95% CI, B=10,000 by default) and
two-sided paired bootstrap/permutation p-values for Spearman correlation differences
on sentence pairs. Runs completely on CPU from NPZ caches.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from .ablation import cache_file_for_run
    from .error_analysis import percentile_rank_norm
    from .utils import (
        DEFAULT_CACHE_DIR,
        DEFAULT_TABLES_DIR,
        QWEN2_MODEL,
        STS_SHORT_NAMES,
        load_pair_cache,
        spearman_x100,
        write_csv_and_markdown,
    )
except ImportError:
    from ablation import cache_file_for_run  # type: ignore
    from error_analysis import percentile_rank_norm  # type: ignore
    from utils import (  # type: ignore
        DEFAULT_CACHE_DIR,
        DEFAULT_TABLES_DIR,
        QWEN2_MODEL,
        STS_SHORT_NAMES,
        load_pair_cache,
        spearman_x100,
        write_csv_and_markdown,
    )


def _rank_rows_2d(mat: np.ndarray) -> np.ndarray:
    """Fast vectorized tie-free/approx-tie rank along axis=1 for bootstrap speed,
    falling back to exact average ranks when ties exist."""
    # Exact average ranks per row using argsort twice + tie averaging for small/moderate B chunks
    b, n = mat.shape
    out = np.empty((b, n), dtype=np.float64)
    for i in range(b):
        arr = mat[i]
        sorter = np.argsort(arr, kind="mergesort")
        inv = np.empty(n, dtype=np.intp)
        inv[sorter] = np.arange(n, dtype=np.intp)
        s = arr[sorter]
        obs = np.r_[True, s[1:] != s[:-1]]
        dense = obs.cumsum()[inv]
        count = np.r_[np.nonzero(obs)[0], n]
        out[i] = 0.5 * (count[dense] + count[dense - 1] + 1.0)
    return out


def _spearman_chunk_x100(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact Spearman x100 for a 2D chunk [B, N] of resampled pairs."""
    rx = _rank_rows_2d(x)
    ry = _rank_rows_2d(y)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    num = np.sum(rx * ry, axis=1)
    denom = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(denom > 0, num / denom, np.nan)
    return rho * 100.0


def paired_bootstrap_spearman(
    sim_a: np.ndarray,
    sim_b: np.ndarray,
    gold: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 3407,
    chunk_size: int = 500,
) -> Dict[str, Any]:
    """Paired bootstrap CI and two-sided p-value for Δ Spearman = Spearman(b, gold) - Spearman(a, gold).

    Also computes a paired sign-flip permutation p-value on per-pair rank-error reduction
    ``d_i = |rank_norm(a_i) - rank_norm(gold_i)| - |rank_norm(b_i) - rank_norm(gold_i)|``.
    """
    a = np.asarray(sim_a, dtype=np.float64)
    b = np.asarray(sim_b, dtype=np.float64)
    g = np.asarray(gold, dtype=np.float64)
    n = g.shape[0]
    if not (a.shape == b.shape == g.shape and n >= 2):
        raise ValueError(f"Mismatched or too-small arrays: {a.shape}, {b.shape}, {g.shape}")

    obs_a = spearman_x100(a, g)
    obs_b = spearman_x100(b, g)
    obs_delta = obs_b - obs_a

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, chunk_size):
        end = min(start + chunk_size, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        sa = _spearman_chunk_x100(a[idx], g[idx])
        sb = _spearman_chunk_x100(b[idx], g[idx])
        deltas[start:end] = sb - sa

    valid = deltas[np.isfinite(deltas)]
    ci_low = float(np.percentile(valid, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value testing H0: delta = 0
    p_le = float((np.sum(valid <= 0.0) + 1.0) / (len(valid) + 1.0))
    p_ge = float((np.sum(valid >= 0.0) + 1.0) / (len(valid) + 1.0))
    p_boot = float(min(1.0, 2.0 * min(p_le, p_ge)))

    # Paired sign-flip permutation test on rank-error reduction (fast, exact)
    gr = percentile_rank_norm(g)
    err_diff = np.abs(percentile_rank_norm(a) - gr) - np.abs(percentile_rank_norm(b) - gr)
    obs_err_imp = float(err_diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (signs @ err_diff) / n
    p_perm_err = float((np.sum(np.abs(perm_means) >= abs(obs_err_imp)) + 1.0) / (n_boot + 1.0))

    significant = (ci_low > 0.0) or (ci_high < 0.0)
    return {
        "n_pairs": int(n),
        "n_boot": int(len(valid)),
        "spearman_a": obs_a,
        "spearman_b": obs_b,
        "delta": obs_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_width": ci_high - ci_low,
        "p_value_boot": p_boot,
        "mean_rank_err_imp": obs_err_imp,
        "p_value_perm_err": p_perm_err,
        "significant_95": bool(significant),
    }


def run_stats_suite(args: argparse.Namespace) -> pd.DataFrame:
    """Run paired bootstrap tests across all cached datasets and key comparisons."""
    comparisons: List[Tuple[str, str, int, str, int]] = [
        ("TP(-1) vs Vanilla(-1)", "vanilla", -1, "tp", -1),
        ("TP(-2) vs Vanilla(-2)", "vanilla", -2, "tp", -2),
        ("Vanilla(-2) vs Vanilla(-1) [EE only]", "vanilla", -1, "vanilla", -2),
        ("TP(-2) vs Vanilla(-1) [TP + EE]", "vanilla", -1, "tp", -2),
    ]

    rows: List[Dict[str, Any]] = []
    for ds in args.datasets:
        cfg_v = {
            "model": args.model_name_or_path,
            "dataset": ds,
            "prompt": args.prompt,
            "plan": "vanilla",
            "tp_start": 0,
            "tp_exit": 0,
            "pst_position": "none",
            "num_pst": 0,
            "pst_mode": "vanilla",
            "max_length": args.max_length,
            "seed": args.seed,
        }
        cfg_tp = {
            "model": args.model_name_or_path,
            "dataset": ds,
            "prompt": args.prompt,
            "plan": "tp",
            "tp_start": args.tp_starting_index,
            "tp_exit": args.tp_exiting_index,
            "pst_position": "before_sent",
            "num_pst": 1,
            "pst_mode": "standard",
            "max_length": args.max_length,
            "seed": args.seed,
        }
        pv = cache_file_for_run(args.cache_dir, cfg_v)
        pt = cache_file_for_run(args.cache_dir, cfg_tp)
        if not pv.exists() or not pt.exists():
            print(f"[SKIP] Missing cache for {ds}. Run ablation.py first.")
            continue

        cos_v, gold, _, _ = load_pair_cache(pv)
        cos_tp, gold_tp, _, _ = load_pair_cache(pt)
        if not np.allclose(gold, gold_tp):
            raise ValueError(f"Gold mismatch for {ds}")

        arrays = {"vanilla": cos_v, "tp": cos_tp}
        short = STS_SHORT_NAMES.get(ds, ds)

        for label, plan_a, lay_a, plan_b, lay_b in comparisons:
            if lay_a not in arrays[plan_a] or lay_b not in arrays[plan_b]:
                continue
            res = paired_bootstrap_spearman(
                sim_a=arrays[plan_a][lay_a],
                sim_b=arrays[plan_b][lay_b],
                gold=gold,
                n_boot=args.n_boot,
                alpha=args.alpha,
                seed=args.seed,
            )
            note = "Small sample (n=197): wide CI expected" if res["n_pairs"] < 220 else ""
            rows.append(
                {
                    "dataset": short,
                    "prompt": args.prompt,
                    "comparison": label,
                    **res,
                    "note": note,
                }
            )
            print(
                f"[STATS] {short:10s} | {label:36s} | Δ={res['delta']:+6.2f} "
                f"95% CI [{res['ci_low']:+6.2f}, {res['ci_high']:+6.2f}] p={res['p_value_boot']:.4f}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        write_csv_and_markdown(
            df,
            args.tables_dir / "stats_significance",
            title=f"Paired Bootstrap Significance Tests (B={args.n_boot}, prompt={args.prompt}, seed={args.seed})",
            notes=(
                "Pipeline is training-free and deterministic given fixed seed=3407 for CPU-generated <PST> init. "
                "Uncertainty reflects finite-sample pair variability via paired bootstrap resampling. "
                "STS22-en has only n=197 pairs, yielding wider CIs than STS-B (n=1,379), SemRel-eng (n=2,600), or SICK-R (n=4,927)."
            ),
            floatfmt=".3f",
        )
    return df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Member D Statistical Significance Tests (CPU-only)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["STS12", "STS13", "STS14", "STS15", "STS16", "STSBenchmark", "SICKRelatedness", "STS22-en", "SemRel-eng", "STS17-en"],
    )
    parser.add_argument("--model_name_or_path", type=str, default=QWEN2_MODEL)
    parser.add_argument("--prompt", type=str, default="cot")
    parser.add_argument("--tp_starting_index", type=int, default=1)
    parser.add_argument("--tp_exiting_index", type=int, default=6)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--tables_dir", type=Path, default=DEFAULT_TABLES_DIR)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    run_stats_suite(args)


if __name__ == "__main__":
    main()
