"""Error analysis for Token Prepending vs Vanilla (Member D).

Reads per-pair cosine similarities from NPZ caches produced by ``analysis/ablation.py``
(CPU-only, no model forward required) and produces:
1. Per-pair normalized error tables (percentile-rank normalization matching Spearman + min-max).
2. Top-N most improved & top-N most degraded sentence pairs (CSV + Markdown).
3. Subgroup performance breakdown by measurable linguistic/structural features:
   sentence length, lexical Jaccard overlap, negation presence (and asymmetric negation),
   length difference, gold similarity level, and truncation status (critical for STS22-en).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from .ablation import cache_file_for_run
    from .utils import (
        DEFAULT_CACHE_DIR,
        DEFAULT_SENTEVAL_DATA,
        DEFAULT_TABLES_DIR,
        QWEN2_MODEL,
        STS_SHORT_NAMES,
        load_dataset_pairs,
        load_pair_cache,
        rankdata_average,
        spearman_x100,
        write_csv_and_markdown,
    )
except ImportError:
    from ablation import cache_file_for_run  # type: ignore
    from utils import (  # type: ignore
        DEFAULT_CACHE_DIR,
        DEFAULT_SENTEVAL_DATA,
        DEFAULT_TABLES_DIR,
        QWEN2_MODEL,
        STS_SHORT_NAMES,
        load_dataset_pairs,
        load_pair_cache,
        rankdata_average,
        spearman_x100,
        write_csv_and_markdown,
    )


WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NEGATION_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|none|nothing|nobody|nowhere|hardly|barely|scarcely|without|cannot)\b|n't\b",
    flags=re.IGNORECASE,
)


def percentile_rank_norm(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D array to [0, 1] via average percentile ranks (consistent with Spearman)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n <= 1:
        return np.zeros_like(arr)
    ranks = rankdata_average(arr)
    return (ranks - 1.0) / (n - 1.0)


def minmax_norm(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D array to [0, 1] via min-max scaling."""
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def extract_pair_features(
    s1: Sequence[str],
    s2: Sequence[str],
    gold: np.ndarray,
    tok_len_s1: Optional[np.ndarray] = None,
    tok_len_s2: Optional[np.ndarray] = None,
    trunc_s1: Optional[np.ndarray] = None,
    trunc_s2: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Compute measurable linguistic & structural features for each sentence pair."""
    n = len(s1)
    gold_mm = minmax_norm(gold)
    rows: List[Dict[str, Any]] = []

    for i in range(n):
        t1, t2 = s1[i], s2[i]
        w1 = WORD_RE.findall(t1.lower())
        w2 = WORD_RE.findall(t2.lower())
        set1, set2 = set(w1), set(w2)
        union = len(set1 | set2)
        jaccard = (len(set1 & set2) / union) if union > 0 else 0.0

        len1, len2 = len(w1), len(w2)
        mean_len = 0.5 * (len1 + len2)
        len_diff = abs(len1 - len2)
        len_ratio = max(len1, len2) / max(1, min(len1, len2))

        neg1 = bool(NEGATION_RE.search(t1))
        neg2 = bool(NEGATION_RE.search(t2))
        has_neg = neg1 or neg2
        asym_neg = neg1 != neg2

        tr1 = bool(trunc_s1[i]) if trunc_s1 is not None else False
        tr2 = bool(trunc_s2[i]) if trunc_s2 is not None else False
        trunc_count = int(tr1) + int(tr2)

        rows.append(
            {
                "pair_idx": i,
                "sentence1": t1,
                "sentence2": t2,
                "gold": float(gold[i]),
                "gold_norm": float(gold_mm[i]),
                "len_w1": len1,
                "len_w2": len2,
                "mean_len_w": mean_len,
                "len_diff_w": len_diff,
                "len_ratio": len_ratio,
                "jaccard_overlap": jaccard,
                "neg_s1": neg1,
                "neg_s2": neg2,
                "has_negation": has_neg,
                "asymmetric_negation": asym_neg,
                "tok_len_s1": int(tok_len_s1[i]) if tok_len_s1 is not None else -1,
                "tok_len_s2": int(tok_len_s2[i]) if tok_len_s2 is not None else -1,
                "trunc_s1": tr1,
                "trunc_s2": tr2,
                "any_truncated": tr1 or tr2,
                "trunc_status": (
                    "both_truncated" if trunc_count == 2 else ("one_truncated" if trunc_count == 1 else "untruncated")
                ),
            }
        )
    df = pd.DataFrame(rows)

    # Discretize continuous features into interpretable buckets
    q_len = np.quantile(df["mean_len_w"], [1 / 3, 2 / 3])
    df["length_bucket"] = np.where(
        df["mean_len_w"] <= q_len[0],
        f"short (<= {q_len[0]:.0f}w)",
        np.where(df["mean_len_w"] <= q_len[1], f"medium ({q_len[0]:.0f}-{q_len[1]:.0f}w)", f"long (> {q_len[1]:.0f}w)"),
    )
    df["overlap_bucket"] = np.where(
        df["jaccard_overlap"] < 0.2,
        "low (<0.2)",
        np.where(df["jaccard_overlap"] < 0.5, "mid (0.2-0.5)", "high (>=0.5)"),
    )
    df["negation_bucket"] = np.where(
        df["asymmetric_negation"],
        "asymmetric_negation (1 side)",
        np.where(df["has_negation"], "both_negation", "no_negation"),
    )
    df["len_diff_bucket"] = np.where(
        df["len_diff_w"] <= 2,
        "balanced (<=2w diff)",
        np.where(df["len_diff_w"] <= 6, "moderate (3-6w diff)", "large (>6w diff)"),
    )
    df["gold_bucket"] = np.where(
        df["gold_norm"] < 1 / 3,
        "low_gold (bottom 1/3)",
        np.where(df["gold_norm"] < 2 / 3, "mid_gold (middle 1/3)", "high_gold (top 1/3)"),
    )
    return df


def analyze_pair_errors(
    dataset: str,
    s1: Sequence[str],
    s2: Sequence[str],
    gold: np.ndarray,
    cos_vanilla: np.ndarray,
    cos_tp: np.ndarray,
    meta: Optional[Dict[str, Any]] = None,
    top_n: int = 15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-pair errors, top improved/degraded examples, and subgroup breakdowns."""
    meta = meta or {}
    df = extract_pair_features(
        s1=s1,
        s2=s2,
        gold=gold,
        tok_len_s1=meta.get("tok_len_s1"),
        tok_len_s2=meta.get("tok_len_s2"),
        trunc_s1=meta.get("trunc_s1"),
        trunc_s2=meta.get("trunc_s2"),
    )
    df["cos_vanilla"] = np.asarray(cos_vanilla, dtype=np.float64)
    df["cos_tp"] = np.asarray(cos_tp, dtype=np.float64)
    df["delta_cos"] = df["cos_tp"] - df["cos_vanilla"]

    # Primary: percentile-rank normalization (aligned with Spearman objective)
    gold_r = percentile_rank_norm(gold)
    v_r = percentile_rank_norm(cos_vanilla)
    tp_r = percentile_rank_norm(cos_tp)
    df["gold_rank_norm"] = gold_r
    df["vanilla_rank_norm"] = v_r
    df["tp_rank_norm"] = tp_r
    df["err_vanilla_rank"] = np.abs(v_r - gold_r)
    df["err_tp_rank"] = np.abs(tp_r - gold_r)
    df["improvement_rank"] = df["err_vanilla_rank"] - df["err_tp_rank"]

    # Secondary: min-max normalization
    gold_m = minmax_norm(gold)
    v_m = minmax_norm(cos_vanilla)
    tp_m = minmax_norm(cos_tp)
    df["err_vanilla_minmax"] = np.abs(v_m - gold_m)
    df["err_tp_minmax"] = np.abs(tp_m - gold_m)
    df["improvement_minmax"] = df["err_vanilla_minmax"] - df["err_tp_minmax"]

    example_cols = [
        "pair_idx",
        "gold",
        "cos_vanilla",
        "cos_tp",
        "err_vanilla_rank",
        "err_tp_rank",
        "improvement_rank",
        "mean_len_w",
        "jaccard_overlap",
        "has_negation",
        "any_truncated",
        "sentence1",
        "sentence2",
    ]
    top_improved = df.sort_values("improvement_rank", ascending=False).head(top_n)[example_cols].copy()
    top_degraded = df.sort_values("improvement_rank", ascending=True).head(top_n)[example_cols].copy()

    # Subgroup breakdown across all feature dimensions
    feature_groups = [
        ("length", "length_bucket"),
        ("lexical_overlap", "overlap_bucket"),
        ("negation", "negation_bucket"),
        ("length_diff", "len_diff_bucket"),
        ("gold_similarity", "gold_bucket"),
    ]
    if df["any_truncated"].any():
        feature_groups.append(("truncation", "trunc_status"))

    subgroup_rows: List[Dict[str, Any]] = []
    short_name = STS_SHORT_NAMES.get(dataset, dataset)
    for feat_name, col in feature_groups:
        for bucket_val, grp in df.groupby(col, sort=True):
            n_g = len(grp)
            if n_g >= 5 and grp["gold"].nunique() >= 2:
                sp_v = spearman_x100(grp["cos_vanilla"].to_numpy(), grp["gold"].to_numpy())
                sp_tp = spearman_x100(grp["cos_tp"].to_numpy(), grp["gold"].to_numpy())
                delta_sp = sp_tp - sp_v
            else:
                sp_v = sp_tp = delta_sp = float("nan")
            subgroup_rows.append(
                {
                    "dataset": short_name,
                    "feature": feat_name,
                    "subgroup": str(bucket_val),
                    "n_pairs": int(n_g),
                    "pct_dataset": float(100.0 * n_g / len(df)),
                    "spearman_vanilla": sp_v,
                    "spearman_tp": sp_tp,
                    "delta_spearman": delta_sp,
                    "mean_err_vanilla_rank": float(grp["err_vanilla_rank"].mean()),
                    "mean_err_tp_rank": float(grp["err_tp_rank"].mean()),
                    "mean_improvement_rank": float(grp["improvement_rank"].mean()),
                    "pct_pairs_improved": float(100.0 * (grp["improvement_rank"] > 0).mean()),
                }
            )
    subgroups_df = pd.DataFrame(subgroup_rows)
    return df, top_improved, top_degraded, subgroups_df


def run_error_analysis_for_dataset(
    dataset: str,
    args: argparse.Namespace,
) -> Optional[pd.DataFrame]:
    """Load cached Vanilla & TP arrays for a dataset and export all error-analysis tables."""
    cfg_v = {
        "model": args.model_name_or_path,
        "dataset": dataset,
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
        "dataset": dataset,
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
    path_v = cache_file_for_run(args.cache_dir, cfg_v)
    path_tp = cache_file_for_run(args.cache_dir, cfg_tp)
    if not path_v.exists() or not path_tp.exists():
        print(f"[SKIP] Missing cache for {dataset} ({path_v.name} or {path_tp.name}). Run ablation.py first.")
        return None

    cos_v_dict, gold_v, _meta_v, _ = load_pair_cache(path_v)
    cos_tp_dict, gold_tp, meta_tp, _ = load_pair_cache(path_tp)
    if not np.allclose(gold_v, gold_tp):
        raise ValueError(f"Gold score mismatch between Vanilla and TP caches for {dataset}")

    v_layer = args.vanilla_layer
    tp_layer = args.tp_layer
    if v_layer not in cos_v_dict or tp_layer not in cos_tp_dict:
        raise ValueError(f"Requested layers (v={v_layer}, tp={tp_layer}) not in cache for {dataset}")

    s1, s2, _ = load_dataset_pairs(dataset, senteval_data_dir=args.senteval_data)
    pair_df, top_imp, top_deg, sub_df = analyze_pair_errors(
        dataset=dataset,
        s1=s1,
        s2=s2,
        gold=gold_v,
        cos_vanilla=cos_v_dict[v_layer],
        cos_tp=cos_tp_dict[tp_layer],
        meta=meta_tp,
        top_n=args.top_n,
    )

    short = STS_SHORT_NAMES.get(dataset, dataset)
    tag = f"{short}_{args.prompt}_v{v_layer}_tp{tp_layer}"
    pair_df.to_csv(args.tables_dir / f"error_pairs_{tag}.csv", index=False, encoding="utf-8")

    norm_note = (
        "Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). "
        "err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved)."
    )
    write_csv_and_markdown(
        top_imp,
        args.tables_dir / f"error_top_improved_{short}",
        title=f"Top-{args.top_n} Pairs Most Improved by TP on {short} ({args.prompt}, Vanilla L{v_layer} vs TP L{tp_layer})",
        notes=norm_note,
        floatfmt=".4f",
    )
    write_csv_and_markdown(
        top_deg,
        args.tables_dir / f"error_top_degraded_{short}",
        title=f"Top-{args.top_n} Pairs Most Degraded by TP on {short} ({args.prompt}, Vanilla L{v_layer} vs TP L{tp_layer})",
        notes=norm_note,
        floatfmt=".4f",
    )
    write_csv_and_markdown(
        sub_df,
        args.tables_dir / f"error_subgroups_{short}",
        title=f"Subgroup Error Analysis on {short} ({args.prompt}, Vanilla L{v_layer} vs TP L{tp_layer})",
        notes=norm_note,
        floatfmt=".3f",
    )
    print(f"[ERROR ANALYSIS] Exported tables for {short} (n={len(pair_df)})", flush=True)
    return sub_df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Member D Error Analysis (CPU-only from NPZ caches)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["STSBenchmark", "SICKRelatedness", "STS22-en", "SemRel-eng", "STS17-en"],
    )
    parser.add_argument("--model_name_or_path", type=str, default=QWEN2_MODEL)
    parser.add_argument("--prompt", type=str, default="cot")
    parser.add_argument("--vanilla_layer", type=int, default=-1, help="Output layer for Vanilla (-1 or -2)")
    parser.add_argument("--tp_layer", type=int, default=-2, help="Output layer for TP (-1 or -2)")
    parser.add_argument("--tp_starting_index", type=int, default=1)
    parser.add_argument("--tp_exiting_index", type=int, default=6)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--top_n", type=int, default=15)
    parser.add_argument("--senteval_data", type=Path, default=DEFAULT_SENTEVAL_DATA)
    parser.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--tables_dir", type=Path, default=DEFAULT_TABLES_DIR)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    all_subs: List[pd.DataFrame] = []
    for ds in args.datasets:
        sub = run_error_analysis_for_dataset(ds, args)
        if sub is not None:
            all_subs.append(sub)
    if all_subs:
        combined = pd.concat(all_subs, ignore_index=True)
        write_csv_and_markdown(
            combined,
            args.tables_dir / "error_subgroups_all",
            title="Combined Subgroup Error Analysis Across Datasets",
            notes="See per-dataset files for top-N example pairs.",
            floatfmt=".3f",
        )


if __name__ == "__main__":
    main()
