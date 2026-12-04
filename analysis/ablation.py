"""Ablation study runner for Token Prepending (Member D).

Supports:
- ``from_existing_only``: CPU-only decomposition from existing ``results/`` files.
- ``sanity_check``: verifies wrapper & hook parity against ``results/sts_reproduce.txt``.
- ``core_2x2``: 4 configs (Vanilla / Vanilla+EE / TP / TP+EE) + full M-layer sweep in 1 pass.
- ``external_cache``: caches per-pair cosine similarities & truncation metadata on External datasets.
- ``sweep_k``: sweeps ``tp_exiting_index`` (2..11) and ``tp_starting_index`` (0..3).
- ``pst_variants``: sweeps <PST> position, count (1,2,3,5), and initial-only / drop-after-TP.
- ``all``: runs sanity_check -> core_2x2 -> external_cache -> sweep_k -> pst_variants.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from .utils import (
        DEFAULT_CACHE_DIR,
        DEFAULT_SENTEVAL_DATA,
        DEFAULT_TABLES_DIR,
        EXTERNAL_DATASETS,
        QWEN2_MODEL,
        STS_SHORT_NAMES,
        STS_TASKS,
        encode_sentence_pairs_multilayer,
        layer_index_to_1based,
        load_backbone_and_tokenizer,
        load_dataset_pairs,
        load_external_results,
        load_pair_cache,
        load_reproduce_results,
        make_config_hash,
        save_pair_cache,
        set_global_seed,
        spearman_x100,
        tp_scope_description,
        write_csv_and_markdown,
    )
except ImportError:
    from utils import (  # type: ignore
        DEFAULT_CACHE_DIR,
        DEFAULT_SENTEVAL_DATA,
        DEFAULT_TABLES_DIR,
        EXTERNAL_DATASETS,
        QWEN2_MODEL,
        STS_SHORT_NAMES,
        STS_TASKS,
        encode_sentence_pairs_multilayer,
        layer_index_to_1based,
        load_backbone_and_tokenizer,
        load_dataset_pairs,
        load_external_results,
        load_pair_cache,
        load_reproduce_results,
        make_config_hash,
        save_pair_cache,
        set_global_seed,
        spearman_x100,
        tp_scope_description,
        write_csv_and_markdown,
    )


def compute_2x2_decomposition(
    v_last: float,
    v_ee: float,
    tp_last: float,
    tp_ee: float,
) -> Dict[str, float]:
    """Decompose TP + Early-Exit gain into main effects and interaction."""
    delta_tp = tp_last - v_last
    delta_ee = v_ee - v_last
    delta_total = tp_ee - v_last
    interaction = delta_total - (delta_tp + delta_ee)
    return {
        "vanilla_last": v_last,
        "vanilla_ee": v_ee,
        "tp_last": tp_last,
        "tp_ee": tp_ee,
        "delta_tp_only": delta_tp,
        "delta_ee_only": delta_ee,
        "delta_total": delta_total,
        "interaction": interaction,
    }


def cache_file_for_run(cache_dir: Path, config: Dict[str, Any]) -> Path:
    """Deterministic NPZ cache filename for a (dataset, model, prompt, plan, tp_cfg) run."""
    tag = (
        f"{config['dataset']}_{config['prompt']}_{config['plan']}"
        f"_s{config['tp_start']}_e{config['tp_exit']}"
        f"_{config['pst_position']}_n{config['num_pst']}_{config['pst_mode']}"
    )
    h = make_config_hash(config)
    return cache_dir / f"{tag}_{h}.npz"


def run_or_load_cached(
    model: Any,
    tokenizer: Any,
    pst_token_id: int,
    dataset: str,
    prompt_method: str,
    plan: str,
    output_layers: Sequence[int],
    tp_start: int = 1,
    tp_exit: int = 6,
    pst_position: str = "before_sent",
    num_pst: int = 1,
    pst_mode: str = "standard",
    batch_size: int = 16,
    max_length: int = 512,
    seed: int = 3407,
    model_name: str = QWEN2_MODEL,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    senteval_data_dir: Path = DEFAULT_SENTEVAL_DATA,
    resume: bool = True,
) -> Tuple[Dict[int, np.ndarray], np.ndarray, Dict[str, Any], Path]:
    """Load cached pair similarities if available (with all requested layers), else run model."""
    cfg = {
        "model": model_name,
        "dataset": dataset,
        "prompt": prompt_method,
        "plan": plan,
        "tp_start": tp_start if plan == "tp" else 0,
        "tp_exit": tp_exit if plan == "tp" else 0,
        "pst_position": pst_position if plan == "tp" else "none",
        "num_pst": num_pst if plan == "tp" else 0,
        "pst_mode": pst_mode if plan == "tp" else "vanilla",
        "max_length": max_length,
        "seed": seed,
    }
    cache_path = cache_file_for_run(cache_dir, cfg)
    if resume and cache_path.exists():
        cos_by_layer, gold, meta, _saved_cfg = load_pair_cache(cache_path)
        if all(layer in cos_by_layer for layer in output_layers):
            print(f"[CACHE HIT] {cache_path.name}", flush=True)
            return cos_by_layer, gold, meta, cache_path

    s1, s2, gold_list = load_dataset_pairs(dataset, senteval_data_dir=senteval_data_dir)
    cos_by_layer, meta = encode_sentence_pairs_multilayer(
        model=model,
        tokenizer=tokenizer,
        s1=s1,
        s2=s2,
        prompt_method=prompt_method,
        plan=plan,
        output_layers=output_layers,
        tp_start=tp_start,
        tp_exit=tp_exit,
        pst_token_id=pst_token_id,
        pst_position=pst_position,
        num_pst=num_pst,
        pst_mode=pst_mode,
        batch_size=batch_size,
        max_length=max_length,
        desc=f"{dataset} | {prompt_method} | {plan}({pst_mode},[{tp_start},{tp_exit}))",
    )
    save_pair_cache(cache_path, cos_by_layer, gold_list, meta, cfg)
    return cos_by_layer, np.asarray(gold_list, dtype=np.float64), meta, cache_path


# ---------------------------------------------------------------------------
# Mode 0: CPU-only summary from existing results/
# ---------------------------------------------------------------------------

def build_from_existing_only(tables_dir: Path = DEFAULT_TABLES_DIR) -> pd.DataFrame:
    """Build 2x2 decomposition table for External datasets directly from results/external_evaluation/."""
    ext_df = load_external_results()
    if ext_df.empty:
        print("Warning: results/external_evaluation/external_full.csv not found.")
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for ds in EXTERNAL_DATASETS:
        sub = ext_df[ext_df["dataset_name"] == ds]
        if len(sub) < 4:
            continue
        lookup = {(r["plan"], int(r["output_layer"])): float(r["spearman_x100"]) for _, r in sub.iterrows()}
        if not all(k in lookup for k in (("vanilla", -1), ("vanilla", -2), ("tp", -1), ("tp", -2))):
            continue
        decomp = compute_2x2_decomposition(
            v_last=lookup[("vanilla", -1)],
            v_ee=lookup[("vanilla", -2)],
            tp_last=lookup[("tp", -1)],
            tp_ee=lookup[("tp", -2)],
        )
        rows.append(
            {
                "dataset": ds,
                "prompt": sub["prompt"].iloc[0],
                "n_pairs": int(sub["n"].iloc[0]),
                **decomp,
            }
        )

    if rows:
        # Macro average row across external datasets
        df_ext = pd.DataFrame(rows)
        macro = {
            "dataset": "External Macro Avg.",
            "prompt": df_ext["prompt"].iloc[0],
            "n_pairs": int(df_ext["n_pairs"].sum()),
        }
        for col in [
            "vanilla_last",
            "vanilla_ee",
            "tp_last",
            "tp_ee",
            "delta_tp_only",
            "delta_ee_only",
            "delta_total",
            "interaction",
        ]:
            macro[col] = float(df_ext[col].mean())
        df_ext = pd.concat([df_ext, pd.DataFrame([macro])], ignore_index=True)
        write_csv_and_markdown(
            df_ext,
            tables_dir / "ablation_2x2_external",
            title="2x2 Ablation Decomposition on External Datasets (Qwen/Qwen2-7B, Pretended CoT, from results/external_evaluation/external_full.csv)",
            notes=(
                "delta_tp_only = TP(-1) - Vanilla(-1); delta_ee_only = Vanilla(-2) - Vanilla(-1); "
                "delta_total = TP(-2) - Vanilla(-1); interaction = delta_total - (delta_tp_only + delta_ee_only). "
                "Reused directly from Member C's verified Kaggle 2xT4 run."
            ),
        )
        print(f"Saved {tables_dir / 'ablation_2x2_external.csv'}", flush=True)
        return df_ext
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Mode 1: Sanity check against results/sts_reproduce.txt
# ---------------------------------------------------------------------------

def run_sanity_check(
    model: Any,
    tokenizer: Any,
    pst_token_id: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Verify native wrapper and multi_pst hook reproduce results/sts_reproduce.txt."""
    repro = load_reproduce_results()
    ref_v = repro.iloc[0] if len(repro) >= 1 else None
    ref_tp = repro.iloc[1] if len(repro) >= 2 else None

    records: List[Dict[str, Any]] = []
    v_scores, tp_native_scores, tp_hook_scores = [], [], []

    for task in STS_TASKS:
        short = STS_SHORT_NAMES[task]
        cos_v, gold, _, _ = run_or_load_cached(
            model, tokenizer, pst_token_id, task, "cot", "vanilla", [-1, -2],
            batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
            model_name=args.model_name_or_path, cache_dir=args.cache_dir,
            senteval_data_dir=args.senteval_data, resume=args.resume,
        )
        cos_tp, _, _, _ = run_or_load_cached(
            model, tokenizer, pst_token_id, task, "cot", "tp", [-1, -2],
            tp_start=1, tp_exit=6, pst_mode="standard",
            batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
            model_name=args.model_name_or_path, cache_dir=args.cache_dir,
            senteval_data_dir=args.senteval_data, resume=args.resume,
        )
        cos_hook, _, _, _ = run_or_load_cached(
            model, tokenizer, pst_token_id, task, "cot", "tp", [-2],
            tp_start=1, tp_exit=6, pst_mode="multi_pst", num_pst=1,
            batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
            model_name=args.model_name_or_path, cache_dir=args.cache_dir,
            senteval_data_dir=args.senteval_data, resume=args.resume,
        )
        sv = spearman_x100(cos_v[-1], gold)
        stp = spearman_x100(cos_tp[-2], gold)
        shook = spearman_x100(cos_hook[-2], gold)
        v_scores.append(sv)
        tp_native_scores.append(stp)
        tp_hook_scores.append(shook)

        rec: Dict[str, Any] = {
            "dataset": short,
            "vanilla_ours": sv,
            "vanilla_repro": float(ref_v[short]) if ref_v is not None else np.nan,
            "diff_vanilla": sv - float(ref_v[short]) if ref_v is not None else np.nan,
            "tp_native_ours": stp,
            "tp_repro": float(ref_tp[short]) if ref_tp is not None else np.nan,
            "diff_tp_repro": stp - float(ref_tp[short]) if ref_tp is not None else np.nan,
            "tp_hook_n1": shook,
            "diff_hook_vs_native": shook - stp,
        }
        records.append(rec)

    avg_v = float(np.mean(v_scores))
    avg_tp = float(np.mean(tp_native_scores))
    avg_hook = float(np.mean(tp_hook_scores))
    records.append(
        {
            "dataset": "Avg.",
            "vanilla_ours": avg_v,
            "vanilla_repro": float(ref_v["Avg."]) if ref_v is not None else np.nan,
            "diff_vanilla": avg_v - float(ref_v["Avg."]) if ref_v is not None else np.nan,
            "tp_native_ours": avg_tp,
            "tp_repro": float(ref_tp["Avg."]) if ref_tp is not None else np.nan,
            "diff_tp_repro": avg_tp - float(ref_tp["Avg."]) if ref_tp is not None else np.nan,
            "tp_hook_n1": avg_hook,
            "diff_hook_vs_native": avg_hook - avg_tp,
        }
    )
    df = pd.DataFrame(records)
    write_csv_and_markdown(
        df,
        args.tables_dir / "sanity_check",
        title="Sanity Check: Wrapper & Multi-PST Hook Parity vs results/sts_reproduce.txt (Qwen2-7B, CoT, seed=3407)",
        notes="Verifies (1) our cached encoder reproduces Member B's sts_reproduce.txt and (2) our non-invasive hook matches native senllm at num_pst=1.",
    )
    max_hook_diff = float(df["diff_hook_vs_native"].abs().max())
    print(
        f"[SANITY CHECK] Avg Vanilla={avg_v:.2f} (ref={ref_v['Avg.'] if ref_v is not None else 'N/A'}), "
        f"Avg TP(-2)={avg_tp:.2f} (ref={ref_tp['Avg.'] if ref_tp is not None else 'N/A'}), "
        f"Max |hook - native|={max_hook_diff:.4f}",
        flush=True,
    )
    return df


# ---------------------------------------------------------------------------
# Mode 2: Core 2x2 Ablation + Full M-layer Sweep (1 pass per plan!)
# ---------------------------------------------------------------------------

def run_core_2x2_and_sweep_m(
    model: Any,
    tokenizer: Any,
    pst_token_id: int,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run 2x2 ablation across 7 STS tasks & prompts, extracting all M layers in the same pass."""
    num_layers = model.config.num_hidden_layers
    m_layers = list(range(-args.m_sweep_depth, 0))  # e.g. -11..-1 -> Layers 18..28 for Qwen2-7B
    if -1 not in m_layers:
        m_layers.append(-1)
    if -2 not in m_layers:
        m_layers.append(-2)

    rows_2x2: List[Dict[str, Any]] = []
    rows_m: List[Dict[str, Any]] = []

    for prompt in args.prompts:
        per_task_decomp: List[Dict[str, Any]] = []
        per_layer_v: Dict[int, List[float]] = {m: [] for m in m_layers}
        per_layer_tp: Dict[int, List[float]] = {m: [] for m in m_layers}

        for task in STS_TASKS:
            short = STS_SHORT_NAMES[task]
            cos_v, gold, _, _ = run_or_load_cached(
                model, tokenizer, pst_token_id, task, prompt, "vanilla", m_layers,
                batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
                model_name=args.model_name_or_path, cache_dir=args.cache_dir,
                senteval_data_dir=args.senteval_data, resume=args.resume,
            )
            cos_tp, _, _, _ = run_or_load_cached(
                model, tokenizer, pst_token_id, task, prompt, "tp", m_layers,
                tp_start=args.tp_starting_index, tp_exit=args.tp_exiting_index,
                batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
                model_name=args.model_name_or_path, cache_dir=args.cache_dir,
                senteval_data_dir=args.senteval_data, resume=args.resume,
            )

            decomp = compute_2x2_decomposition(
                v_last=spearman_x100(cos_v[-1], gold),
                v_ee=spearman_x100(cos_v[-2], gold),
                tp_last=spearman_x100(cos_tp[-1], gold),
                tp_ee=spearman_x100(cos_tp[-2], gold),
            )
            row = {"prompt": prompt, "dataset": short, "n_pairs": len(gold), **decomp}
            rows_2x2.append(row)
            per_task_decomp.append(row)

            for m in m_layers:
                sv = spearman_x100(cos_v[m], gold)
                stp = spearman_x100(cos_tp[m], gold)
                per_layer_v[m].append(sv)
                per_layer_tp[m].append(stp)
                rows_m.append(
                    {
                        "prompt": prompt,
                        "dataset": short,
                        "output_layer_neg": m,
                        "layer_1based": layer_index_to_1based(m, num_layers),
                        "num_hidden_layers": num_layers,
                        "vanilla": sv,
                        "tp": stp,
                        "delta_tp_minus_vanilla": stp - sv,
                    }
                )

        # Average row across 7 STS tasks for this prompt
        avg_row: Dict[str, Any] = {
            "prompt": prompt,
            "dataset": "STS Avg.",
            "n_pairs": sum(r["n_pairs"] for r in per_task_decomp),
        }
        for key in [
            "vanilla_last", "vanilla_ee", "tp_last", "tp_ee",
            "delta_tp_only", "delta_ee_only", "delta_total", "interaction",
        ]:
            avg_row[key] = float(np.mean([r[key] for r in per_task_decomp]))
        rows_2x2.append(avg_row)

        for m in m_layers:
            mv = float(np.mean(per_layer_v[m]))
            mtp = float(np.mean(per_layer_tp[m]))
            rows_m.append(
                {
                    "prompt": prompt,
                    "dataset": "STS Avg.",
                    "output_layer_neg": m,
                    "layer_1based": layer_index_to_1based(m, num_layers),
                    "num_hidden_layers": num_layers,
                    "vanilla": mv,
                    "tp": mtp,
                    "delta_tp_minus_vanilla": mtp - mv,
                }
            )

    df_2x2 = pd.DataFrame(rows_2x2)
    df_m = pd.DataFrame(rows_m)
    write_csv_and_markdown(
        df_2x2,
        args.tables_dir / "ablation_2x2_sts",
        title=f"2x2 Ablation & Contribution Decomposition on 7 STS Tasks ({args.model_name_or_path})",
        notes=(
            f"tp_start={args.tp_starting_index}, tp_exit={args.tp_exiting_index} "
            f"(0-based; exits at 1-based Layer {args.tp_exiting_index + 1}). "
            f"Early-Exit uses output_layer=-2 (1-based Layer {layer_index_to_1based(-2, num_layers)} / {num_layers})."
        ),
    )
    write_csv_and_markdown(
        df_m,
        args.tables_dir / "ablation_sweep_M",
        title=f"Early-Exit Layer M Sweep ({args.model_name_or_path}, {num_layers} layers)",
        notes=(
            f"hidden_states has length {num_layers + 1}. output_layer=-1 is 1-based Layer {num_layers} (after RMSNorm); "
            f"output_layer=-2 is 1-based Layer {num_layers - 1} (before RMSNorm)."
        ),
    )
    return df_2x2, df_m


# ---------------------------------------------------------------------------
# Mode 3: External datasets per-pair cache (for Error Analysis & Bootstrap CI)
# ---------------------------------------------------------------------------

def run_external_cache(
    model: Any,
    tokenizer: Any,
    pst_token_id: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Cache per-pair cosine similarities & truncation flags for External datasets."""
    ext_ref = load_external_results()
    rows: List[Dict[str, Any]] = []
    for ds in EXTERNAL_DATASETS:
        # Use batch_size=8 for STS22-en (long articles) to stay safe on 2xT4
        bs = min(args.batch_size, 8) if ds == "STS22-en" else args.batch_size
        cos_v, gold, meta_v, _ = run_or_load_cached(
            model, tokenizer, pst_token_id, ds, "cot", "vanilla", [-1, -2],
            batch_size=bs, max_length=args.max_length, seed=args.seed,
            model_name=args.model_name_or_path, cache_dir=args.cache_dir,
            senteval_data_dir=args.senteval_data, resume=args.resume,
        )
        cos_tp, _, meta_tp, _ = run_or_load_cached(
            model, tokenizer, pst_token_id, ds, "cot", "tp", [-1, -2],
            tp_start=args.tp_starting_index, tp_exit=args.tp_exiting_index,
            batch_size=bs, max_length=args.max_length, seed=args.seed,
            model_name=args.model_name_or_path, cache_dir=args.cache_dir,
            senteval_data_dir=args.senteval_data, resume=args.resume,
        )
        decomp = compute_2x2_decomposition(
            v_last=spearman_x100(cos_v[-1], gold),
            v_ee=spearman_x100(cos_v[-2], gold),
            tp_last=spearman_x100(cos_tp[-1], gold),
            tp_ee=spearman_x100(cos_tp[-2], gold),
        )
        trunc_any = np.logical_or(meta_tp["trunc_s1"], meta_tp["trunc_s2"])
        rows.append(
            {
                "dataset": ds,
                "n_pairs": len(gold),
                "pct_pairs_truncated": float(100.0 * trunc_any.mean()),
                **decomp,
            }
        )
        if not ext_ref.empty:
            ref_v1 = ext_ref[(ext_ref["dataset_name"] == ds) & (ext_ref["plan"] == "vanilla") & (ext_ref["output_layer"] == -1)]
            if len(ref_v1) == 1:
                print(
                    f"[EXT VERIFY] {ds}: cached Vanilla(-1)={decomp['vanilla_last']:.2f} "
                    f"vs Member C={float(ref_v1['spearman_x100'].iloc[0]):.2f}",
                    flush=True,
                )
    df = pd.DataFrame(rows)
    write_csv_and_markdown(
        df,
        args.tables_dir / "ablation_2x2_external_cached",
        title="External Datasets 2x2 Ablation (Verified with Per-Pair Cache & Truncation Rate)",
    )
    return df


# ---------------------------------------------------------------------------
# Mode 4: Sweep end layer k (2..11) and start layer (0..3)
# ---------------------------------------------------------------------------

def run_sweep_k_and_start(
    model: Any,
    tokenizer: Any,
    pst_token_id: int,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep tp_exiting_index (k=2..11) and tp_starting_index (0..3) to reproduce Figure 4c."""
    datasets = list(STS_TASKS) if args.sweep_datasets == ["all_sts"] else args.sweep_datasets
    prompt = args.sweep_prompt

    rows_k: List[Dict[str, Any]] = []
    for k in range(2, 12):
        scope = tp_scope_description(args.tp_starting_index, k)
        s_m1, s_m2 = [], []
        for ds in datasets:
            short = STS_SHORT_NAMES.get(ds, ds)
            cos_tp, gold, _, _ = run_or_load_cached(
                model, tokenizer, pst_token_id, ds, prompt, "tp", [-1, -2],
                tp_start=args.tp_starting_index, tp_exit=k,
                batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
                model_name=args.model_name_or_path, cache_dir=args.cache_dir,
                senteval_data_dir=args.senteval_data, resume=args.resume,
            )
            r1 = spearman_x100(cos_tp[-1], gold)
            r2 = spearman_x100(cos_tp[-2], gold)
            s_m1.append(r1)
            s_m2.append(r2)
            rows_k.append(
                {
                    "prompt": prompt,
                    "dataset": short,
                    **scope,
                    "spearman_layer_m1": r1,
                    "spearman_layer_m2": r2,
                }
            )
        rows_k.append(
            {
                "prompt": prompt,
                "dataset": "Avg.",
                **scope,
                "spearman_layer_m1": float(np.mean(s_m1)),
                "spearman_layer_m2": float(np.mean(s_m2)),
            }
        )

    rows_start: List[Dict[str, Any]] = []
    for st in [0, 1, 2, 3]:
        if st >= args.tp_exiting_index:
            continue
        scope = tp_scope_description(st, args.tp_exiting_index)
        s_m1, s_m2 = [], []
        for ds in datasets:
            short = STS_SHORT_NAMES.get(ds, ds)
            cos_tp, gold, _, _ = run_or_load_cached(
                model, tokenizer, pst_token_id, ds, prompt, "tp", [-1, -2],
                tp_start=st, tp_exit=args.tp_exiting_index,
                batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
                model_name=args.model_name_or_path, cache_dir=args.cache_dir,
                senteval_data_dir=args.senteval_data, resume=args.resume,
            )
            r1 = spearman_x100(cos_tp[-1], gold)
            r2 = spearman_x100(cos_tp[-2], gold)
            s_m1.append(r1)
            s_m2.append(r2)
            rows_start.append(
                {
                    "prompt": prompt,
                    "dataset": short,
                    **scope,
                    "spearman_layer_m1": r1,
                    "spearman_layer_m2": r2,
                }
            )
        rows_start.append(
            {
                "prompt": prompt,
                "dataset": "Avg.",
                **scope,
                "spearman_layer_m1": float(np.mean(s_m1)),
                "spearman_layer_m2": float(np.mean(s_m2)),
            }
        )

    df_k = pd.DataFrame(rows_k)
    df_st = pd.DataFrame(rows_start)
    write_csv_and_markdown(
        df_k,
        args.tables_dir / "ablation_sweep_k",
        title=f"Sweep of Intermediate TP End Layer k (tp_exiting_index=2..11, prompt={prompt})",
        notes="tp_exit_0based is the code arg (--tp_exiting_index); tp_exit_layer_1based = tp_exit_0based + 1 (matches Paper Fig 4c).",
    )
    write_csv_and_markdown(
        df_st,
        args.tables_dir / "ablation_sweep_start",
        title=f"Sweep of Intermediate TP Start Layer (tp_starting_index=0..3, tp_exit={args.tp_exiting_index}, prompt={prompt})",
    )
    return df_k, df_st


# ---------------------------------------------------------------------------
# Mode 5: <PST> Position, Count, and Keep/Drop Ablations (Table 3 & Table 14)
# ---------------------------------------------------------------------------

def run_pst_variants(
    model: Any,
    tokenizer: Any,
    pst_token_id: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Ablate <PST> position, count (1,2,3,5), and initial-only / drop-after-TP."""
    datasets = list(STS_TASKS) if args.sweep_datasets == ["all_sts"] else args.sweep_datasets
    prompt = args.sweep_prompt

    variants: List[Tuple[str, str, Dict[str, Any]]] = [
        # (group, label, kwargs)
        ("pst_position", "before_sent (default)", dict(plan="tp", pst_position="before_sent", num_pst=1, pst_mode="standard")),
        ("pst_position", "prompt_start", dict(plan="tp", pst_position="prompt_start", num_pst=1, pst_mode="standard")),
        ("pst_position", "after_sent", dict(plan="tp", pst_position="after_sent", num_pst=1, pst_mode="standard")),
        ("pst_position", "before_means", dict(plan="tp", pst_position="before_means", num_pst=1, pst_mode="standard")),
        ("pst_count", "num_pst=1", dict(plan="tp", pst_position="before_sent", num_pst=1, pst_mode="multi_pst")),
        ("pst_count", "num_pst=2", dict(plan="tp", pst_position="before_sent", num_pst=2, pst_mode="multi_pst")),
        ("pst_count", "num_pst=3", dict(plan="tp", pst_position="before_sent", num_pst=3, pst_mode="multi_pst")),
        ("pst_count", "num_pst=5", dict(plan="tp", pst_position="before_sent", num_pst=5, pst_mode="multi_pst")),
        ("pst_lifecycle", "vanilla (no <PST>)", dict(plan="vanilla", pst_position="before_sent", num_pst=1, pst_mode="standard")),
        ("pst_lifecycle", "initial_only (no intermediate TP)", dict(plan="tp", pst_position="before_sent", num_pst=1, pst_mode="initial_only")),
        ("pst_lifecycle", "drop_after_tp (mask <PST> >= k)", dict(plan="tp", pst_position="before_sent", num_pst=1, pst_mode="drop_after_tp")),
        ("pst_lifecycle", "full_tp (keep <PST>)", dict(plan="tp", pst_position="before_sent", num_pst=1, pst_mode="standard")),
    ]

    rows: List[Dict[str, Any]] = []
    for group, label, kw in variants:
        s_m1, s_m2 = [], []
        for ds in datasets:
            short = STS_SHORT_NAMES.get(ds, ds)
            cos, gold, _, _ = run_or_load_cached(
                model, tokenizer, pst_token_id, ds, prompt, kw["plan"], [-1, -2],
                tp_start=args.tp_starting_index, tp_exit=args.tp_exiting_index,
                pst_position=kw["pst_position"], num_pst=kw["num_pst"], pst_mode=kw["pst_mode"],
                batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
                model_name=args.model_name_or_path, cache_dir=args.cache_dir,
                senteval_data_dir=args.senteval_data, resume=args.resume,
            )
            r1 = spearman_x100(cos[-1], gold)
            r2 = spearman_x100(cos[-2], gold)
            s_m1.append(r1)
            s_m2.append(r2)
            rows.append(
                {
                    "group": group,
                    "variant": label,
                    "prompt": prompt,
                    "dataset": short,
                    "spearman_layer_m1": r1,
                    "spearman_layer_m2": r2,
                }
            )
        rows.append(
            {
                "group": group,
                "variant": label,
                "prompt": prompt,
                "dataset": "Avg.",
                "spearman_layer_m1": float(np.mean(s_m1)),
                "spearman_layer_m2": float(np.mean(s_m2)),
            }
        )

    df = pd.DataFrame(rows)
    write_csv_and_markdown(
        df,
        args.tables_dir / "ablation_pst_variants",
        title=f"<PST> Position, Count, and Lifecycle Ablations (prompt={prompt}, tp=[{args.tp_starting_index},{args.tp_exiting_index}))",
        notes="multi_pst and drop_after_tp are implemented via non-invasive PyTorch forward pre-hooks in analysis/utils.py without editing senllm/.",
    )
    return df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Member D Token Prepending Ablation Study")
    parser.add_argument(
        "--mode",
        choices=["from_existing_only", "sanity_check", "core_2x2", "external_cache", "sweep_k", "pst_variants", "all"],
        default="from_existing_only",
    )
    parser.add_argument("--model_name_or_path", type=str, default=QWEN2_MODEL)
    parser.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--prompts", nargs="+", default=["cot", "prompteol"], choices=["cot", "prompteol", "ke", "metaeol"])
    parser.add_argument("--sweep_prompt", type=str, default="cot", choices=["cot", "prompteol", "ke", "metaeol"])
    parser.add_argument("--sweep_datasets", nargs="+", default=["STSBenchmark", "SICKRelatedness"])
    parser.add_argument("--tp_starting_index", type=int, default=1)
    parser.add_argument("--tp_exiting_index", type=int, default=6)
    parser.add_argument("--m_sweep_depth", type=int, default=11, help="Number of last layers to extract in core_2x2 (11 => layers 18..28)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--senteval_data", type=Path, default=DEFAULT_SENTEVAL_DATA)
    parser.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--tables_dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    set_global_seed(args.seed)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)

    # Always generate the CPU-only External 2x2 table from existing results first
    build_from_existing_only(args.tables_dir)
    if args.mode == "from_existing_only":
        return

    model, tokenizer, pst_token_id = load_backbone_and_tokenizer(
        model_name_or_path=args.model_name_or_path,
        torch_dtype=args.torch_dtype,
        seed=args.seed,
        tp_exit_max=12,
    )

    if args.mode in ("sanity_check", "all"):
        run_sanity_check(model, tokenizer, pst_token_id, args)
    if args.mode in ("core_2x2", "all"):
        run_core_2x2_and_sweep_m(model, tokenizer, pst_token_id, args)
    if args.mode in ("external_cache", "all"):
        run_external_cache(model, tokenizer, pst_token_id, args)
    if args.mode in ("sweep_k", "all"):
        run_sweep_k_and_start(model, tokenizer, pst_token_id, args)
    if args.mode in ("pst_variants", "all"):
        run_pst_variants(model, tokenizer, pst_token_id, args)


if __name__ == "__main__":
    main()
