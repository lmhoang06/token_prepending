"""Optional Section 5.9 / Figure 5 analysis: pivot token vs sentence tokens across layers.

Measures layer-by-layer alignment (Spearman correlation of pairwise similarities and
within-sentence cosine similarity) between the pivot token (final prompt token) and
the sentence content tokens for Vanilla vs Token Prepending on STS-B.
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
        QWEN2_MODEL,
        build_prompt_templates,
        clean_sentence,
        cosine_sim_rows,
        load_backbone_and_tokenizer,
        load_dataset_pairs,
        set_global_seed,
        spearman_x100,
        tp_hook_context,
        write_csv_and_markdown,
    )
except ImportError:
    from utils import (  # type: ignore
        DEFAULT_CACHE_DIR,
        DEFAULT_SENTEVAL_DATA,
        DEFAULT_TABLES_DIR,
        QWEN2_MODEL,
        build_prompt_templates,
        clean_sentence,
        cosine_sim_rows,
        load_backbone_and_tokenizer,
        load_dataset_pairs,
        set_global_seed,
        spearman_x100,
        tp_hook_context,
        write_csv_and_markdown,
    )


def _locate_sentence_span(
    tokenizer: Any,
    template: str,
    sentence: str,
    max_length: int,
) -> Tuple[List[int], int, int]:
    """Tokenize prompted sentence and return (input_ids, sent_start_idx, sent_end_idx)."""
    prefix_str, suffix_str = template.split("*sent 0*")
    cleaned = clean_sentence(sentence)
    full_text = f"{prefix_str}{cleaned}{suffix_str}".strip()
    ids = tokenizer.encode(full_text, add_special_tokens=True)
    if len(ids) > max_length:
        ids = ids[:max_length]
    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=True)
    suffix_ids = tokenizer.encode(suffix_str.strip(), add_special_tokens=False)
    start = min(len(prefix_ids), max(0, len(ids) - 2))
    end = max(start + 1, len(ids) - len(suffix_ids))
    return ids, start, end


def extract_pivot_and_sent_embeddings(
    model: Any,
    tokenizer: Any,
    sentences: Sequence[str],
    prompt_method: str,
    plan: str,
    tp_start: int,
    tp_exit: int,
    pst_token_id: int,
    batch_size: int = 8,
    max_length: int = 512,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, float]]:
    """Extract per-layer pivot embeddings, mean sentence-token embeddings, and intra-sentence cosine."""
    import torch
    from tqdm import tqdm

    num_layers = model.config.num_hidden_layers
    template = build_prompt_templates(prompt_method, use_pst=(plan == "tp"))[0]
    items = [_locate_sentence_span(tokenizer, template, s, max_length) for s in sentences]

    device = model.get_input_embeddings().weight.device
    pivot_chunks: Dict[int, List[np.ndarray]] = {l: [] for l in range(1, num_layers + 1)}
    sent_chunks: Dict[int, List[np.ndarray]] = {l: [] for l in range(1, num_layers + 1)}
    intra_cos_sum: Dict[int, float] = {l: 0.0 for l in range(1, num_layers + 1)}
    total_count = 0

    with tp_hook_context(model, plan=plan, tp_start=tp_start, tp_exit=tp_exit, pst_token_id=pst_token_id):
        for i in tqdm(range(0, len(items), batch_size), desc=f"Pivot {plan}"):
            batch = items[i : i + batch_size]
            width = max(len(x[0]) for x in batch)
            input_ids = torch.tensor(
                [[0] * (width - len(x[0])) + x[0] for x in batch],
                dtype=torch.long,
                device=device,
            )
            attn_mask = torch.tensor(
                [[0] * (width - len(x[0])) + [1] * len(x[0]) for x in batch],
                dtype=torch.long,
                device=device,
            )
            positions = (attn_mask.cumsum(dim=-1) - 1).clamp_min_(0)

            with torch.inference_mode():
                hs = model.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=positions,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=False,
                ).hidden_states

                for layer_1b in range(1, num_layers + 1):
                    h = hs[layer_1b].float()  # [B, W, D]
                    piv = h[:, -1, :]  # [B, D]
                    sent_means = []
                    for b_idx, (seq, st, en) in enumerate(batch):
                        pad = width - len(seq)
                        tok_slice = h[b_idx, pad + st : pad + en, :]  # [T, D]
                        sent_means.append(tok_slice.mean(dim=0))
                        # Mean cosine between pivot and each content token
                        cos_toks = torch.nn.functional.cosine_similarity(
                            piv[b_idx : b_idx + 1], tok_slice, dim=-1
                        )
                        intra_cos_sum[layer_1b] += float(cos_toks.mean().item())
                    sent_t = torch.stack(sent_means, dim=0)
                    pivot_chunks[layer_1b].append(piv.cpu().numpy())
                    sent_chunks[layer_1b].append(sent_t.cpu().numpy())
            total_count += len(batch)

    piv_all = {l: np.concatenate(pivot_chunks[l], axis=0) for l in range(1, num_layers + 1)}
    sent_all = {l: np.concatenate(sent_chunks[l], axis=0) for l in range(1, num_layers + 1)}
    intra_mean = {l: intra_cos_sum[l] / max(1, total_count) for l in range(1, num_layers + 1)}
    return piv_all, sent_all, intra_mean


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Optional Section 5.9 / Figure 5 Pivot Token Analysis")
    parser.add_argument("--model_name_or_path", type=str, default=QWEN2_MODEL)
    parser.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--dataset", type=str, default="STSBenchmark")
    parser.add_argument("--prompt", type=str, default="cot")
    parser.add_argument("--tp_starting_index", type=int, default=1)
    parser.add_argument("--tp_exiting_index", type=int, default=6)
    parser.add_argument("--max_pairs", type=int, default=500, help="0 for all pairs; 500 is fast on 2xT4")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--senteval_data", type=Path, default=DEFAULT_SENTEVAL_DATA)
    parser.add_argument("--tables_dir", type=Path, default=DEFAULT_TABLES_DIR)
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    s1, s2, gold_list = load_dataset_pairs(args.dataset, senteval_data_dir=args.senteval_data)
    if args.max_pairs > 0:
        s1, s2, gold_list = s1[: args.max_pairs], s2[: args.max_pairs], gold_list[: args.max_pairs]
    gold = np.asarray(gold_list, dtype=np.float64)

    unique_sents = list(dict.fromkeys([*s1, *s2]))
    sent_to_idx = {s: i for i, s in enumerate(unique_sents)}
    idx1 = np.array([sent_to_idx[s] for s in s1], dtype=np.int64)
    idx2 = np.array([sent_to_idx[s] for s in s2], dtype=np.int64)

    model, tokenizer, pst_token_id = load_backbone_and_tokenizer(
        model_name_or_path=args.model_name_or_path,
        torch_dtype=args.torch_dtype,
        seed=args.seed,
        tp_exit_max=max(12, args.tp_exiting_index + 1),
    )
    num_layers = model.config.num_hidden_layers

    rows: List[Dict[str, Any]] = []
    for plan in ("vanilla", "tp"):
        piv, sent, intra = extract_pivot_and_sent_embeddings(
            model=model,
            tokenizer=tokenizer,
            sentences=unique_sents,
            prompt_method=args.prompt,
            plan=plan,
            tp_start=args.tp_starting_index,
            tp_exit=args.tp_exiting_index,
            pst_token_id=pst_token_id,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        for layer_1b in range(1, num_layers + 1):
            c_piv = cosine_sim_rows(piv[layer_1b][idx1], piv[layer_1b][idx2])
            c_sent = cosine_sim_rows(sent[layer_1b][idx1], sent[layer_1b][idx2])
            rows.append(
                {
                    "dataset": args.dataset,
                    "prompt": args.prompt,
                    "plan": plan,
                    "layer_1based": layer_1b,
                    "output_layer_neg": layer_1b - (num_layers + 1),
                    "spearman_pivot_vs_sent_x100": spearman_x100(c_piv, c_sent),
                    "spearman_pivot_vs_gold_x100": spearman_x100(c_piv, gold),
                    "spearman_sent_vs_gold_x100": spearman_x100(c_sent, gold),
                    "mean_cos_pivot_to_sent_tokens": intra[layer_1b],
                }
            )

    df = pd.DataFrame(rows)
    write_csv_and_markdown(
        df,
        args.tables_dir / "pivot_spearman_by_layer",
        title=f"Section 5.9 / Figure 5 Pivot Token vs Sentence Token Alignment ({args.dataset}, n={len(gold)})",
        notes="spearman_pivot_vs_sent_x100 measures Spearman correlation between pair similarities from the pivot token vs mean sentence tokens.",
        floatfmt=".3f",
    )
    print(f"Saved {args.tables_dir / 'pivot_spearman_by_layer.csv'}", flush=True)


if __name__ == "__main__":
    main()
