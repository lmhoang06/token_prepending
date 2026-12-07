"""Shared utilities for Member D Token Prepending analysis.

Provides:
- Exact index conversion helpers for Qwen2-7B (and Llama/Gemma2) TP scope & exit layers.
- Unified loaders for SentEval STS (7 tasks), External datasets (3 tasks), and existing CSV/TXT results.
- Prompt builders supporting all paper prompts + <PST> position/count ablations.
- Model loader + non-invasive PyTorch forward hooks for multi-<PST> and drop-<PST> ablations
  without modifying any file in ``senllm/``.
- Fast multi-layer sentence encoding with deduplication, OOM batch splitting, and NPZ caching.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = ANALYSIS_DIR / "cache"
DEFAULT_TABLES_DIR = ANALYSIS_DIR / "tables"
DEFAULT_FIGURES_DIR = ANALYSIS_DIR / "figures"
DEFAULT_SENTEVAL_DATA = REPO_ROOT / "SentEval" / "data"

QWEN2_MODEL = "Qwen/Qwen2-7B"
QWEN2_REVISION = "453ed1575b739b5b03ce3758b23befdb0967f40e"
PST_TOKEN = "<PST>"

STS_TASKS: Tuple[str, ...] = (
    "STS12",
    "STS13",
    "STS14",
    "STS15",
    "STS16",
    "STSBenchmark",
    "SICKRelatedness",
)
STS_SHORT_NAMES: Dict[str, str] = {
    "STS12": "STS12",
    "STS13": "STS13",
    "STS14": "STS14",
    "STS15": "STS15",
    "STS16": "STS16",
    "STSBenchmark": "STS-B",
    "SICKRelatedness": "SICK-R",
}
EXTERNAL_DATASETS: Tuple[str, ...] = ("STS22-en", "SemRel-eng", "STS17-en")

STS_SUBDATASETS: Dict[str, Tuple[str, ...]] = {
    "STS12": ("MSRpar", "MSRvid", "SMTeuroparl", "surprise.OnWN", "surprise.SMTnews"),
    "STS13": ("FNWN", "headlines", "OnWN"),
    "STS14": ("deft-forum", "deft-news", "headlines", "images", "OnWN", "tweet-news"),
    "STS15": ("answers-forums", "answers-students", "belief", "headlines", "images"),
    "STS16": ("answer-answer", "headlines", "plagiarism", "postediting", "question-question"),
}

# Exact prompt templates matching evaluate.py & scripts/eval_external.py
BASE_PROMPTS: Dict[str, List[str]] = {
    "prompteol": ['This sentence : {pst}"*sent 0*" means in one word:"'],
    "cot": ['After thinking step by step , this sentence : {pst}"*sent 0*" means in one word:"'],
    "ke": [
        "The essence of a sentence is often captured by its main subjects and actions, "
        "while descriptive terms provide additional but less central details. "
        'With this in mind , this sentence : {pst}"*sent 0*" means in one word:"'
    ],
    "metaeol": [
        "In this task, you're presented with a text excerpt. Your task is to categorize the excerpt into a broad category such as 'Education', 'Technology', 'Health', 'Business', 'Environment', 'Politics', or 'Culture'. These categories help in organizing content for better accessibility and targeting. For this task, this sentence : {pst}\"*sent 0*\" should be classified under one general category in one word:\"",
        "In this task, you're given a statement and you need to determine whether it's presenting an 'Opinion' or a 'Fact'. This distinction is vital for information verification, educational purposes, and content analysis. For this task, this sentence : {pst}\"*sent 0*\" discriminates between opinion and fact in one word:\"",
        "In this task, you're given a review from an online platform. Your task is to generate a rating for the product based on the review on a scale of 1-5, where 1 means 'extremely negative' and 5 means 'extremely positive'. For this task, this sentence : {pst}\"*sent 0*\" reflects the sentiment in one word:\"",
        "In this task, you're reading a personal diary entry. Your task is to identify the predominant emotion expressed, such as joy, sadness, anger, fear, or love. For this task, this sentence : {pst}\"*sent 0*\" conveys the emotion in one word:\"",
        "In this task, you're presented with two sentences. Your task is to assess whether the sentences convey the same meaning. Use 'identical', 'similar', 'different', or 'unrelated' to describe the relationship. To enhance the performance of this task, this sentence : {pst}\"*sent 0*\" means in one word:\"",
        "In this task, you're given a sentence and a phrase. Your task is to determine if the phrase can be a contextual synonym within the given sentence. Options include 'yes', 'no', or 'partially'. To enhance the performance of this task, this sentence : {pst}\"*sent 0*\" means in one word:\"",
        "In this task, you're examining a news article. Your task is to extract the most critical fact from the article. For this task, this sentence : {pst}\"*sent 0*\" encapsulates the key fact in one word:\"",
        "In this task, you're reviewing a scientific abstract. Your task is to identify the main entities (e.g., proteins, diseases) and their relations (e.g., causes, treats). For this task, this sentence : {pst}\"*sent 0*\" highlights the primary entity or relation in one word:\"",
    ],
}


def set_global_seed(seed: int = 3407) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Indexing convention helpers (documented in README.md)
# ---------------------------------------------------------------------------

def layer_index_to_1based(output_layer: int, num_hidden_layers: int = 28) -> int:
    """Convert Python hidden_states index (-1..-N or 0..N) to 1-based layer number.

    In HuggingFace/senllm, ``hidden_states`` has length ``num_hidden_layers + 1``:
    - index 0: input embeddings (before Layer 1)
    - index i (1..L-1): output after 1-based Layer i (before final RMSNorm)
    - index L (or -1): output after 1-based Layer L (after final RMSNorm)
    """
    total = num_hidden_layers + 1
    idx = output_layer if output_layer >= 0 else total + output_layer
    if not 0 <= idx < total:
        raise ValueError(f"output_layer={output_layer} out of range for {num_hidden_layers} layers")
    return idx


def layer_1based_to_neg_index(layer_1based: int, num_hidden_layers: int = 28) -> int:
    """Convert 1-based layer number (e.g. 28 -> -1, 27 -> -2) to negative index."""
    if not 0 <= layer_1based <= num_hidden_layers:
        raise ValueError(f"layer_1based={layer_1based} out of range [0, {num_hidden_layers}]")
    return layer_1based - (num_hidden_layers + 1)


def tp_scope_description(tp_start: int, tp_exit: int) -> Dict[str, Any]:
    """Return both 0-based code indices and 1-based paper layer descriptions.

    Code condition in senllm/modeling_*.py: ``tp_start <= index < tp_exit`` (0-based).
    For Qwen2-7B default ``tp_start=1, tp_exit=6``:
    - 0-based decoder blocks receiving TP: [1, 2, 3, 4, 5] (5 blocks)
    - 1-based layers receiving TP: Layers 2..6
    - 1-based exit layer (first layer without TP): Layer 7 (matches paper Section 5.6 / Fig 4c)
    """
    return {
        "tp_start_0based": tp_start,
        "tp_exit_0based": tp_exit,
        "num_tp_layers": max(0, tp_exit - tp_start),
        "tp_first_layer_1based": tp_start + 1,
        "tp_last_layer_1based": tp_exit,
        "tp_exit_layer_1based": tp_exit + 1,
    }


# ---------------------------------------------------------------------------
# Fast exact Spearman correlation (works with or without scipy)
# ---------------------------------------------------------------------------

def rankdata_average(a: np.ndarray) -> np.ndarray:
    """Compute average ranks for 1D array, matching ``scipy.stats.rankdata(a, 'average')``."""
    arr = np.asarray(a, dtype=np.float64)
    n = arr.shape[0]
    sorter = np.argsort(arr, kind="mergesort")
    inv = np.empty(n, dtype=np.intp)
    inv[sorter] = np.arange(n, dtype=np.intp)
    sorted_arr = arr[sorter]
    obs = np.r_[True, sorted_arr[1:] != sorted_arr[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], n]
    return 0.5 * (count[dense] + count[dense - 1] + 1.0)


def spearman_x100(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation * 100 matching scipy.stats.spearmanr."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.size < 2:
        raise ValueError(f"Invalid shapes for Spearman: {xa.shape} vs {ya.shape}")
    try:
        from scipy.stats import spearmanr

        rho = float(spearmanr(xa, ya).correlation)
    except ImportError:
        rx = rankdata_average(xa)
        ry = rankdata_average(ya)
        rx -= rx.mean()
        ry -= ry.mean()
        denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
        rho = float(np.dot(rx, ry) / denom) if denom > 0 else float("nan")
    return rho * 100.0


def cosine_sim_rows(e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity in float64 for numerical stability."""
    a = np.asarray(e1, dtype=np.float64)
    b = np.asarray(e2, dtype=np.float64)
    a = np.nan_to_num(a)
    b = np.nan_to_num(b)
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    denom = norm_a * norm_b
    out = np.zeros(a.shape[0], dtype=np.float64)
    valid = denom > 0
    out[valid] = np.sum(a[valid] * b[valid], axis=1) / denom[valid]
    return np.nan_to_num(out)


# ---------------------------------------------------------------------------
# Prompt construction (supports position & count ablations)
# ---------------------------------------------------------------------------

def clean_sentence(text: str) -> str:
    """Sentence normalization identical to evaluate.py and scripts/eval_external.py."""
    s = " ".join(text.split()) if isinstance(text, str) else str(text)
    if len(s) > 0 and s[-1] not in '.?"\'':
        s += "."
    s = s.replace('"', "'")
    if len(s) > 0 and s[-1] == "?":
        s = s[:-1] + "."
    return s


def build_prompt_templates(
    prompt_method: str,
    use_pst: bool,
    pst_position: str = "before_sent",
    num_pst: int = 1,
) -> List[str]:
    """Build prompt templates with configurable <PST> position and count.

    Positions:
    - ``before_sent`` (paper default): ``... this sentence : <PST> "*sent 0*" means in one word:"``
    - ``prompt_start``: ``<PST> After thinking step by step , this sentence : "*sent 0*" means in one word:"``
    - ``after_sent``: ``... this sentence : "*sent 0*" <PST> means in one word:"``
    - ``before_means``: ``... this sentence : "*sent 0*" means <PST> in one word:"``
    """
    if prompt_method not in BASE_PROMPTS:
        raise ValueError(f"Unknown prompt_method={prompt_method}; choose from {list(BASE_PROMPTS)}")
    if num_pst < 1:
        raise ValueError("num_pst must be >= 1")
    pst_str = (" ".join([PST_TOKEN] * num_pst) + " ") if use_pst else ""

    templates: List[str] = []
    for base in BASE_PROMPTS[prompt_method]:
        if not use_pst or pst_position == "before_sent":
            templates.append(base.replace("{pst}", pst_str))
        else:
            no_pst = base.replace("{pst}", "")
            if pst_position == "prompt_start":
                templates.append(f"{pst_str}{no_pst}")
            elif pst_position == "after_sent":
                templates.append(no_pst.replace('"*sent 0*"', f'"*sent 0*" {pst_str.strip()}'))
            elif pst_position == "before_means":
                if " means " in no_pst:
                    templates.append(no_pst.replace(" means ", f" {pst_str}means ", 1))
                else:
                    templates.append(no_pst.replace(" in one word:", f" {pst_str}in one word:", 1))
            else:
                raise ValueError(
                    f"Unknown pst_position={pst_position}; choose from "
                    "['before_sent', 'prompt_start', 'after_sent', 'before_means']"
                )
    return templates


# ---------------------------------------------------------------------------
# Dataset loading (SentEval STS + External datasets)
# ---------------------------------------------------------------------------

def load_senteval_sts_pairs(
    task: str,
    senteval_data_dir: Path = DEFAULT_SENTEVAL_DATA,
) -> Tuple[List[str], List[str], List[float]]:
    """Load sentence pairs and gold scores matching SentEval/senteval/sts.py exactly."""
    downstream = Path(senteval_data_dir) / "downstream"
    if task in STS_SUBDATASETS:
        fpath = downstream / "STS" / f"{task}-en-test"
        s1_all: List[str] = []
        s2_all: List[str] = []
        gs_all: List[float] = []
        for sub in STS_SUBDATASETS[task]:
            in_file = fpath / f"STS.input.{sub}.txt"
            gs_file = fpath / f"STS.gs.{sub}.txt"
            if not in_file.exists() or not gs_file.exists():
                raise FileNotFoundError(
                    f"Missing SentEval file {in_file}. Run SentEval/data/downstream/download_dataset.sh first."
                )
            lines = in_file.read_text(encoding="utf-8").splitlines()
            raw_scores = gs_file.read_text(encoding="utf-8").splitlines()
            sub_rows: List[Tuple[List[str], List[str], float]] = []
            for line, score_str in zip(lines, raw_scores):
                if score_str.strip() == "":
                    continue
                parts = line.split("\t")
                sub_rows.append((parts[0].split(), parts[1].split(), float(score_str)))
            # Preserve SentEval's exact sort order per subdataset
            sub_rows.sort(key=lambda z: (len(z[0]), len(z[1]), z[2]))
            for w1, w2, sc in sub_rows:
                s1_all.append(" ".join(w1))
                s2_all.append(" ".join(w2))
                gs_all.append(sc)
        return s1_all, s2_all, gs_all

    if task == "STSBenchmark":
        fpath = downstream / "STS" / "STSBenchmark" / "sts-test.csv"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing {fpath}. Run SentEval/data/downstream/download_dataset.sh first.")
        s1_list, s2_list, gs_list = [], [], []
        for line in fpath.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            s1_list.append(" ".join(parts[5].split()))
            s2_list.append(" ".join(parts[6].split()))
            gs_list.append(float(parts[4]))
        return s1_list, s2_list, gs_list

    if task == "SICKRelatedness":
        fpath = downstream / "SICK" / "SICK_test_annotated.txt"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing {fpath}. Run SentEval/data/downstream/download_dataset.sh first.")
        s1_list, s2_list, gs_list = [], [], []
        for idx, line in enumerate(fpath.read_text(encoding="utf-8").splitlines()):
            if idx == 0:
                continue
            parts = line.strip().split("\t")
            s1_list.append(" ".join(parts[1].split()))
            s2_list.append(" ".join(parts[2].split()))
            gs_list.append(float(parts[3]))
        return s1_list, s2_list, gs_list

    raise ValueError(f"Unknown SentEval STS task: {task}")


def load_external_pairs(dataset_name: str) -> Tuple[List[str], List[str], List[float]]:
    """Load pinned external dataset via scripts/check_datasets.py without modifying it."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.check_datasets import load_pairs

    pairs, _info = load_pairs(dataset_name)
    s1 = [p[0] for p in pairs]
    s2 = [p[1] for p in pairs]
    gold = [float(p[2]) for p in pairs]
    return s1, s2, gold


def load_dataset_pairs(
    dataset_name: str,
    senteval_data_dir: Path = DEFAULT_SENTEVAL_DATA,
) -> Tuple[List[str], List[str], List[float]]:
    """Unified loader for any of the 7 SentEval STS or 3 External datasets."""
    alias = {"STS-B": "STSBenchmark", "SICK-R": "SICKRelatedness"}
    canonical = alias.get(dataset_name, dataset_name)
    if canonical in STS_TASKS:
        return load_senteval_sts_pairs(canonical, senteval_data_dir=senteval_data_dir)
    if canonical in EXTERNAL_DATASETS:
        return load_external_pairs(canonical)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


# ---------------------------------------------------------------------------
# Existing team results readers (reuse without re-running)
# ---------------------------------------------------------------------------

def load_reproduce_results(path: Path = REPO_ROOT / "results" / "sts_reproduce.txt") -> pd.DataFrame:
    """Parse results/sts_reproduce.txt produced by Member B."""
    cols = ["model", "coeff", "tp_start", "STS12", "STS13", "STS14", "STS15", "STS16", "STS-B", "SICK-R", "Avg."]
    rows = []
    if not Path(path).exists():
        return pd.DataFrame(columns=cols)
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        parts = line.strip().split()
        if len(parts) != len(cols):
            continue
        row: Dict[str, Any] = {
            "row_idx": idx,
            "model": parts[0],
            "coeff": float(parts[1]),
            "tp_start": int(parts[2]),
        }
        for col, val in zip(cols[3:], parts[3:]):
            row[col] = float(val)
        rows.append(row)
    return pd.DataFrame(rows)


def load_external_results(
    path: Path = REPO_ROOT / "results" / "external_evaluation" / "external_full.csv",
) -> pd.DataFrame:
    """Parse results/external_evaluation/external_full.csv produced by Member C."""
    if not Path(path).exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["output_layer"] = df["output_layer"].astype(int)
    df["spearman_x100"] = df["spearman_x100"].astype(float)
    return df


# ---------------------------------------------------------------------------
# Model loading, <PST> initialization, and non-invasive TP hooks
# ---------------------------------------------------------------------------

def build_device_map(num_hidden_layers: int, tp_exit: int = 6) -> Any:
    """Build GPU device_map compatible with Kaggle 2xT4 or single GPU."""
    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus == 2:
        split = max(num_hidden_layers // 2, tp_exit)
        if split >= num_hidden_layers:
            split = num_hidden_layers - 1
        return {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            **{f"model.layers.{i}": int(i >= split) for i in range(num_hidden_layers)},
            "model.norm": 1,
            "lm_head": 1,
        }
    return "auto"


def load_backbone_and_tokenizer(
    model_name_or_path: str = QWEN2_MODEL,
    torch_dtype: str = "float16",
    seed: int = 3407,
    tp_exit_max: int = 12,
    revision: Optional[str] = None,
) -> Tuple[Any, Any, int]:
    """Load senllm backbone + tokenizer and initialize <PST> identically to evaluate.py."""
    import torch
    from transformers import AutoConfig, AutoTokenizer

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from senllm import Gemma2ForCausalLM, LlamaForCausalLM, Qwen2ForCausalLM

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[torch_dtype]

    if revision is None and model_name_or_path == QWEN2_MODEL:
        revision = QWEN2_REVISION

    kw: Dict[str, Any] = {}
    if revision:
        kw["revision"] = revision

    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True, **kw)
    device_map = build_device_map(config.num_hidden_layers, tp_exit=tp_exit_max)

    lower = model_name_or_path.lower()
    if "qwen2" in lower:
        model_cls = Qwen2ForCausalLM
    elif "llama" in lower:
        model_cls = LlamaForCausalLM
    elif "gemma" in lower:
        model_cls = Gemma2ForCausalLM
    else:
        raise ValueError(f"Unsupported backbone: {model_name_or_path}")

    model = model_cls.from_pretrained(
        model_name_or_path,
        device_map=device_map,
        torch_dtype=dtype,
        output_hidden_states=True,
        trust_remote_code=True,
        **kw,
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **kw)
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"

    if PST_TOKEN not in tokenizer.get_vocab():
        tokenizer.add_tokens([PST_TOKEN])
    pst_token_id = tokenizer.convert_tokens_to_ids(PST_TOKEN)

    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))

    init_pst_embedding(model, pst_token_id, seed=seed)
    return model, tokenizer, pst_token_id


def init_pst_embedding(model: Any, pst_token_id: int, seed: int = 3407) -> None:
    """Initialize <PST> embedding with CPU generator (exact parity with evaluate.py & eval_external.py)."""
    import torch

    embedding_layer = model.get_input_embeddings()
    weight = embedding_layer.weight
    num_dim = weight.shape[1]
    with torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(seed)
        row = torch.randn(num_dim, generator=g, dtype=weight.dtype, device="cpu")
        weight[pst_token_id].copy_(row.to(device=weight.device))
    model.model.pst_token_id = pst_token_id


@contextmanager
def tp_hook_context(
    model: Any,
    plan: str,
    tp_start: int,
    tp_exit: int,
    pst_token_id: int,
    pst_mode: str = "standard",
    batch_pst_mask_ref: Optional[Dict[str, Any]] = None,
):
    """Configure Token Prepending mode without modifying any file in ``senllm/``.

    Modes:
    - ``plan='vanilla'``: standard causal forward without TP.
    - ``plan='tp', pst_mode='standard'``: uses native ``senllm`` TP implementation directly.
    - ``plan='tp', pst_mode='initial_only'``: keeps ``<PST>`` in prompt but disables intermediate TP.
    - ``plan='tp', pst_mode='multi_pst'``: overwrites ALL ``<PST>`` positions in ``[tp_start, tp_exit)``
      via forward pre-hooks (matches native ``senllm`` identically when ``num_pst == 1``).
    - ``plan='tp', pst_mode='drop_after_tp'``: applies intermediate TP in ``[tp_start, tp_exit)``,
      then masks out ``<PST>`` key positions in ``attention_mask`` for all layers ``>= tp_exit``.
    """
    prev_plan = getattr(model.model, "plan", "vanilla")
    prev_start = getattr(model.model, "tp_starting_index", 1)
    prev_exit = getattr(model.model, "tp_exiting_index", 99)
    handles: List[Any] = []

    try:
        if plan == "vanilla" or pst_mode == "initial_only":
            model.model.plan = "vanilla"
            model.model.tp_starting_index = tp_start
            model.model.tp_exiting_index = tp_exit
        elif pst_mode == "standard":
            model.model.plan = "tp"
            model.model.tp_starting_index = tp_start
            model.model.tp_exiting_index = tp_exit
            model.model.pst_token_id = pst_token_id
        elif pst_mode in ("multi_pst", "drop_after_tp"):
            import torch

            if batch_pst_mask_ref is None:
                raise ValueError(f"pst_mode={pst_mode} requires batch_pst_mask_ref dict")
            model.model.plan = "vanilla"
            model.model.tp_starting_index = tp_start
            model.model.tp_exiting_index = tp_exit

            for layer_idx, layer_module in enumerate(model.model.layers):
                if tp_start <= layer_idx < tp_exit:

                    def _make_overwrite_hook():
                        def _pre_hook(module, args, kwargs):
                            pst_mask = batch_pst_mask_ref.get("pst_mask")
                            if pst_mask is None:
                                return args, kwargs
                            hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                            hs = hs.clone()
                            mask = pst_mask.to(hs.device)
                            last_emb = hs[:, -1, :].clone()
                            b_idx, pos_idx = torch.nonzero(mask, as_tuple=True)
                            hs[b_idx, pos_idx, :] = last_emb[b_idx]
                            if len(args) > 0:
                                args = (hs,) + args[1:]
                            else:
                                kwargs = dict(kwargs, hidden_states=hs)
                            return args, kwargs

                        return _pre_hook

                    handles.append(layer_module.register_forward_pre_hook(_make_overwrite_hook(), with_kwargs=True))

                elif pst_mode == "drop_after_tp" and layer_idx >= tp_exit:

                    def _make_mask_hook():
                        def _pre_hook(module, args, kwargs):
                            pst_mask = batch_pst_mask_ref.get("pst_mask")
                            if pst_mask is None:
                                return args, kwargs
                            hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                            attn_mask = kwargs.get("attention_mask")
                            if attn_mask is None and len(args) > 1:
                                attn_mask = args[1]
                            seq_len = hs.shape[1]
                            bsz = hs.shape[0]
                            mask = pst_mask.to(hs.device)  # [B, S]
                            neg_inf = torch.finfo(hs.dtype).min
                            if attn_mask is None:
                                causal = torch.triu(
                                    torch.full((seq_len, seq_len), neg_inf, dtype=hs.dtype, device=hs.device),
                                    diagonal=1,
                                )
                                attn_mask = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
                            else:
                                attn_mask = attn_mask.to(hs.device).clone()
                            # Mask key positions of <PST> so later tokens cannot attend to it,
                            # while keeping self-attention on <PST> diagonal finite to avoid NaN softmax.
                            key_block = mask[:, None, None, :].expand(bsz, 1, seq_len, seq_len)
                            diag = torch.eye(seq_len, dtype=torch.bool, device=hs.device)[None, None, :, :]
                            attn_mask = attn_mask.masked_fill(key_block & (~diag), neg_inf)
                            if "attention_mask" in kwargs or len(args) <= 1:
                                kwargs = dict(kwargs, attention_mask=attn_mask)
                            else:
                                args = args[:1] + (attn_mask,) + args[2:]
                            return args, kwargs

                        return _pre_hook

                    handles.append(layer_module.register_forward_pre_hook(_make_mask_hook(), with_kwargs=True))
        else:
            raise ValueError(f"Unknown pst_mode: {pst_mode}")

        yield
    finally:
        for h in handles:
            h.remove()
        model.model.plan = prev_plan
        model.model.tp_starting_index = prev_start
        model.model.tp_exiting_index = prev_exit


# ---------------------------------------------------------------------------
# Batched multi-layer encoding with OOM recovery & deduplication
# ---------------------------------------------------------------------------

def tokenize_prompted_sentences(
    tokenizer: Any,
    sentences: Sequence[str],
    templates: Sequence[str],
    max_length: Optional[int] = 512,
    pst_token_id: Optional[int] = None,
) -> Tuple[List[List[int]], List[bool]]:
    """Tokenize sentences with prompt templates, preserving full prompt suffix under truncation."""
    all_ids: List[List[int]] = []
    truncated_flags: List[bool] = []
    for raw in sentences:
        cleaned = clean_sentence(raw)
        for tmpl in templates:
            prompted = tmpl.replace("*sent 0*", cleaned).strip()
            ids = tokenizer.encode(prompted, add_special_tokens=True)
            was_trunc = False
            if max_length is not None and len(ids) > max_length:
                was_trunc = True
                # Binary search on cleaned source so prompt suffix + <PST> remain intact
                low, high = 0, len(cleaned)
                best_ids = tokenizer.encode(tmpl.replace("*sent 0*", "").strip(), add_special_tokens=True)
                while low + 1 < high:
                    mid = (low + high) // 2
                    cand = tokenizer.encode(tmpl.replace("*sent 0*", cleaned[:mid]).strip(), add_special_tokens=True)
                    if len(cand) <= max_length:
                        low, best_ids = mid, cand
                    else:
                        high = mid
                ids = best_ids
            all_ids.append(ids)
            truncated_flags.append(was_trunc)
    return all_ids, truncated_flags


def _forward_chunk(
    model: Any,
    sequences: List[List[int]],
    output_layers: Sequence[int],
    device: Any,
    pst_token_id: Optional[int] = None,
    batch_pst_mask_ref: Optional[Dict[str, Any]] = None,
) -> Dict[int, Any]:
    """Run one padded batch through model.model and extract last-token states for all output_layers."""
    import torch

    try:
        with torch.inference_mode():
            width = max(len(s) for s in sequences)
            input_ids = torch.tensor(
                [[0] * (width - len(s)) + s for s in sequences],
                dtype=torch.long,
                device=device,
            )
            attn_mask = torch.tensor(
                [[0] * (width - len(s)) + [1] * len(s) for s in sequences],
                dtype=torch.long,
                device=device,
            )
            positions = (attn_mask.cumsum(dim=-1) - 1).clamp_min_(0)
            if batch_pst_mask_ref is not None and pst_token_id is not None:
                batch_pst_mask_ref["pst_mask"] = (input_ids == pst_token_id)
            hs = model.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=positions,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            ).hidden_states
            return {layer: hs[layer][:, -1, :].float().cpu() for layer in output_layers}
    except torch.cuda.OutOfMemoryError:
        if len(sequences) <= 1:
            raise
        input_ids = attn_mask = positions = hs = None

    torch.cuda.empty_cache()
    mid = len(sequences) // 2
    left = _forward_chunk(model, sequences[:mid], output_layers, device, pst_token_id, batch_pst_mask_ref)
    right = _forward_chunk(model, sequences[mid:], output_layers, device, pst_token_id, batch_pst_mask_ref)
    return {layer: torch.cat((left[layer], right[layer]), dim=0) for layer in output_layers}


def encode_sentence_pairs_multilayer(
    model: Any,
    tokenizer: Any,
    s1: Sequence[str],
    s2: Sequence[str],
    prompt_method: str,
    plan: str,
    output_layers: Sequence[int],
    tp_start: int = 1,
    tp_exit: int = 6,
    pst_token_id: int = 0,
    pst_position: str = "before_sent",
    num_pst: int = 1,
    pst_mode: str = "standard",
    batch_size: int = 16,
    max_length: Optional[int] = 512,
    desc: str = "",
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Encode unique sentences once and return per-pair cosine similarities for every output_layer."""
    import torch
    from tqdm import tqdm

    use_pst = plan == "tp"
    templates = build_prompt_templates(
        prompt_method=prompt_method,
        use_pst=use_pst,
        pst_position=pst_position,
        num_pst=num_pst,
    )
    n_templates = len(templates)

    unique_sents: List[str] = list(dict.fromkeys([*s1, *s2]))
    sent_to_idx = {s: i for i, s in enumerate(unique_sents)}

    sequences, trunc_flags = tokenize_prompted_sentences(
        tokenizer=tokenizer,
        sentences=unique_sents,
        templates=templates,
        max_length=max_length,
        pst_token_id=pst_token_id if use_pst else None,
    )

    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    device = model.get_input_embeddings().weight.device
    chunks: Dict[int, List[Any]] = {layer: [] for layer in output_layers}
    batch_pst_mask_ref: Dict[str, Any] = {"pst_mask": None}

    effective_mode = pst_mode
    if plan == "tp" and num_pst > 1 and pst_mode == "standard":
        effective_mode = "multi_pst"

    with tp_hook_context(
        model=model,
        plan=plan,
        tp_start=tp_start,
        tp_exit=tp_exit,
        pst_token_id=pst_token_id,
        pst_mode=effective_mode,
        batch_pst_mask_ref=batch_pst_mask_ref,
    ):
        for i in tqdm(range(0, len(order), batch_size), desc=desc or f"{plan} ({prompt_method})"):
            batch_seqs = [sequences[idx] for idx in order[i : i + batch_size]]
            out = _forward_chunk(
                model=model,
                sequences=batch_seqs,
                output_layers=output_layers,
                device=device,
                pst_token_id=pst_token_id,
                batch_pst_mask_ref=batch_pst_mask_ref,
            )
            for layer in output_layers:
                chunks[layer].append(out[layer])

    restore = sorted(range(len(order)), key=order.__getitem__)
    idx1 = np.array([sent_to_idx[s] for s in s1], dtype=np.int64)
    idx2 = np.array([sent_to_idx[s] for s in s2], dtype=np.int64)

    cos_by_layer: Dict[int, np.ndarray] = {}
    for layer in output_layers:
        emb = torch.cat(chunks[layer], dim=0)[restore]  # [U * n_templates, D]
        if n_templates > 1:
            emb = emb.view(len(unique_sents), n_templates, -1).mean(dim=1)
        emb_np = emb.numpy()
        cos_by_layer[layer] = cosine_sim_rows(emb_np[idx1], emb_np[idx2])

    # Token length & truncation metadata per pair (using first template)
    tok_lens_unique = np.array([len(sequences[i * n_templates]) for i in range(len(unique_sents))], dtype=np.int32)
    trunc_unique = np.array([trunc_flags[i * n_templates] for i in range(len(unique_sents))], dtype=bool)
    meta = {
        "tok_len_s1": tok_lens_unique[idx1],
        "tok_len_s2": tok_lens_unique[idx2],
        "trunc_s1": trunc_unique[idx1],
        "trunc_s2": trunc_unique[idx2],
        "n_unique": len(unique_sents),
        "n_truncated_unique": int(trunc_unique.sum()),
    }
    return cos_by_layer, meta


# ---------------------------------------------------------------------------
# Caching & Table I/O
# ---------------------------------------------------------------------------

def make_config_hash(config: Dict[str, Any]) -> str:
    """Stable short hash for cache file naming."""
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def save_pair_cache(
    cache_path: Path,
    cos_by_layer: Dict[int, np.ndarray],
    gold: Sequence[float],
    meta: Dict[str, Any],
    config: Dict[str, Any],
) -> None:
    """Save per-pair cosine similarities + metadata to compressed NPZ."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "gold": np.asarray(gold, dtype=np.float64),
        "tok_len_s1": np.asarray(meta["tok_len_s1"], dtype=np.int32),
        "tok_len_s2": np.asarray(meta["tok_len_s2"], dtype=np.int32),
        "trunc_s1": np.asarray(meta["trunc_s1"], dtype=bool),
        "trunc_s2": np.asarray(meta["trunc_s2"], dtype=bool),
        "config_json": np.array(json.dumps(config, sort_keys=True, ensure_ascii=False)),
    }
    for layer, arr in cos_by_layer.items():
        payload[f"layer_{layer}"] = np.asarray(arr, dtype=np.float64)
    np.savez_compressed(cache_path, **payload)


def load_pair_cache(cache_path: Path) -> Tuple[Dict[int, np.ndarray], np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Load per-pair cosine similarities + metadata from NPZ cache."""
    data = np.load(cache_path, allow_pickle=False)
    cos_by_layer: Dict[int, np.ndarray] = {}
    for key in data.files:
        if key.startswith("layer_"):
            layer = int(key.removeprefix("layer_"))
            cos_by_layer[layer] = data[key]
    gold = data["gold"]
    meta = {
        "tok_len_s1": data["tok_len_s1"],
        "tok_len_s2": data["tok_len_s2"],
        "trunc_s1": data["trunc_s1"],
        "trunc_s2": data["trunc_s2"],
    }
    config = json.loads(str(data["config_json"]))
    return cos_by_layer, gold, meta, config


def write_csv_and_markdown(
    df: pd.DataFrame,
    stem_path: Path,
    title: Optional[str] = None,
    notes: Optional[str] = None,
    floatfmt: str = ".2f",
) -> Tuple[Path, Path]:
    """Write a DataFrame to both ``<stem>.csv`` and ``<stem>.md``."""
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem_path.with_suffix(".csv")
    md_path = stem_path.with_suffix(".md")
    df.to_csv(csv_path, index=False, encoding="utf-8")

    lines: List[str] = []
    if title:
        lines.append(f"## {title}\n")
    headers = list(df.columns)
    lines.append("| " + " | ".join(str(h) for h in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in df.iterrows():
        cells = []
        for col in headers:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                if math.isnan(float(val)):
                    cells.append("NaN")
                else:
                    cells.append(format(float(val), floatfmt))
            else:
                text = str(val).replace("|", "\\|").replace("\n", " ")
                cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    if notes:
        lines.append(f"\n> {notes}\n")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path
