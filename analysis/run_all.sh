#!/usr/bin/env bash
# Member D end-to-end analysis pipeline for Token Prepending (Qwen/Qwen2-7B)
# Usage:
#   bash analysis/run_all.sh                  # Full GPU + CPU pipeline (Kaggle 2xT4)
#   bash analysis/run_all.sh --cpu-only       # CPU-only analysis & plots from existing caches/results
#   bash analysis/run_all.sh --full-sts-sweep # Sweep k & PST variants on all 7 STS tasks (slower)
#   bash analysis/run_all.sh --with-pivot     # Also run optional Section 5.9 / Figure 5 analysis

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2-7B}"
SEED="${SEED:-3407}"
BATCH_SIZE="${BATCH_SIZE:-16}"
CACHE_DIR="${CACHE_DIR:-analysis/cache}"
TABLES_DIR="${TABLES_DIR:-analysis/tables}"
FIGURES_DIR="${FIGURES_DIR:-analysis/figures}"
N_BOOT="${N_BOOT:-10000}"

CPU_ONLY=0
FULL_STS_SWEEP=0
WITH_PIVOT=0

for arg in "$@"; do
  case "$arg" in
    --cpu-only) CPU_ONLY=1 ;;
    --full-sts-sweep) FULL_STS_SWEEP=1 ;;
    --with-pivot) WITH_PIVOT=1 ;;
    *) echo "Unknown flag: $arg"; exit 1 ;;
  esac
done

echo "=== [1/6] Existing results 2x2 decomposition (CPU) ==="
python -m analysis.ablation --mode from_existing_only --tables_dir "$TABLES_DIR"

if [ "$CPU_ONLY" -eq 0 ]; then
  echo "=== [2/6] Sanity check + Core 2x2 + M-layer sweep (GPU) ==="
  python -m analysis.ablation \
    --mode sanity_check \
    --model_name_or_path "$MODEL" \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED" \
    --cache_dir "$CACHE_DIR" \
    --tables_dir "$TABLES_DIR" \
    --resume

  python -m analysis.ablation \
    --mode core_2x2 \
    --model_name_or_path "$MODEL" \
    --prompts cot prompteol \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED" \
    --cache_dir "$CACHE_DIR" \
    --tables_dir "$TABLES_DIR" \
    --resume

  echo "=== [3/6] External datasets per-pair cache (GPU) ==="
  python -m analysis.ablation \
    --mode external_cache \
    --model_name_or_path "$MODEL" \
    --batch_size 8 \
    --seed "$SEED" \
    --cache_dir "$CACHE_DIR" \
    --tables_dir "$TABLES_DIR" \
    --resume

  SWEEP_DS="STSBenchmark SICKRelatedness"
  if [ "$FULL_STS_SWEEP" -eq 1 ]; then
    SWEEP_DS="all_sts"
  fi

  echo "=== [4/6] Sweep k (2..11), start_layer (0..3), and <PST> variants (GPU) ==="
  python -m analysis.ablation \
    --mode sweep_k \
    --model_name_or_path "$MODEL" \
    --sweep_datasets $SWEEP_DS \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED" \
    --cache_dir "$CACHE_DIR" \
    --tables_dir "$TABLES_DIR" \
    --resume

  python -m analysis.ablation \
    --mode pst_variants \
    --model_name_or_path "$MODEL" \
    --sweep_datasets $SWEEP_DS \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED" \
    --cache_dir "$CACHE_DIR" \
    --tables_dir "$TABLES_DIR" \
    --resume

  if [ "$WITH_PIVOT" -eq 1 ]; then
    echo "=== [Optional] Section 5.9 / Figure 5 Pivot Token Analysis (GPU) ==="
    python -m analysis.pivot_analysis \
      --model_name_or_path "$MODEL" \
      --dataset STSBenchmark \
      --max_pairs 500 \
      --batch_size 8 \
      --seed "$SEED" \
      --tables_dir "$TABLES_DIR"
  fi
fi

echo "=== [5/6] Error Analysis & Paired Bootstrap Significance Tests (CPU) ==="
python -m analysis.error_analysis \
  --model_name_or_path "$MODEL" \
  --prompt cot \
  --vanilla_layer -1 \
  --tp_layer -2 \
  --seed "$SEED" \
  --cache_dir "$CACHE_DIR" \
  --tables_dir "$TABLES_DIR"

python -m analysis.stats \
  --model_name_or_path "$MODEL" \
  --prompt cot \
  --n_boot "$N_BOOT" \
  --seed "$SEED" \
  --cache_dir "$CACHE_DIR" \
  --tables_dir "$TABLES_DIR"

echo "=== [6/6] Slide-ready Figures (CPU) ==="
python -m analysis.plots --tables_dir "$TABLES_DIR" --figures_dir "$FIGURES_DIR"

echo "Done! Tables in $TABLES_DIR, Figures in $FIGURES_DIR."
