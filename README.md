# Token Prepending — Đồ án NLP (CS221)

Đồ án triển khai, tái lập (Reproduction) và mở rộng đánh giá (External Evaluation) cho bài báo **Token Prepending: A Training-Free Approach for Eliciting Better Sentence Embeddings from LLMs** (Yuchen Fu et al., ACL 2025).

## 1. Tài nguyên & Tham chiếu (Links & References)

| Tài nguyên | Liên kết |
| --- | --- |
| **Paper (ACL Anthology)** | https://aclanthology.org/2025.acl-long.159/ |
| **Paper (arXiv)** | https://arxiv.org/abs/2412.11556 |
| **GitHub gốc của tác giả** | https://github.com/fuyuchenIfyw/token_prepending |
| **GitHub của nhóm (Fork)** | https://github.com/lmhoang06/token_prepending |
| **Pretrained Model** | [`Qwen/Qwen2-7B`](https://huggingface.co/Qwen/Qwen2-7B) |
| **SentEval Benchmark** | [`princeton-nlp/datasets-for-simcse`](https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse/resolve/main/senteval.tar) |
| **External Dataset 1 (STS22-en)** | [`mteb/sts22-crosslingual-sts`](https://huggingface.co/datasets/mteb/sts22-crosslingual-sts) (`subset=en`, `split=test`, 197 cặp) |
| **External Dataset 2 (SemRel-eng)** | [`SemRel/SemRel2024`](https://huggingface.co/datasets/SemRel/SemRel2024) (`subset=eng`, `split=test`, 2.600 cặp) |
| **External Dataset 3 (STS17-en)** | [`mteb/sts17-crosslingual-sts`](https://huggingface.co/datasets/mteb/sts17-crosslingual-sts) (`subset=en-en`, `split=test`, 250 cặp) |

### Thư viện sử dụng
- **Core DL / LLM:** `torch` (CUDA), `transformers==4.46.3`, `accelerate`, `sentencepiece`
- **Data & Evaluation:** `datasets`, `scipy`, `scikit-learn`, `numpy`, `pandas`
- **CLI / Logging:** `pyyaml`, `prettytable`, `colorama`, `tqdm`

---

## 2. Cấu trúc Repository & Quy trình thực nghiệm

| Thành phần | Vai trò |
| --- | --- |
| [`senllm/`](senllm/) | Triển khai Token Prepending cho Llama, Qwen2, Gemma2 (`pst_token_id` động thay cho ID hardcode). |
| [`evaluate.py`](evaluate.py) | Chạy Reproduction trên SentEval (`STS12–16`, `STSBenchmark`, `SICKRelatedness`, `Transfer`), hỗ trợ `--torch_dtype`, `--seed`, `--results_file`. |
| [`config.yaml`](config.yaml) | Cấu hình tham số mẫu cho từng backbone. |
| [`scripts/eval_external.py`](scripts/eval_external.py) | Wrapper mã hoá câu (`encode_sentences`) và đánh giá Spearman × 100 trên dataset ngoài paper; hỗ trợ `--seed`, auto-split batch khi OOM. |
| [`notebooks/run_reproduce.ipynb`](notebooks/run_reproduce.ipynb) | Notebook Colab/Kaggle chạy Reproduction 7 bộ STS và so sánh với Table 2 của paper. |
| [`results/sts_reproduce.txt`](results/sts_reproduce.txt) | Kết quả Reproduction chính thức trên 7 bộ STS (`Qwen2-7B`, `seed=3407`). |

### Tóm tắt cơ chế & Các chỉnh sửa kỹ thuật từ code gốc
- **Cơ chế:** Chèn `<PST>` trước câu đầu vào (`Initial TP`); từ tầng `tp_starting_index` (`1`) đến `tp_exiting_index - 1` (`5`), ghi đè hidden state tại `<PST>` bằng embedding của token cuối prompt ở tầng trước (`Intermediate TP`). Đọc embedding câu ở token cuối tại `output_layer` (`-1` cho Vanilla, `-2` cho Early-Exit).
- **Chỉnh sửa để chạy tái lập trên Colab/Kaggle (1×T4 / 2×T4):**
  1. Truyền động `pst_token_id` thay cho ID hardcode (`151646` / `32000` / `256000`) và bỏ `first_token_indices` (dead code).
  2. Thêm `--torch_dtype` (`float16`), bỏ qua `lm_head` bằng cách gọi `model.model(..., use_cache=False)` và không thu nhỏ vocab đã pad khi gặp CPU offload.
  3. Ép embedding đầu ra sang `float32` trước khi đưa vào `SentEval` để tránh tràn số `float16` trên `Qwen2-7B`.
  4. Thống nhất khởi tạo `<PST>` bằng CPU Generator (`torch.Generator(device="cpu").manual_seed(seed)`, mặc định `seed=3407`).

---

## 3. Hướng dẫn Cài đặt & Chạy lại (Reproducibility)

### Bước 1: Clone repo và cài đặt môi trường (Colab / Kaggle GPU)
> Không dùng `requirements.txt` gốc trên Python 3.10+ vì pin cứng các bản cũ (`numpy==1.21.6`, `pandas==1.1.5`). Dùng PyTorch CUDA sẵn có của Colab/Kaggle và cài các gói sau:

```bash
git clone https://github.com/lmhoang06/token_prepending.git
cd token_prepending
pip install -q transformers==4.46.3 accelerate prettytable colorama pyyaml scipy scikit-learn tqdm datasets sentencepiece
```

### Bước 2: Tải dữ liệu SentEval (cho phần Reproduction)
```bash
cd SentEval/data/downstream
bash download_dataset.sh
cd ../../..
```

### Bước 3: Chạy Reproduction (7 bộ STS — `Qwen/Qwen2-7B`, FP16, Pretended CoT, `seed=3407`)
```bash
# Baseline Vanilla (output_layer = -1)
python evaluate.py --model_name_or_path Qwen/Qwen2-7B --task_set sts --mode test \
  --prompt_method cot --use_which_plan vanilla --output_layer -1 \
  --torch_dtype float16 --seed 3407 --results_file results/sts_reproduce.txt

# Token Prepending + Early-Exit (k in [1, 6), output_layer = -2)
python evaluate.py --model_name_or_path Qwen/Qwen2-7B --task_set sts --mode test \
  --prompt_method cot --use_which_plan tp --output_layer -2 \
  --tp_starting_index 1 --tp_exiting_index 6 \
  --torch_dtype float16 --seed 3407 --results_file results/sts_reproduce.txt
```
Hoặc chạy trực tiếp notebook [`notebooks/run_reproduce.ipynb`](notebooks/run_reproduce.ipynb) trên Colab/Kaggle.

### Bước 4: Chạy đánh giá trên Dataset ngoài paper
```bash
# Ví dụ chạy SemRel/SemRel2024 (eng) với TP (-2)
python scripts/eval_external.py --model_name_or_path Qwen/Qwen2-7B \
  --dataset SemRel/SemRel2024 --subset eng --split test \
  --sent1_col sentence1 --sent2_col sentence2 --score_col label \
  --plan tp --output_layer -2 --tp_starting_index 1 --tp_exiting_index 6 \
  --prompt_method cot --torch_dtype float16 --seed 3407 \
  --results_file results/external.csv
```
*(Với `mteb/sts22-crosslingual-sts` dùng `--subset en --score_col score`; với `mteb/sts17-crosslingual-sts` dùng `--subset en-en --score_col score`.)*

---

## 4. Định dạng Dữ liệu Đầu vào & Đầu ra (Input / Output Format)

### Input Format
1. **Reproduction (SentEval STS):** Đọc từ `SentEval/data/downstream/STS/` gồm cặp file cho mỗi task:
   - `STS.input.<task>.txt`: mỗi dòng là 2 câu cách nhau bởi ký tự Tab (`sentence1\tsentence2`).
   - `STS.gs.<task>.txt`: mỗi dòng là 1 số thực (điểm tương đồng ngữ nghĩa chuẩn, ví dụ `0.0`–`5.0`).
2. **External Evaluation (`scripts/eval_external.py`):** Nhận HuggingFace dataset ID hoặc file `.csv` cục bộ gồm 3 cột: `sent1_col` (string), `sent2_col` (string), `score_col` (float).
3. **Prompt chuẩn hoá đầu vào model (`cot`):**
   - Vanilla: `After thinking step by step , this sentence : "<sent>" means in one word:"`
   - TP: `After thinking step by step , this sentence : <PST> "<sent>" means in one word:"`

### Output Format
1. **Reproduction ([`results/sts_reproduce.txt`](results/sts_reproduce.txt)):** File text phân tách bằng dấu cách, mỗi dòng gồm 11 trường:
   `<model_name> <coeff> <tp_start> <STS12> <STS13> <STS14> <STS15> <STS16> <STS-B> <SICK-R> <Avg.>`
   (Độ đo: Spearman's rank correlation × 100).
2. **External Evaluation (`--results_file` CSV):** Mỗi lượt chạy ghi thêm 1 dòng gồm:
   `model, dataset, subset, split, plan, prompt, output_layer, tp_start, tp_exit, dtype, n, spearman_x100`.

---

## 5. Kết quả thực nghiệm chính

### Reproduction trên 7 bộ STS (`Qwen/Qwen2-7B`, Pretended CoT, FP16, `seed=3407`)

| Cấu hình | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | **Avg.** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper Vanilla (Table 2) | 61.64 | 78.24 | 70.14 | 74.44 | 76.63 | 76.22 | 73.30 | **72.94** |
| **Reproduce Vanilla** | 62.77 | 78.78 | 68.76 | 76.83 | 77.50 | 74.36 | 72.53 | **73.08** |
| Paper TP (Table 2) | 65.02 | 79.50 | 71.64 | 77.94 | 79.15 | 78.47 | 74.05 | **75.11** |
| **Reproduce TP** | 65.00 | 79.56 | 71.77 | 78.04 | 79.18 | 78.52 | 74.17 | **75.18** |

> Kết quả TP tái lập khớp sát Table 2 của paper (`Avg. = 75.18` so với `75.11`, chênh lệch chỉ `+0.07`). Chi tiết đánh giá mở rộng trên 3 dataset ngoài paper được thực hiện ở nhánh `feature/external-evaluation` (PR #1).

---

## 6. Citation & License

```bibtex
@inproceedings{fu-etal-2025-token,
  title={Token Prepending: A Training-Free Approach for Eliciting Better Sentence Embeddings from LLMs},
  author={Fu, Yuchen and Cheng, Zifeng and Jiang, Zhiwei and Wang, Zhonghui and Yin, Yafeng and Li, Zhengliang and Gu, Qing},
  booktitle={Proceedings of ACL 2025},
  pages={3168--3181},
  year={2025}
}
```
Mã nguồn kế thừa từ [fuyuchenIfyw/token_prepending](https://github.com/fuyuchenIfyw/token_prepending) theo giấy phép [MIT License](LICENSE).
