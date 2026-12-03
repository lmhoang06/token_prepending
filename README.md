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

## 2. Cấu trúc Repository

| Thành phần | Vai trò |
| --- | --- |
| [`senllm/`](senllm/) | Triển khai backbone Llama, Qwen2 và Gemma2 với Token Prepending (`pst_token_id` động). |
| [`evaluate.py`](evaluate.py) | Chạy Reproduction trên SentEval (`STS12–16`, `STSBenchmark`, `SICKRelatedness`, `Transfer`). |
| [`config.yaml`](config.yaml) | Cấu hình tham số mẫu cho từng backbone. |
| [`scripts/eval_external.py`](scripts/eval_external.py) | Mã hoá cặp câu, tính Spearman × 100, lưu metadata và hỗ trợ `--matrix` / `--resume` cho External Evaluation. |
| [`scripts/check_datasets.py`](scripts/check_datasets.py) | Kiểm tra schema, nhãn, phân phối điểm, độ dài câu, cặp trùng và overlap với SentEval STS. |
| [`notebooks/run_reproduce.ipynb`](notebooks/run_reproduce.ipynb) | Notebook Colab/Kaggle chạy Reproduction 7 bộ STS và đối chiếu với Table 2 của paper. |
| [`notebooks/external_evaluation.ipynb`](notebooks/external_evaluation.ipynb) | Notebook Kaggle chạy Dataset Audit và ma trận External Evaluation (12 cấu hình). |
| [`results/sts_reproduce.txt`](results/sts_reproduce.txt) | Kết quả Reproduction chính thức trên 7 bộ STS (`Qwen2-7B`, `seed=3407`). |
| [`results/external_evaluation/`](results/external_evaluation/) | Bốn tệp minh chứng từ lần chạy full External Evaluation trên Kaggle 2×T4 (`external_full.csv`, `summary_full.json`, `dataset_audit.json`, `evaluation_full.log`). |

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
Hoặc mở [`notebooks/run_reproduce.ipynb`](notebooks/run_reproduce.ipynb) trên Colab/Kaggle.

### Bước 4: Chạy Audit & External Evaluation trên Dataset ngoài paper
```bash
# Kiểm tra schema & overlap của 3 dataset ngoài
python scripts/check_datasets.py --output results/external_evaluation/dataset_audit.json

# Chạy đủ 4 cấu hình (Vanilla/TP × output_layer -1/-2) cho 1 dataset
python scripts/eval_external.py --dataset SemRel/SemRel2024 --matrix --resume \
  --seed 3407 --results_file results/external_evaluation/external_full.csv
```
Hoặc mở [`notebooks/external_evaluation.ipynb`](notebooks/external_evaluation.ipynb) trên Kaggle (GPU T4 × 2).

---

## 4. Định dạng Dữ liệu Đầu vào & Đầu ra (Input / Output Format)

### Input Format
1. **Reproduction (SentEval STS):** Đọc từ `SentEval/data/downstream/STS/` gồm cặp file cho mỗi task:
   - `STS.input.<task>.txt`: mỗi dòng là 2 câu cách nhau bởi Tab (`sentence1\tsentence2`).
   - `STS.gs.<task>.txt`: mỗi dòng là 1 số thực (điểm tương đồng ngữ nghĩa chuẩn).
2. **External Evaluation (`scripts/eval_external.py`):** Tải từ HuggingFace dataset (`STS22-en`, `SemRel-eng`, `STS17-en`) với 2 cột câu (`sentence1`, `sentence2`) và cột điểm (`score` hoặc `label`).
3. **Prompt chuẩn hoá đầu vào model (`Pretended CoT`):**
   - Vanilla: `After thinking step by step , this sentence : "<sent>" means in one word:"`
   - TP: `After thinking step by step , this sentence : <PST> "<sent>" means in one word:"`

### Output Format
1. **Reproduction ([`results/sts_reproduce.txt`](results/sts_reproduce.txt)):** File text phân tách bằng khoảng trắng, mỗi dòng gồm 11 trường:
   `<model_name> <coeff> <tp_start> <STS12> <STS13> <STS14> <STS15> <STS16> <STS-B> <SICK-R> <Avg.>`
2. **External Evaluation ([`external_full.csv`](results/external_evaluation/external_full.csv)):** CSV gồm các trường cấu hình, hash kiểm chứng và kết quả:
   `run_id, model, model_revision, ..., dataset_name, plan, prompt, output_layer, tp_start, tp_exit, dtype, seed, pst_init, max_length, batch_size, n, sample_sha256, git_commit, code_sha256, runtime, device_map, spearman_x100`.

---

## 5. Kết quả thực nghiệm chính (`Qwen/Qwen2-7B`, Pretended CoT, FP16, `seed=3407`)

### 5.1 Reproduction trên 7 bộ STS (so với Table 2 của paper)

| Cấu hình | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | **Avg.** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper Vanilla (Table 2) | 61.64 | 78.24 | 70.14 | 74.44 | 76.63 | 76.22 | 73.30 | **72.94** |
| **Reproduce Vanilla** | 62.77 | 78.78 | 68.76 | 76.83 | 77.50 | 74.36 | 72.53 | **73.08** |
| Paper TP (Table 2) | 65.02 | 79.50 | 71.64 | 77.94 | 79.15 | 78.47 | 74.05 | **75.11** |
| **Reproduce TP** | 65.00 | 79.56 | 71.77 | 78.04 | 79.18 | 78.52 | 74.17 | **75.18** |

> Kết quả TP tái lập khớp sát Table 2 của paper (`Avg. = 75.18` so với `75.11`, chênh lệch chỉ `+0.07`).

### 5.2 External Evaluation trên 3 dataset ngoài paper (3.047 cặp câu, Kaggle 2×T4)

| Dataset | Số cặp | Vanilla (-1) | TP (-1) | Vanilla (-2) | TP (-2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| STS22-en | 197 | 44.27 | 38.14 | 46.56 | 40.82 |
| SemRel-eng | 2.600 | 78.66 | 78.77 | 79.26 | 79.69 |
| STS17-en | 250 | 80.51 | 81.00 | 82.47 | 83.02 |
| **Macro Average** | **3.047** | **67.82** | **65.97** | **69.43** | **67.85** |

- TP cải thiện **4/6** phép so sánh tại cùng output layer (`SemRel-eng`, `STS17-en`) và giảm trên `STS22-en` (nơi 171/392 prompt duy nhất = 43,62% bị truncation ở giới hạn 512 token).
- Embedding ở layer áp chót (`-2`) cao hơn layer cuối (`-1`) trong cả **6/6** phép so sánh tương ứng.
- Lưu ý: Chọn `-2` vẫn chạy forward qua đủ 28 decoder block (chưa đo tốc độ True Early-Exit).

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
