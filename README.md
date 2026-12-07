# Token Prepending — Đồ án NLP (CS221)

Đồ án môn Xử lý Ngôn ngữ Tự nhiên (**CS221**) — Trường Đại học Công nghệ Thông tin, ĐHQG-HCM (**UIT – VNUHCM**): triển khai, tái lập (Reproduction), mở rộng đánh giá (External Evaluation) và phân tích sâu (Ablation, Statistical Significance, Error Analysis) cho bài báo **Token Prepending: A Training-Free Approach for Eliciting Better Sentence Embeddings from LLMs** (Yuchen Fu et al., ACL 2025).

### Thành viên nhóm (UIT – VNUHCM)

| MSSV | Họ và tên |
| --- | --- |
| 24520542 | Lê Minh Hoàng |
| 24520576 | Tạ Quang Học |
| 24520401 | Trần Ngọc Duy |
| 24520133 | Từ Lê Tuấn Anh |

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
- **Visualization & CLI:** `matplotlib`, `pymupdf`, `pyyaml`, `prettytable`, `colorama`, `tqdm`, `filelock`

---

## 2. Cấu trúc Repository

| Thành phần | Vai trò |
| --- | --- |
| [`senllm/`](senllm/) | Triển khai backbone Llama, Qwen2 và Gemma2 với Token Prepending (`pst_token_id` động). |
| [`evaluate.py`](evaluate.py) | Chạy Reproduction trên SentEval (`STS12–16`, `STSBenchmark`, `SICKRelatedness`, `Transfer`). |
| [`config.yaml`](config.yaml) | Cấu hình tham số mẫu cho từng backbone. |
| [`scripts/eval_external.py`](scripts/eval_external.py) | Mã hoá cặp câu, tính Spearman × 100, lưu metadata và hỗ trợ `--matrix` / `--resume` cho External Evaluation. |
| [`scripts/check_datasets.py`](scripts/check_datasets.py) | Kiểm tra schema, nhãn, phân phối điểm, độ dài câu, cặp trùng và overlap với SentEval STS. |
| [`scripts/build_readme_pdf.py`](scripts/build_readme_pdf.py) | Script xuất `README.md` sang bản PDF nộp bài (`docs/README_Token_Prepending.pdf`). |
| [`analysis/`](analysis/) | Suite phân tích: Ablation 2×2, quét `k`/`M`/`start`, Paired Bootstrap 95% CI, Error Analysis, biểu đồ (`analysis/figures/`) và bảng số liệu (`analysis/tables/`). |
| [`notebooks/run_reproduce.ipynb`](notebooks/run_reproduce.ipynb) | Notebook Colab/Kaggle chạy Reproduction 7 bộ STS và đối chiếu Table 2 của paper. |
| [`notebooks/external_evaluation.ipynb`](notebooks/external_evaluation.ipynb) | Notebook Kaggle chạy Dataset Audit và ma trận External Evaluation. |
| [`analysis/kaggle_analysis.ipynb`](analysis/kaggle_analysis.ipynb) | Notebook Kaggle 2×T4 chạy toàn bộ pipeline Ablation, Bootstrap và Error Analysis. |
| [`results/sts_reproduce.txt`](results/sts_reproduce.txt) | Kết quả Reproduction gốc từ `evaluate.py` trên 7 bộ STS (`Qwen2-7B`, `seed=3407`). |
| [`results/external_evaluation/`](results/external_evaluation/) | Minh chứng chạy External Evaluation (`external_full.csv`, `summary_full.json`, `dataset_audit.json`, `evaluation_full.log`). |

---

## 3. Hướng dẫn Cài đặt & Chạy lại (Reproducibility)

### Bước 1: Clone repo và cài đặt môi trường (Colab / Kaggle GPU)
> Không dùng `requirements.txt` gốc trên Python 3.10+ vì pin cứng các bản cũ (`numpy==1.21.6`, `pandas==1.1.5`). Dùng PyTorch CUDA sẵn có của Colab/Kaggle và cài các gói sau:

```bash
git clone https://github.com/lmhoang06/token_prepending.git
cd token_prepending
pip install -q transformers==4.46.3 accelerate prettytable colorama pyyaml scipy scikit-learn tqdm datasets sentencepiece matplotlib filelock
```

### Bước 2: Tải dữ liệu SentEval (cho phần Reproduction & Ablation)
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

# Token Prepending + Early-Exit (0-based [1, 6), output_layer = -2 / L27)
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

### Bước 5: Chạy Ablation Study, Bootstrap & Error Analysis (`analysis/`)
```bash
# Chạy sanity check + 2x2 ablation (cot & prompteol) + bootstrap + error analysis + vẽ biểu đồ
bash analysis/run_all.sh
# Hoặc chạy từng bước riêng lẻ:
python -m analysis.ablation --mode sanity_check --batch_size 16 --seed 3407 --resume
python -m analysis.ablation --mode core_2x2 --prompts cot prompteol --batch_size 16 --seed 3407 --resume
python -m analysis.stats && python -m analysis.error_analysis && python -m analysis.plots
```
Chi tiết thêm xem tại [`analysis/README.md`](analysis/README.md) và [`analysis/kaggle_analysis.ipynb`](analysis/kaggle_analysis.ipynb).

---

## 4. Định dạng Dữ liệu Đầu vào & Đầu ra (Input / Output Format)

### Input Format
1. **Reproduction (SentEval STS):** Thư mục `SentEval/data/downstream/STS/` gồm cặp file cho mỗi task:
   - `STS.input.<task>.txt`: mỗi dòng gồm 2 câu cách nhau bởi Tab (`sentence1\tsentence2`).
   - `STS.gs.<task>.txt`: mỗi dòng gồm 1 số thực (điểm tương đồng ngữ nghĩa chuẩn).
2. **External Evaluation (`scripts/eval_external.py`):** Tải từ HuggingFace (`STS22-en`, `SemRel-eng`, `STS17-en`) gồm 2 cột câu (`sentence1`, `sentence2`) và cột điểm (`score` hoặc `label`).
3. **Prompt chuẩn hoá đầu vào model (`Pretended CoT`):**
   - Vanilla: `After thinking step by step , this sentence : "<sent>" means in one word:"`
   - TP: `After thinking step by step , this sentence : <PST> "<sent>" means in one word:"`

### Output Format
1. **Reproduction ([`results/sts_reproduce.txt`](results/sts_reproduce.txt)):** File text cách nhau bằng dấu cách gồm 11 trường:
   `<model_name> <coeff> <tp_start> <STS12> <STS13> <STS14> <STS15> <STS16> <STS-B> <SICK-R> <Avg.>`
2. **External Evaluation ([`external_full.csv`](results/external_evaluation/external_full.csv)):** CSV gồm thông tin cấu hình, hash kiểm chứng và điểm:
   `run_id, model, model_revision, ..., dataset_name, plan, prompt, output_layer, tp_start, tp_exit, dtype, seed, pst_init, max_length, batch_size, n, sample_sha256, git_commit, code_sha256, runtime, device_map, spearman_x100`.
3. **Ablation & Analysis ([`analysis/tables/`](analysis/tables/)):** Các file `.csv`/`.md` (`ablation_2x2_sts.csv`, `sanity_check.csv`, `stats_significance.csv`, `error_subgroups_*.csv`) và biểu đồ `.png`/`.pdf` trong [`analysis/figures/`](analysis/figures/).

---

## 5. Kết quả thực nghiệm chính (`Qwen/Qwen2-7B`, FP16, `seed=3407`)

### 5.1 Reproduction trên 7 bộ STS (Pretended CoT, so với Table 2 của paper)

| Cấu hình | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | **Avg.** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper Vanilla L27 (`-2`, Table 2) | 61.64 | 78.24 | 70.14 | 74.44 | 76.63 | 76.22 | 73.30 | **72.94** |
| **Nhóm Vanilla L27 (`-2`)** | 61.66 | 78.24 | 70.13 | 74.44 | 76.61 | 76.21 | 73.31 | **72.94** |
| Paper TP L27 (`-2`, Table 2) | 65.02 | 79.50 | 71.64 | 77.94 | 79.15 | 78.47 | 74.05 | **75.11** |
| **Nhóm TP L27 (`-2`, cached)** | 65.07 | 79.55 | 71.66 | 78.00 | 79.15 | 78.48 | 74.10 | **75.14** |
| Nhóm Vanilla L28 (`-1`, `sts_reproduce.txt`) | 62.77 | 78.78 | 68.76 | 76.83 | 77.50 | 74.36 | 72.53 | **73.08** |
| Nhóm TP L27 (`-2`, `sts_reproduce.txt`) | 65.00 | 79.56 | 71.77 | 78.04 | 79.18 | 78.52 | 74.17 | **75.18** |

> Baseline công bằng cùng tầng L27 (`72.94`) khớp tuyệt đối Table 2 của paper; TP L27 (`75.14` / `75.18`) khớp Table 2 (`75.11`) trong sai số `0.03–0.07` điểm (`ΔTP = +2.20`, bootstrap 95% CI > 0 trên 7/7 bộ).

### 5.2 External Evaluation trên 3 dataset ngoài paper (Pretended CoT, Kaggle 2×T4)

| Dataset | Số cặp | Vanilla (-1) | TP (-1) | Vanilla (-2) | TP (-2) | Bootstrap L27 (10k mẫu) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SemRel-eng | 2.600 | 78.66 | 78.77 | 79.26 | 79.69 | `+0.43`, CI `[+0.07, +0.82]`, `p = 0.021` |
| STS17-en | 250 | 80.51 | 81.00 | 82.47 | 83.02 | `+0.55`, CI `[-0.71, +1.95]`, `p = 0.416` |
| STS22-en | 197 | *Đang kiểm chứng* | *Đang kiểm chứng* | *Đang kiểm chứng* | *Đang kiểm chứng* | 43.62% prompt bị cắt 512 token, nhạy tiền xử lý |

> **Lưu ý về `STS22-en`:** Do 171/392 prompt duy nhất (43,62%) vượt 512 token và rất nhạy với tiền xử lý whitespace/`\n\n` trước khi cắt, slide báo cáo chưa đưa số `STS22-en` vào kết luận chính và không tính Macro Average (dữ liệu thô vẫn lưu đầy đủ trong [`results/external_evaluation/external_full.csv`](results/external_evaluation/external_full.csv) và [`analysis/tables/stats_significance.csv`](analysis/tables/stats_significance.csv) để đối chiếu).

### 5.3 Ablation Study & Error Analysis (`analysis/tables/`)
- **2×2 Ablation (`PromptEOL`, `ablation_2x2_sts.csv`):** Vanilla L28 `71.86` → Vanilla L27 `72.74` → TP L28 `73.43` → **TP L27 `74.94`** (`ΔTP L27 = +2.20`).
- **2×2 Ablation (`Pretended CoT`, `ablation_2x2_sts.csv`):** Vanilla L28 `73.07` → Vanilla L27 `72.94` → TP L28 `74.72` → **TP L27 `75.14`** (`ΔTP L27 = +2.20`).
- **Error Analysis (`error_subgroups_{STS-B,SICK-R}.csv`):** Trên `STS-B`, TP cải thiện mạnh ở nhóm phủ định 1 vế (`+13.55`, `n=48`) và trùng từ cao (`+6.77`, `n=474`), nhưng trên `SICK-R` nhóm phủ định 1 vế giảm (`-1.05`, `n=1.004`).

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
