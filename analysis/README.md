# Member D — Analysis Suite (Token Prepending, ACL 2025)

Thư mục `analysis/` chứa toàn bộ mã nguồn phân tích **Ablation Study**, **Error Analysis**, **Statistical Significance Testing**, **Pivot Token Analysis (tùy chọn)** và **Slide-ready Visualization** của Thành viên D cho backbone chính **`Qwen/Qwen2-7B`** (FP16, `seed=3407`), thống nhất với phần Reproduction (Thành viên B) và External Evaluation (Thành viên C).

> **Nguyên tắc tích hợp:** Không chỉnh sửa bất kỳ file nào trong `senllm/`, `evaluate.py`, hay `scripts/`. Các ablation nâng cao (nhiều `<PST>`, bỏ `<PST>` trước/sau Intermediate TP) được cài đặt bằng PyTorch `register_forward_pre_hook` ngay trong `analysis/utils.py` và đi kèm `sanity_check` đối chiếu trực tiếp với `results/sts_reproduce.txt`.

---

## 1. Quy ước Index quan trọng (tránh lệch với Paper)

### 1.1. Layer scope `tp_starting_index` & `tp_exiting_index` ($k$) vs Paper Section 5.6 / Figure 4c
Trong `senllm/modeling_qwen2.py`, các decoder block được đánh số **0-based** (`0 .. 27` cho 28 layers của `Qwen/Qwen2-7B`). Điều kiện thực hiện Intermediate TP là nửa mở:
```python
tp_starting_index <= index < tp_exiting_index
```
Với cấu hình chuẩn của nhóm (`tp_starting_index = 1`, `tp_exiting_index = 6`):
- `index = 0` (1-based Layer 1): không ghi đè `<PST>`.
- `index = 1, 2, 3, 4, 5` (đầu vào của 1-based **Layers 2..6**, tổng 5 block): ghi đè `<PST>` bằng `hidden_states[:, -1, :].clone()`.
- `index = 6` (1-based **Layer 7**): **dừng** ghi đè (`tp_exiting_index = 6` ở 0-based chính là **Layer 7 ở 1-based**, khớp với Section 5.6 / Figure 4c của paper và tái lập sát Table 2: `75.18` vs `75.11`).

Mọi bảng (`ablation_sweep_k.csv`) và biểu đồ (`fig2_sweep_k_start.png`) đều hiển thị **song song** cả `tp_exit_0based` (tham số code) và `tp_exit_layer_1based = tp_exit_0based + 1`.

### 1.2. Early-Exit layer $M$ (`output_layer`) của `Qwen/Qwen2-7B` (28 layers)
Tuple `hidden_states` có độ dài **`29`** (`num_hidden_layers + 1`):
- `hidden_states[0]`: đầu ra `embed_tokens` (trước Layer 1).
- `hidden_states[1 .. 27]`: đầu ra sau 1-based Layer `1 .. 27` (**trước `Qwen2RMSNorm`**).
- `hidden_states[28]` (`= hidden_states[-1]`): đầu ra sau 1-based Layer `28` (**sau `Qwen2RMSNorm`**).

| Python `output_layer` | 1-based Layer | Ghi chú |
| ---: | ---: | --- |
| `-1` | Layer 28 / 28 | Final layer (đã qua `RMSNorm`) |
| `-2` | Layer 27 / 28 | Penultimate / Early-Exit mặc định (trước `RMSNorm`) |
| `-3` | Layer 26 / 28 | Trước `RMSNorm` |
| `-m` | Layer $(29 - m)$ / 28 | Tổng quát cho 28-layer Qwen2-7B |

---

## 2. Cấu trúc thư mục `analysis/`

| File / Thư mục | Vai trò |
| --- | --- |
| `utils.py` | Tải SentEval STS (7 bộ) & External (3 bộ), đọc `results/`, prompt builders, loader `Qwen2-7B` (2×T4 & 1 GPU), PyTorch hooks không sửa `senllm/`, cache NPZ. |
| `ablation.py` | Sanity check, 2×2 Ablation + phân rã (`Δ_TP`, `Δ_EE`, `Interaction`), quét $M$ (1-pass), quét $k$ (2→11) & `start_layer` (0→3), biến thể `<PST>` (vị trí, số lượng, lifecycle). |
| `error_analysis.py` | Chuẩn hóa lỗi theo percentile-rank (khớp Spearman) & min-max; xuất Top-N cặp cải thiện/tệ nhất; phân nhóm theo độ dài, lexical overlap, phủ định, chênh lệch độ dài, gold bin, và **truncation** (chẩn đoán `STS22-en`). |
| `stats.py` | Paired Bootstrap 95% CI (`B=10,000`) & paired permutation test cho Δ Spearman. |
| `pivot_analysis.py` | *(Tùy chọn)* Tái hiện Section 5.9 / Figure 5 (Spearman & cosine giữa pivot token và sentence tokens theo từng layer). |
| `plots.py` | Xuất toàn bộ biểu đồ slide-ready (PNG 300 dpi + PDF) vào `analysis/figures/`. |
| `run_all.sh` | Script CLI chạy trọn bộ (hỗ trợ `--cpu-only`, `--full-sts-sweep`, `--with-pivot`). |
| `kaggle_analysis.ipynb` | Notebook chạy từng pha trên Kaggle 2×T4, tự đóng gói `member_d_outputs.zip`. |
| `cache/` | *(gitignored)* Cache `.npz` chứa cosine similarity & metadata từng cặp câu. |
| `tables/` | Bảng kết quả `.csv` và `.md`. |
| `figures/` | Biểu đồ `.png` (300 dpi) và `.pdf`. |

---

## 3. Cài đặt & Lệnh chạy

### 3.1. Cài đặt trên Kaggle 2×T4 / Colab
```bash
pip install -q transformers==4.46.3 accelerate prettytable colorama pyyaml scipy scikit-learn tqdm datasets sentencepiece matplotlib filelock
cd SentEval/data/downstream && bash download_dataset.sh && cd ../../..
```

### 3.2. Chạy từng phần (CLI, có `--resume`)
```bash
# 0. CPU-only: xuất bảng 2x2 External từ kết quả sẵn có của Thành viên C
python -m analysis.ablation --mode from_existing_only

# 1. Sanity Check (bắt buộc: đối chiếu với results/sts_reproduce.txt & hook parity)
python -m analysis.ablation --mode sanity_check --batch_size 16 --seed 3407 --resume

# 2. Core 2x2 Ablation + Sweep M (Layer 18..28) cho cot & prompteol trên 7 bộ STS
python -m analysis.ablation --mode core_2x2 --prompts cot prompteol --batch_size 16 --seed 3407 --resume

# 3. Cache per-pair cho 3 bộ External (STS22-en, SemRel-eng, STS17-en)
python -m analysis.ablation --mode external_cache --batch_size 8 --seed 3407 --resume

# 4. Sweep k (2..11), start_layer (0..3), và biến thể <PST> (mặc định STS-B + SICK-R; thêm --sweep_datasets all_sts cho full 7 STS)
python -m analysis.ablation --mode sweep_k --sweep_datasets STSBenchmark SICKRelatedness --batch_size 16 --resume
python -m analysis.ablation --mode pst_variants --sweep_datasets STSBenchmark SICKRelatedness --batch_size 16 --resume

# 5. (Tùy chọn) Section 5.9 / Figure 5
python -m analysis.pivot_analysis --dataset STSBenchmark --max_pairs 500 --batch_size 8 --seed 3407

# 6. Error Analysis, Bootstrap CI & Vẽ toàn bộ hình (chạy trên CPU từ cache)
python -m analysis.error_analysis --prompt cot --vanilla_layer -1 --tp_layer -2 --seed 3407
python -m analysis.stats --prompt cot --n_boot 10000 --seed 3407
python -m analysis.plots
```
Hoặc chạy một lệnh duy nhất: `bash analysis/run_all.sh` (hoặc mở `analysis/kaggle_analysis.ipynb` trên Kaggle 2×T4).

---

## 4. Ước lượng VRAM & Thời gian (Kaggle 2×T4, 2×15 GB)

- **VRAM:** `Qwen/Qwen2-7B` FP16 chia 2×T4 (`layers 0..13` trên GPU 0, `layers 14..27` trên GPU 1) chiếm **~7.5–9.5 GB/GPU**; có auto-split batch khi OOM.
- **Thời gian ước tính:**
  - Pha 1 (`sanity_check` + `core_2x2` + `sweep M`, 7 STS × 2 prompt): **~22–28 phút**
  - Pha 2 (`external_cache`, 3 bộ External): **~6–8 phút**
  - Pha 3 (`sweep_k` + `start_layer` trên `STS-B` & `SICK-R`): **~15–20 phút** *(~65 phút nếu `all_sts`)*
  - Pha 4 (`pst_variants` trên `STS-B` & `SICK-R`): **~12–15 phút**
  - Pha 5 *(tùy chọn)* (`pivot_analysis`, 500 cặp `STS-B`): **~3–4 phút**
  - Pha 6 (`error_analysis` + `stats` + `plots`, CPU): **< 1 phút**

---

## 5. Mô tả các Output Figures & Tables

| File | Nội dung |
| --- | --- |
| `figures/fig1_ablation_2x2.{png,pdf}` | Bar chart 4 cấu hình 2×2 & biểu đồ phân rã `Δ_TP`, `Δ_EE`, `Interaction`. |
| `figures/fig2_sweep_k_start.{png,pdf}` | Đường cong theo `tp_exiting_index` ($k=2\dots11$, kèm nhãn 1-based) & `tp_starting_index` (Figure 4c). |
| `figures/fig3_sweep_exit_layer_M.{png,pdf}` | Đường cong theo Exit Layer $M$ (Layer 18→28, kèm `-11..-1`) cho Vanilla vs TP (Figure 4d). |
| `figures/fig4_delta_by_dataset.{png,pdf}` | Biểu đồ ngang Δ (TP − Vanilla) theo từng dataset kèm 95% Bootstrap CI. |
| `figures/fig5_pst_ablations.{png,pdf}` | Tổng hợp vị trí `<PST>`, số lượng `<PST>`, và lifecycle trước/sau TP (Table 3 & 14). |
| `figures/fig6_error_subgroups_<ds>.{png,pdf}` | Δ Spearman theo các nhóm đặc trưng (độ dài, overlap, phủ định, chênh lệch độ dài, gold, truncation). |
| `figures/fig7_pivot_spearman.{png,pdf}` | *(Tùy chọn)* Tái hiện Figure 5 (Section 5.9). |
| `tables/ablation_*.{csv,md}` | Bảng số liệu ablation, sanity check, phân rã đóng góp. |
| `tables/error_*.{csv,md}` | Top-N cặp cải thiện/tệ nhất kèm câu ví dụ & bảng phân nhóm đặc trưng. |
| `tables/stats_significance.{csv,md}` | Spearman, Δ, 95% Bootstrap CI, `p_value_boot`, `p_value_perm_err`. |

---

## 6. Ghi chú phương pháp luận (cho Slide)
- **Tính tất định (Deterministic):** Token Prepending là phương pháp *training-free*. Nguồn ngẫu nhiên duy nhất là vector khởi tạo cho token `<PST>`, đã được cố định bằng CPU generator (`--seed 3407`). Vì vậy, khoảng tin cậy Bootstrap 95% phản ánh độ bất định do **cỡ mẫu cặp câu** của tập test, không phải phương sai huấn luyện.
- **Lưu ý cỡ mẫu `STS22-en`:** Tập `STS22-en` chỉ có **197 cặp câu** (và 43.62% prompt duy nhất bị truncation ở `max_length=512`), nên khoảng tin cậy 95% trên `STS22-en` sẽ rộng hơn đáng kể so với `STS-B` ($n=1{,}379$), `SemRel-eng` ($n=2{,}600$) hay `SICK-R` ($n=4{,}927$).

---

## 7. Known issues (từ đợt chạy Kaggle 2×T4 đầu tiên)
1. **`pst_variants` chưa xuất bảng trong đợt chạy đầu (`ablation_pst_variants.{csv,md}` & `fig5_pst_ablations`):**
   - Trong lần chạy đầu trên Kaggle 2×T4, 10/12 biến thể đã chạy xong nhưng biến thể `drop_after_tp` bị lỗi device mismatch (`cuda:0` vs `cuda:1` tại `attn_mask.masked_fill(...)` trong `analysis/utils.py`).
   - Lỗi đã được sửa (`attn_mask = attn_mask.to(hs.device).clone()`). Khi chạy lại `python -m analysis.ablation --mode pst_variants --resume` trên Kaggle 2×T4 (nếu còn cache sẽ tái dùng 10/12 biến thể đầu), bảng và `fig5_pst_ablations` sẽ được xuất đầy đủ.
2. **Chênh lệch trên `STS22-en` giữa `analysis/ablation.py --mode external_cache` và `scripts/eval_external.py` (Thành viên C):**
   - `scripts/eval_external.py` (giữ nguyên ký tự xuống dòng `\n\n` thô và cắt prefix chung) cho `STS22-en`: `Vanilla(-1)=44.27 → TP(-2)=40.82` ($\Delta_{\text{total}} = -3.45$).
   - `analysis/ablation.py --mode external_cache` (chuẩn hóa khoảng trắng qua `" ".join(text.split())` trước khi tokenize) cho `STS22-en`: `Vanilla(-1)=46.19 → TP(-2)=56.37` ($\Delta_{\text{total}} = +10.18$, 95% Bootstrap CI rộng `15.5` điểm; `TP vs Vanilla` cùng layer chứa 0). Trong khi đó `SemRel-eng` khớp `0.00` và `STS17-en` khớp `0.01`.
   - Vì `STS22-en` vừa có cỡ mẫu nhỏ ($n=197$) vừa nhạy cảm mạnh với tiền xử lý xuống dòng ở văn bản dài, **kết quả `STS22-en` được đánh dấu là *chưa kết luận (inconclusive)*** trên cả `fig1_ablation_2x2` và `fig4_delta_by_dataset`.
3. **`pivot_analysis.py` (Section 5.9 / Figure 5, tùy chọn) chưa chạy:**
   - Cell Pha 5 trong `kaggle_analysis.ipynb` để `RUN_PIVOT = False` nên chưa có `pivot_spearman_by_layer.{csv,md}` và `fig7_pivot_spearman`. Có thể chạy bổ sung bất cứ lúc nào (~3–4 phút trên 2×T4).

