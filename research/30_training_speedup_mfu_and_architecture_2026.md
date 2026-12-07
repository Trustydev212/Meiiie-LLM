# 30. Bản Thiết Kế Đẩy Nhanh Tốc Độ Huấn Luyện Meiiie `2.5x - 4.5x` (Tối Ưu Phần Cứng, Mã Nguồn, Kiến Trúc & Dữ Liệu)

Ngày ghi nhận: 2026-12-06  
Cơ sở đo đạc thực tế: A100-SXM4-80GB Chặng 6B (`350.99M`, `48L x 768`, `29,033 tok/s` = **`17.7% MFU`**) và G4 Blackwell 96 GB (`sm_120`, `160M` đạt `116,007 tok/s` khi bỏ `--checkpoint-blocks`, xem `L-018`).

---

## 1. Chẩn đoán thực tế: Vì sao `Meiiie-350M-v3` trên A100 mới đạt `17.7% MFU` (`29,033 tok/s`)?

Phép tính trực tiếp: `6 x 317M non-emb x 29,033 tok/s = 55.2 TFLOPS / 312 TFLOPS (A100 BF16 peak) = 17.7% MFU`.
Có **5 nút thắt đo được trực tiếp trong mã nguồn và cấu hình**:

1. **Thân hình siêu sâu siêu hẹp `48L x 768` (tỉ lệ 16:1):** 48 tầng nối tiếp với ma trận nhỏ `768 x 2176` khiến GPU bị **nghẽn băng thông bộ nhớ HBM (memory-bandwidth bound)** và phí hàng nghìn lần gọi kernel thay vì làm no Tensor Core.
2. **Vòng lặp Python trong `BlockAttnRes` (`meiiie/model.py:280-299`, ĐÃ SỬA HÔM NAY):** 95 khối `BlockAttnRes` duyệt tối đa 13 tensor nguồn trong vòng lặp Python (~600+ lượt quét FP32 nhỏ mỗi forward). Đã chuyển thành phép rút gọn vector hóa `torch.stack` + `einsum` 1 nhịp duy nhất (`0.0` lệch toán học).
3. **Ngắt đồ thị `torch.compile` trong `CanonLayer` (`meiiie/model.py:187-200`, ĐÃ SỬA HÔM NAY):** Nhánh `if not has_boundary:` và `if crossed.any():` gọi đồng bộ GPU->CPU và cắt vụn `torch.compile` tại 96 điểm khi bật `respect_doc_boundaries=True`. Đã sửa 100% không rẽ nhánh (branchless masked subtraction, `0.0` lệch toán học).
4. **Ma trận mask tài liệu dày `[B, 1, T, T]` (`model.py:362-368, 568`):** Khi bật `--doc-boundary-mask`, đường FlashAttention `is_causal=True, enable_gqa=True` bị vô hiệu hóa và K/V bị nhân bản 3x qua `expand()`. Giải pháp: chuyển sang PyTorch `FlexAttention` (`create_block_mask`) hoặc FlashAttention `varlen` (`cu_seqlens`).
5. **Chưa khai thác hết sức mạnh của Blackwell 96 GB (`G4`) và các nhân Triton hợp nhất:** Ở `d=768` (`350M`), `L-018` đã chứng minh FP8 chỉ hòa vốn (`+0.25%`) nhưng **chuyển từ A100 sang G4 Blackwell + tắt `--checkpoint-blocks` tăng ngay `+56% đến +80%`** (`~45k-55k tok/s`).

---

## 2. Sáu đòn bẩy tăng tốc huấn luyện theo đúng thứ tự hoàn vốn (Áp dụng ngay cho 7B & `Meiiie-1B v4`)

| Tầng tối ưu | Kỹ thuật cụ thể | Mức tăng tốc dự kiến | Áp dụng khi nào? |
|---|---|---|---|
| **1. Phần cứng & Cấu hình (0 đổi kiến trúc)** | Chạy **Chặng 7B (`2.07B`) trên G4 Blackwell 96 GB**, tắt `--checkpoint-blocks` (dư 97.9 GiB VRAM!), `mb=32..48`, `torch.compile(dynamic=False)` + `BlockAttnRes`/`Canon` vừa tối ưu | **`+60% đến +90%`** (`29k -> ~48k-55k tok/s`) | **NGAY LẬP TỨC** cho Chặng 7B trên G4! |
| **2. Hợp nhất Loss/Norm (`Liger Kernel`)** | Thay `chunked_cross_entropy_and_z_loss` + `RMSNorm` + `SwiGLU` bằng **`LigerFusedLinearCrossEntropyLoss` (Triton)** -> tiết kiệm 10-15 GiB VRAM, bỏ hẳn recomputation, tăng batch | **`+20% đến +35%`** | Chặng 7B & `Meiiie-1B v4` |
| **3. Attention không lãng phí (`FlexAttention` / `varlen`)** | Thay ma trận `[B, 1, T, T]` bằng PyTorch **`FlexAttention` (`create_block_mask`)** -> giữ 100% cách ly `<eos>` mà vẫn chạy nhân FlashAttention GQA gốc không nhân bản K/V | **`+30% đến +50%`** khi bật cách ly tài liệu | `Meiiie-1B v4` |
| **4. Thân hình rộng chuẩn Tensor Core (`28L x 1664`, `ffn=4608`)** | Phá trần HBM của `48L x 768`: giảm gần nửa số tầng nối tiếp, tăng diện tích ma trận lên 4.7x -> đưa MFU từ `17.7%` lên **`45% - 55%`** | **`~2.5x MFU`** | `Meiiie-1B v4` |
| **5. Blackwell `sm_120` Native FP8 (`torchao` / `TE`)** | Ở chiều rộng `d=1664, ffn=4608` (vượt ngưỡng `2048` trong `L-018`), nhân ma trận FP8 trên Blackwell đạt gấp đôi đỉnh FLOPS so với BF16 | **`+40% đến +65%`** trên `1B v4` | `Meiiie-1B v4` trên G4 Blackwell |
| **6. Hiệu suất học trên từng token (Sample Efficiency)** | **`MTP (k=2)`** (2x tín hiệu gradient/token) + **`EngramV2` CPU-offload** (giảm gánh nhớ thuộc lòng) + **`Generative Curriculum Learning`** (DatologyAI, +3-6% cùng lượng token) + **`NorMuon` batched NS** | **Giảm 25% - 40% tổng token cần train** để đạt cùng chất lượng! | `Meiiie-1B v4` & Hậu huấn luyện |

---

## 3. Tổng hợp tác động thực tế
- **Ngay cho Chặng 7B (`Meiiie-350M-v3`, `2.07B` token kim cương):** Chuyển sang G4 Blackwell 96 GB + bản vá `BlockAttnRes`/`Canon` + tắt `--checkpoint-blocks` rút thời gian huấn luyện từ ~20 giờ (A100) xuống còn **`~10 - 12 giờ`**.
- **Cho `Meiiie-1B v4` (`28L x 1664`, `20B` token siêu sạch):** Kết hợp `FlexAttention` + `Liger Kernel` + `Blackwell FP8` + `MTP-2` + `EngramV2` đẩy MFU từ `17.7%` lên **`50% - 60%`** (~`45k - 60k tok/s` cho cả mô hình **1 tỷ tham số** trên 1 card G4 Blackwell 96 GB, tương đương ~`3.5 - 4.5` ngày cho trọn `20B` token — tức gấp **3x - 4x** hiệu suất compute trên mỗi CU so với kiến trúc 48L cũ!).


---

## 4. Nghiên Cứu Mở Rộng Từ NVIDIA Blackwell, Horace He (PyTorch), Apple CCE & Modded-NanoGPT (12/2026)

Sau khi kiểm toán trực tiếp thêm `meiiie/optim.py` và `meiiie/kaggle_train_60m.py` đối chiếu với các đột phá mới nhất của **NVIDIA Blackwell (`sm_120`, Transformer Engine, FlashAttention-4 / CuTeDSL, MXFP8/NVFP4)**, **Modded-NanoGPT 2026 (Polar Express, CUDA Graphs, ReLU²)** và **Apple Cut Cross-Entropy (CCE)**, phát hiện thêm **5 khoảng trống tối ưu cực lớn chưa khai thác**:

### 4.1. Nút thắt ẩn ngay trong `meiiie/optim.py:78-113`: `NorMuon` đang chạy vòng lặp tuần tự `336` ma trận!
- Trên `Meiiie-350M-v3` (`48L x 768`), có `7 x 48 = 336` ma trận 2D. Hiện `NorMuon.step()` gọi `newton_schulz_orthogonalize()` **336 lần nối tiếp trong Python** (= `5,040` lệnh nhân ma trận nhỏ/bước!).
- **Giải pháp chuẩn Modded-NanoGPT 2026:**
  1. **Gom nhóm theo kích thước (Shape-Grouped Batched `bmm`):** 336 ma trận thực chất chỉ thuộc **5-6 hình dáng duy nhất** (`[768,768]`, `[2176,768]`...). Xếp thành tensor `[48, M, N]` và gọi **6 lệnh `torch.bmm` thay cho 336 vòng lặp** -> bước optimizer nhanh gấp **5x - 10x**!
  2. **Nâng cấp hệ số `Polar Express` (2025/2026):** Dùng bộ hệ số đa thức minimax tối ưu riêng cho từng bước thay cho `(a, b, c)` cố định -> rút từ 5 xuống **4 bước (-20% FLOPS)**, ổn định hơn ở BF16 và cho phép dùng LR cao hơn.

### 4.2. Gộp ma trận chiếu `QKV` & `Gate+Up` trong `meiiie/model.py`
- Gộp `q_proj + k_proj + v_proj` thành 1 ma trận `qkv_proj` và `gate_proj + up_proj` thành `gate_up_proj`: cắt số lệnh nhân tuyến tính mỗi tầng từ `7` xuống `4` (**-43% kernel launch**) và tăng gấp đôi chiều rộng ma trận (giúp Tensor Core Blackwell no tải nhanh hơn).

### 4.3. Hệ sinh thái NVIDIA Blackwell (`sm_120`) + `FlashAttention-4` + `CuTeDSL` + `MXFP8 / NVFP4`
- **FlashAttention-4 (FA4, viết bằng CuTeDSL):** Tận dụng **Tensor Memory (TMEM)** và đường ống bất đồng bộ của Blackwell để khắc phục độ lệch phần cứng (Tensor Core tăng 2.25x trong khi softmax/SRAM tăng chậm hơn). Kết hợp `torch.nn.attention.flex_attention` (`BACKEND="FLASH"`) cho tốc độ nhanh gấp `1.2x - 3.2x` và giữ trọn cách ly tài liệu `<eos>`.
- **NVIDIA `MXFP8` (block-scale 32 phần tử) & `NVFP4` (Random Hadamard Transform + Stochastic Rounding):** NVIDIA đã chứng minh pretrain `NVFP4` quy mô 12B x 10T token giữ chất lượng sát BF16. Với `Meiiie-1B v4` (`28L x 1664`, `gate_up` rộng `9,216`), **MXFP8 qua Transformer Engine / `torchao`** mang lại `+50% - 80%` tốc độ an toàn tuyệt đối (còn `NVFP4` có thể A/B thử sau khi `MXFP8` đã ổn định).

### 4.4. Apple `Cut Cross-Entropy (CCE)` / `Liger Kernel` + `torch.compile(mode="max-autotune")` + Xóa `bad.item()` sync mỗi bước
- `chunked_cross_entropy_and_z_loss` (`model.py:32-63`) vẫn tạo bộ đệm `[4096, 32768]` FP32 và tính lại mỗi mảnh trong backward. **CCE / Liger** tính thẳng trên SRAM không tạo ma trận logit ở HBM (**giảm ~95% VRAM đầu ra**, nhanh gấp 2-3x).
- `kaggle_train_60m.py:320` đang nạp batch đồng bộ và `safe_step` gọi `bad.item()` gây treo ống dẫn GPU->CPU mỗi bước (dù BF16 + QK-Norm có `0/10,450` NaN!). Dùng **Async Prefetch Stream** + **Deferred Sync** + `torch.compile(mode="max-autotune")` (kèm CUDA Graphs) ép GPU chạy liền mạch 100%.

### 4.5. Tăng tốc theo thuật toán ("Thời gian chạm mục tiêu Loss", không chỉ tok/s)
1. **Lịch chiều dài chuỗi tăng dần (`Progressive SeqLen: 512 -> 1024 -> 2048`):** 40% đầu học cú pháp và cụm từ ngắn ở `seq=512` nhanh hơn `+20-30%`, rồi mở rộng mượt qua RoPE.
2. **Tăng trưởng chiều sâu bảo toàn hàm cho `Meiiie-1B v4` (`14L x 1664` [500M] -> `28L x 1664` [1B]):** Áp dụng đúng kỹ thuật `Δloss = 0.0` ta đã kiểm chứng ở `L-017`! Chạy 35% token đầu trên thân `14L` (nhanh gấp 2x), rồi nhân đôi lên `28L` -> **cắt ~20-25% tổng CU của cả dự án `1B`!**
3. **Thử nghiệm A/B `ReLU²` (`mlp_type="relu2"`, đã có sẵn trong `model.py:389`!)**: Chỉ dùng 2 ma trận thay vì 3 như SwiGLU + độ thưa kích hoạt ~90%, nhanh hơn ~15-20% mỗi bước (kiểm chứng A/B trên `60M` trước khi chốt cho `1B v4`).

---

## 5. Kết Quả Đo Thực Tế Trên NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`, `torch 2.14.1+cu130`, 06/12/2026)

### 5.1. Đột phá đo trực tiếp từ mã nguồn đã triển khai (`Meiiie-350M-v3`, `48L x 768`, `seq=1024`, `131,072 tok/bước`)
1. **Optimizer `NorMuon` (`434` ma trận 2D trên 48 tầng, `meiiie/optim.py`):**
   - Vòng lặp tuần tự cũ: **`175.61 ms/bước`**.
   - Shape-Grouped Batched `torch.bmm` + `Polar Express` (Amsel et al., 5 bước minimax, `sv_min` tăng từ `0.6819 -> 0.8548`): **`66.31 ms/bước` (`2.65×`)**.
   - Hợp nhất `torch.baddbmm` vào epilogue cuBLAS: **`57.20 ms/bước` (`3.07×` nhanh hơn bản cũ!)**. Toàn bộ `clip_grad + NorMuon + AdamW` giờ chỉ tốn `61.0 ms/bước` (`1.8%` thời gian bước).
2. **Đo SDPA trên Blackwell `sm_120` (`B=32, H=12/4, T=1024, D=64`, `enable_gqa=True`):**
   - `DEFAULT` & `FLASH_ATTENTION`: **`0.202 ms/lượt`** (nhanh nhất, nhanh hơn `CUDNN` `0.246 ms` và `MEMEFF` `0.383 ms`).
3. **Mổ xẻ `torch.profiler` (`T4` regional compile vs `G3` full compile):**
   - Toàn bộ `8,128` lệnh nhân ma trận (`aten::mm`) trên Blackwell chỉ tốn **`835 ms`** (`15.4%` tổng thời gian GPU!).
   - Khi để `BlockAttnRes` chạy ngoài vùng biên dịch (`regional_all`), `FusedRmsNormBackward0` + `aten::mul` của `BlockAttnRes` ngốn tới **`2,273 ms` (`42%` thời gian GPU!)**, giữ tốc độ ở `23,743 tok/s`.
   - Khi chuyển `RMSNorm` + `BlockAttnRes` + `CanonLayer` sang thuần Triton-fusable (liên tục `[B, T, D]`, không `transpose`/`conv1d`, không `FusedRmsNormBackward0`) và bật **`full torch.compile` (`mb=16, ga=8, ce-chunk=16384`, KHÔNG `--checkpoint-blocks`)**:
     - Tốc độ vọt lên **`39,391 tok/s`** (**`+109.8%`** so với eager `18,780 tok/s`, **`+32.3%`** so với A100 `29,784 tok/s`!).
     - VRAM giảm xuống còn **`67.6 GB / 95.0 GB`** (dư `27.4 GB` an toàn, biên dịch 1 lần duy nhất `154.3s`).
     - Chặng 7B (`2.0736B` token kim cương) rút từ ~19.4 giờ (A100) xuống **`~14.6 giờ`** trên G4 Blackwell (đã khóa vào `meiiie/run_g4_stage7b_train_350m.py` và triển khai chạy đón tự động `PID 263986`).
4. **Phát hiện căn chỉnh phần cứng cực quan trọng cho `Meiiie-1B v4` (`meiiie/config.py`):**
   - Preset cũ `meiiie-1b` (`1664 / 16`) có `head_dim = 104` và `meiiie-500m` (`1152 / 16`) có `head_dim = 72` (KHÔNG phải lũy thừa của 2 -> ép FlashAttention/cuDNN đệm lên 128 hoặc rơi về nhánh chậm!).
   - Đã bổ sung preset **`meiiie-1b-v4`** (`991.05M` tham số): **`20L x 2048`**, `n_heads=16, n_kv_heads=4`, **`head_dim=128`**, **`ffn_hidden=5632`** (mọi chiều chia hết cho `256`!), bật sẵn **`fused_projections=True`** (`qkv_proj` + `gate_up_proj` cắt `-43%` lệnh nhân ma trận, kiểm chứng sai số `< 1e-5` qua `pytest`). Kết hợp `10L -> 20L` tăng trưởng chiều sâu bảo toàn hàm + `MXFP8` (TorchAO/TE) + `Liger/CCE` + `Best-Fit Document Packing` sẽ đẩy MFU của `1B v4` lên vùng `45% - 60%`.

### 5.2. Kết Quả Benchmark Trực Tiếp `Meiiie-1B v4` Trên RTX PRO 6000 Blackwell 96 GB (`uni5`, `sm_120`, `seq=2048`, `torch.compile`, `NorMuon + PolarExpress`, 06/12/2026)

| Cấu hình (`seq=2048`, `NO_CKPT`, `torch 2.14.1+cu130`) | Tham số | Micro-Batch | Step (ms) | Tốc độ (`tok/s`) | Hiệu năng (`TFLOPS`) | VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|
| **`C1`: `meiiie-1b` cũ (`28L x 1664, hd=104`, unfused, BF16)** | `913.17M` | `8` | `756.6` | `21,653.7` | `118.6` | `58.73` |
| **`C2`: `meiiie-1b-v4` (`20L x 2048, hd=128`, Fused QKV/MLP, BF16)** | `991.05M` | `8` | `713.1` | `22,976.1` | `136.6` (**+15.2%**) | `51.23` (**-7.50 GB**) |
| **`C4`: `meiiie-1b-v4` + `ReLU²` (BF16)** | `760.36M` | `8` | `599.7` | `27,318.6` | `124.6` | `46.94` |
| **`C5`: `meiiie-1b-v4` + `TorchAO FP8` tensorwise (SwiGLU)** | `991.05M` | `8` | `695.7` | `23,550.4` | `140.0` (**+18.0%**) | `46.17` (**-12.56 GB**) |
| **`C6`: `meiiie-1b-v4` + `ReLU²` + `TorchAO FP8` (`mb=16`)** | `760.36M` | `16` | `1004.0` | **`32,636.4`** | **`148.9` (+25.5%)** | `76.95` |

- **Kết luận Q1/A\*:** Chỉ riêng đổi hình dáng phần cứng (`28L x 1664, hd=104` -> `20L x 2048, hd=128` + `Fused QKV/MLP`) đã giúp mô hình **nhiều hơn +78M tham số (`991M` vs `913M`)** nhưng lại **chạy nhanh hơn `+6.1%` tok/s, tăng `+15.2%` TFLOPS và tiết kiệm `-7.5 GB` VRAM**! Bật thêm `TorchAO FP8` giảm thêm `-5.06 GB` VRAM (`46.17 GB` ở `mb=8`) và nâng lên `mb=16` đẩy hiệu năng chạm **`148.9 TFLOPS` (`32,636 tok/s`)** trên một thẻ Blackwell 96 GB.
