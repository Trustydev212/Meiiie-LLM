# Lộ trình Chuyên sâu: Từ Meiiie-350M v3 đến Meiiie-1B v4 Đạt Ngang Tầm Qwen3.5-4B Tiếng Việt (Kèm Hồn Văn & Trào Phúng Thuần Việt)

Ngày lập: 06/12/2026 | Tác giả: Xưởng nghiên cứu Neko Core (Meiiie)  
Mục tiêu Bắc Đẩu: Đưa dòng mô hình thuần Việt tự huấn luyện từ con số 0 **Meiiie** đạt độ thông minh, suy luận nhân quả và nền tảng STEM tiếng Việt ngang tầm **`Qwen3.5-4B`**, đồng thời giữ **bản sắc văn hóa Việt không thể thay thế**: thông minh, tiết chế, duyên ngầm đời thường, châm biếm sắc lạnh kiểu **Nam Cao / Vũ Trọng Phụng**, 0% văn convert và 0% AI slop.

---

## 1. So sánh thẳng thắn: Tại sao Qwen3.5-4B mạnh hơn 350M và cách 1B thu hẹp khoảng cách 4x tham số

Theo định luật nén tri thức Allen-Zhu (~2 bit tri thức bền vững / tham số) và giải phẫu thực nghiệm của xưởng trên `Meiiie-350M-v3`:

| Trục năng lực | `Meiiie-350M-v3` (Chặng 6B/7B) | `Qwen3.5-4B` (Mốc đối chuẩn) | Đòn bẩy để `Meiiie-1B v4` đuổi kịp (chỉ 1/4 tham số) |
|---|---|---|---|
| **Dung lượng kiến thức** | `~87 MB` (~0.7B bit) | `~1 GB` (~8B bit) | **Thuần Việt 100% + Multi-Order Engram offloaded** (Qwen chia tham số cho 29+ ngôn ngữ; Meiiie dồn 100% vào tiếng Việt + STEM + Engram 128k-256k tra cứu sự kiện $O(1)$ không ăn VRAM tính toán). |
| **Chất lượng dữ liệu (Token Density)** | Web sạch phổ thông (`~10B` tok), còn thưa giáo trình STEM giải thích nhân quả (`1/50` câu khoa học ở 6B). | Đa ngôn ngữ + STEM tổng hợp hàng nghìn tỷ token. | **VN-GC-Cascade (chuẩn Stanford Atlantic-CC `arXiv:2612.02061`)** lọc 2 trục (`SCI` + `LIT`) + **OpenStax CC-BY STEM** dịch chuẩn LaTeX + **0% rác SEO/hành chính/convert**. |
| **Tốc độ nạp tri thức (Blackwell MFU)** | `48L x 768` sâu hẹp (`41.8k tok/s` trên 350M). | Rộng & tối ưu phần cứng. | **`20L x 2048, hd=128`, Fused QKV/MLP + TorchAO FP8 (`140.0 - 148.9 TFLOPS` thực đo trên RTX PRO 6000 Blackwell, nhanh hơn +18% đến +25.5% so với `28L x 1664`).** |
| **Khả năng suy luận nhiều bước** | `d=768`, chỉ next-token loss. | Suy luận chuỗi dài + RLVR mạnh. | **`MTP (k=2)`** (ép hidden state nhìn trước 2 bước như DeepSeek/Qwen4) + **`Best-Fit Packing`** (từ `ifm-ai/xllm`, giảm cắt cụt lập luận dài) + **RLVR / Qwen4 Logic-Critic DPO (0% chép văn phong Qwen)**. |
| **Bản sắc & Hồn Việt** | Tự nhiên, ngắn gọn, có duyên nhưng đôi khi mỏng ý. | Giỏi thông tin nhưng nặng giọng dịch AI ("không chỉ... mà còn...", gạch đầu dòng giảng đạo lý). | **Kho văn chương thuần Việt (Nam Cao, Thạch Lam, Vũ Trọng Phụng, Ngô Tất Tố)** + **Châm biếm kinh điển thế giới chuyển ngữ chuẩn Việt (Gogol, Twain, Wilde, Bierce, Swift, Lỗ Tấn, Chekhov, Sōseki)** qua bộ Lint tuyệt đối. |

> **Kết luận thẳng thắn (Give a Damn):** `Meiiie-350M` (Chặng 7B đang chạy trên `g4`) là mốc trưởng thành rất đẹp cho CPU nhẹ (chạy mượt trên Cloudflare 0.5 vCPU), nhưng **về vật lý thông tin không thể gánh trí tuệ ngang 4B**. Để thực sự ngang `Qwen3.5-4B` tiếng Việt, bước nhảy bắt buộc là **`Meiiie-1B v4` (`~1.0B` tham số cốt lõi + Engram mở rộng)** nuôi bằng **`25B - 40B` token kim cương** lọc 2 trục `VN-GC-Cascade` + giáo trình STEM + văn chương trào phúng.

---

## 2. Kiến trúc `Meiiie-1B v4` (Đã đo thực nghiệm trên Blackwell 96 GB)

Dựa trên phép đo thực địa ngày 06/12/2026 trên `uni5` (RTX PRO 6000 Blackwell 96 GB, xem chi tiết tại `research/30_training_speedup_mfu_and_architecture_2026.md` mục 5.2):

1. **Khung chính (`meiiie-1b-v4`):**
   - `20 layers x d_model=2048`, `n_head=16` (`head_dim=128` ăn trọn Tensor Core Blackwell FlashAttention-3 / cuDNN SDPA), GQA `n_kv_head=4` (giảm 4x KV-cache khi chạy web CPU!).
   - **Fused QKV + Fused SwiGLU (`w13`)** + **TorchAO FP8 tensorwise (`Float8LinearConfig`)**: đạt **`140.0 TFLOPS` (`23,550 tok/s`, `46.17 GB` VRAM ở `mb=8`)**, hoặc **`148.9 TFLOPS` (`32,636 tok/s`, `76.95 GB` ở `mb=16`)** nếu chọn biến thể `ReLU²` (`760M` dense).
   - **Bố trí tăng trưởng (Progressive Depth Growth `10L -> 20L`):** Huấn luyện nửa đầu ngân sách ở `10L x 2048` (~`550M`, nhanh gần 2x) rồi nhân đôi bảo toàn hàm lên `20L x 2048` (`991M`, `Δloss = 0.0`) như đã chứng minh ở `research/20_meiiie_350m_growth_and_pocketrl_actgra.md`.
2. **MTP `k=2` (Multi-Token Prediction):**
   - Bật từ đầu hoặc từ mốc 50% pretrain (`loss = L_t1 + 0.3 * L_t2`). Lợi ích kép: (a) tăng khả năng lập kế hoạch câu cú và lập luận nhân quả; (b) mở khóa suy luận suy đoán nội tại (speculative self-drafting) khi deploy sau này.
3. **Multi-Order Engram (Bộ nhớ sự kiện tách khỏi nơ-ron tư duy):**
   - Nâng cấp `EngramLite` lên bảng hash N-gram bậc 2 + bậc 3 (`128k - 256k` slot, CPU-offloaded khi suy luận hoặc đặt ở các tầng thấp) chuyên ghi nhớ thực thể Việt Nam (34 tỉnh thành sau NQ 202/2025/QH15, lịch sử, văn học, danh nhân, thuật ngữ khoa học), giải phóng toàn bộ 20 tầng Transformer cho **tư duy nhân quả, phản biện và sắc thái ngôn từ**.
4. **Best-Fit Document Packing (Học từ `ifm-ai/xllm`):**
   - Thay vì cắt ngang văn bản dài hoặc chèn padding lãng phí, dùng thuật toán đóng gói *Best-Fit Bin Packing* gom các văn bản có cùng độ dài vào block `4096` token với **Block-Diagonal Attention Mask** (0% rò ngữ cảnh giữa 2 tài liệu khác nhau, >98% mật độ token thật).

---

## 3. Pipeline Dữ liệu 3 Tầng: Đãi Kim Cương (VN-GC-Cascade + OpenStax STEM + Trào Phúng Kinh Điển)

### Tầng A: `VN-GC-Cascade` Đa Tiến Trình NVMe (Chuẩn Stanford Marin `Atlantic-CC`, `arXiv:2612.02061`)
Kiểm chứng thực địa ngày 06/12/2026 trên `uni5`:
- **Giáo viên gán nhãn chuẩn vàng:** `Qwen4-35B-A3B-FP8` (`vLLM` + `kv_cache_dtype="nvfp4"` + Full CUDA Graphs + 3-token Dual-Axis Fast-Grade) đạt **`41.16 docs/s`** (`100%` GPU), đã chấm **`80,116` tài liệu** trong 32.4 phút.
- **Bộ phân loại thần kinh Tier-2 (`intfloat/multilingual-e5-small`, `235.4 MB`):**
  - Huấn luyện xong trong **2.9 phút**, đạt **`3,020.4 docs/s`** (nhanh gấp **`73.4x`** Qwen4).
  - Tập kiểm thử giữ riêng `4,000` văn bản: trục `SCI` đạt Precision **`99.24%`** (`>=3.5`), **0/373** lọt rác, Spearman `0.8146`; trục `LIT` đạt Spearman **`0.8378`** (`+0.213` so với TF-IDF), **0/592** lọt rác (`>=3.5`).
- **Kỹ thuật vắt kiệt Blackwell (`meiiie/mine_vn_gc_cascade_billion.py`):**
  - Thay HTTP streaming dễ dính `429` bằng **Bulk Parquet NVMe Prefetch** (`3` shard `FinePDFs` + `30` shard `FineWeb-2`) kết hợp **16 tiến trình CPU đọc row-group song song (0 Python GIL)** + **Length-Sorted Microbatching** + **`torch.compile` BF16** + tự động đẩy shard `.jsonl.zst` lên kho Google Drive 30 TB (`meiiie_gdrive:Meiiie_Data_Vault/meiiie_1b_v4_gold`).

### Tầng B: Tiêm Lõi Khoa Học Nhân Quả (`OpenStax CC-BY-4.0` Chuyển Ngữ Có Lint Toán-Lý-Hóa-Sinh)
- Nguồn mở hợp pháp 100%: `Daniel-P-Gonzalez/CCOpenBooks` và `HuggingFaceTB/openstax_paragraphs` (Vật lý đại học 1-3, Hóa học 2e, Sinh học 2e, Giải phẫu & Sinh lý học 2e — định dạng Markdown + LaTeX nguyên bản).
- Dịch bằng `Qwen4-35B-A3B-FP8` (`nvfp4` + **MTP 3-token speculative decoding**) qua `meiiie/build_satire_and_stem_transcreate_v2.py` (`mode="stem"`).
- **Cổng Lint khoa học cưỡng chế (`audit_vietnamese_satire_and_stem`):** giữ nguyên `>=60%` mọi hằng số/số liệu và khối LaTeX `$...$` từ bản gốc, cấm rò câu tiếng Anh, cấm từ convert và AI slop, chỉ thử sửa tối đa 1 lần rồi loại thẳng nếu trượt.

### Tầng C: Hồn Văn Việt & Trào Phúng Sắc Sảo (Bản Sắc Độc Nhất Của Meiiie)
Tại sao phải học châm biếm từ những bậc thầy lớn? Vì châm biếm hay không phải chửi bới hay làm trò lố, mà là **khả năng nhìn xuyên thấu nghịch lý con người bằng giọng tỉnh khô và tiết chế** (Nam Cao, Vũ Trọng Phụng).
1. **Xương sống thuần Việt (Public Domain >50 năm theo Điều 27 Luật SHTT Việt Nam):** Nam Cao, Thạch Lam, Vũ Trọng Phụng, Ngô Tất Tố, Hồ Biểu Chánh, Khái Hưng, Nhất Linh, thơ cổ Wikisource, ca dao tục ngữ, thành ngữ đời sống Việt Nam.
2. **Kinh điển văn chương & trào phúng thế giới chuyển ngữ "Thuần Việt & Hồn Việt" (`0%` dịch máy):**
   - **Đợt 1 (Đã hoàn tất trên `uni5` — `446/520` đoạn đạt chuẩn `purity=1.0` trong 4 phút):** Anton Chekhov, Fyodor Dostoevsky, Guy de Maupassant, Natsume Sōseki, O. Henry.
   - **Đợt 2 (`meiiie/build_satire_and_stem_transcreate_v2.py`, sẵn sàng nối tự động):** Nikolai Gogol (*Chiếc áo khoác*), Mark Twain (*Sketches New and Old*), Oscar Wilde (*Tội ác của Huân tước Arthur Savile*), Ambrose Bierce (*Từ điển của Quỷ* — bậc thầy châm biếm 1 câu siêu thông minh), Jonathan Swift (*Một đề nghị khiêm tốn*).
   - **Bộ Lint tuyệt đối (`tests/test_satire_stem_linter.py`):** 0 từ convert Hán-Việt, 0 cấu trúc dịch Anh ("một cách + tính từ", "đưa ra một quyết định"), 0 AI slop ("không chỉ... mà còn...", gạch ngang dài `—`, danh sách gạch đầu dòng kiểu ChatGPT), tỷ lệ dấu tiếng Việt `>=17%`, tỷ lệ độ dài trung thực với nguyên tác (`0.42..1.95`).

---

## 4. Hậu huấn luyện: Đạt trí tuệ 4B mà KHÔNG bị nhiễm giọng Qwen

1. **Nguyên tắc vàng 0% chép văn phong Qwen:**
   - Tuyệt đối không dùng câu trả lời chat của Qwen làm mục tiêu SFT để dạy Meiiie cách nói chuyện (nếu làm vậy, Meiiie sẽ biến thành bản sao nhạt nhẽo của Qwen!).
   - Chỉ dùng **`Qwen4-35B-A3B`** làm **Trọng tài Logic & Sự thật (Logic-Critic)** trong DPO / On-Policy Distillation / RLVR:
     - Meiiie tự sinh `K=4..8` câu trả lời theo **đúng giọng thuần Việt / duyên ngầm của chính mình**.
     - **Tầng 1 (Lint tức thì):** Loại bỏ ngay ứng viên bị lặp, sai luật thơ, dính AI slop, dính gạch ngang dài hoặc lan man.
     - **Tầng 2 (Qwen4 Critic):** Chấm điểm **duy nhất 2 trục**: (i) Logic & Nhân quả đúng tuyệt đối không ảo giác; (ii) Giải quyết đúng câu hỏi của người dùng.
     - **Tầng 3 (Blind A/B của chủ dự án):** Chấm mù định kỳ để khóa chặt cái duyên và sự sắc sảo kiểu Việt Nam.
2. **Núm chỉnh giọng điệu chi phí $0 (Activation Steering / Weight-Space Knob):**
   - Tiếp thu đúng bản chất từ thực nghiệm `weight-space programming` (chỉ sửa vector hành vi, không dùng để bơm tri thức): sau khi `Meiiie-1B v4` đã có lõi tri thức & STEM mạnh, có thể rút vector đối chiếu giữa nhóm câu trả lời *tiết chế / trào phúng sắc* và *khô cứng / hàn lâm* để tinh chỉnh sắc thái nhẹ lúc suy luận mà không phải train lại mô hình.

---

## 5. Lịch trình thực thi theo pha (Frugal SOTA trên 2 GPU đang sống)

| Pha | GPU phụ trách | Mục tiêu định lượng | Điều kiện qua cổng (Verify Harness) |
|---|---|---|---|
| **Pha 0 (Đang chạy)** | `g4` | Hoàn tất **Stage 7B (`Meiiie-350M-v3`, `2.07B` tok)** -> Anneal -> SFT v11 + Qwen4 Logic-Critic DPO. | Eval CE `< 2.31`, khoa học nhân quả tăng rõ rệt so với 6B (`>15/50`), 0% AI slop. |
| **Pha 1 (Đang chạy)** | `uni5` | Khai thác **`VN-GC-Cascade` NVMe 16-Worker** gom **`5B - 10B+` token** 2 trục (`Causal Science` + `Literary Soul` + `General Clean`) lên Drive 30 TB. | Tốc độ ổn định `>3B tok/h`, 0 lỗi 429, soi tay ngẫu nhiên 20 mẫu/trục không lọt rác SEO/convert. |
| **Pha 2 (Nối tự động sau Pha 1)** | `uni5` | Chạy `build_satire_and_stem_transcreate_v2.py` (`Qwen4 nvfp4 + MTP`): **600+ đoạn Trào Phúng kinh điển** + **2,500+ mục OpenStax STEM LaTeX** chuẩn Việt. | Pass rate lint `>=85%`, `0%` convert/slop, `>=95%` bảo toàn công thức toán lý hóa. |
| **Pha 3 (Pretrain `Meiiie-1B v4`)** | `g4` / `uni5` (khi chủ dự án duyệt khởi chạy) | Huấn luyện **`Meiiie-1B v4`** (`10L -> 20L x 2048`, Fused, TorchAO FP8, `Best-Fit Packing`, `MTP k=2`, `Multi-Order Engram`) trên `25B - 40B` token kim cương. | MFU `>140 TFLOPS`, loss giảm mượt `skip=0`, vượt `Meiiie-350M` toàn diện từ mốc 10B token. |
| **Pha 4 (SFT + RLVR + Qwen4 Critic DPO)** | `g4` / `uni5` | Căn chỉnh hội thoại ngắn gọn sắc sảo + châm biếm văn minh Việt Nam + kiểm định Blind A/B trực tiếp với `Qwen3.5-4B`. | Đạt ngang hoặc thắng `Qwen3.5-4B` trên bộ chuẩn tiếng Việt (suy luận đời sống, STEM phổ thông-đại học, văn chương & độ duyên). |

---

## 6. Bổ sung nghiên cứu SOTA 12/2026 & Kiểm toán thực địa 3,600 văn bản trên `uni5`

### 6.1. Giải phẫu đối thủ `Qwen3.5-4B` & Bằng chứng `MobileLLM-R1 (950M)` vượt 4B-7B
1. **`Qwen3.5-4B` (Alibaba Cloud, 2026):** Dense hybrid `32L x 2560` kết hợp Gated DeltaNet + Gated Full Attention, chia dung lượng cho **201 ngôn ngữ và phương ngữ** + early-fusion đa phương thức (ảnh/video). Điều này chứng minh về mặt dung lượng thông tin: **phần tham số thực sự dành cho tiếng Việt và văn hóa Việt bên trong `Qwen3.5-4B` nhỏ hơn đáng kể so với `Meiiie-1B v4` thuần Việt 100%**.
2. **Bí quyết vượt cấp từ `MobileLLM-R1 (950M)` & `Qwen3.5-4B` Thinking Mode:** Cả hai đều chứng minh mô hình cỡ `~1B` có thể đánh bại mô hình `4B - 7B` thông thường nhờ 2 đòn bẩy:
   - **Tỷ trọng dữ liệu STEM & suy luận có kiểm chứng mật độ cao** (thay vì dàn trải web rác).
   - **RLVR (Reinforcement Learning with Verifiable Rewards) + chế độ suy nghĩ ngắn có thể bật/tắt (`Thinking Mode`):** Với Meiiie-1B v4, ta tích hợp **chế độ nháp tư duy tiếng Việt ngắn (`<nghi>...</nghi>`)** tự bật cho câu toán/logic/khoa học nhiều bước và **tắt mặc định** khi chat đời thường / làm thơ lục bát để giữ độ duyên gọn gàng. Vì 1B nhẹ hơn 4B gấp 4 lần, chi phí chạy rollout GRPO kiểm chứng bằng trình chấm toán/code/luật thơ xác định trên Blackwell cực rẻ.

### 6.2. Kiểm toán thực địa Cổng Tinh Chế Cứng (`meiiie/refine_vn_1b_v4_gold.py`) trên 3,600 bài thật
Kiểm thử trực tiếp trên 3 shard vừa đãi bằng `VN-GC-Cascade` trên `uni5` (`N = 1,200` bài/kho):
- `causal_science` (`chunk_0004`): giữ **`91.5%` (`1,098/1,200`)**, chuẩn hóa `423` dấu gạch ngang dài, loại sạch `73` AI slop, `12` chính trị phiến diện, `11` OCR/mojibake, `4` dấu vỡ TCVN3, `4` lách từ dấu chấm (`kh.ông`), `3` hành chính, `1` convert.
- `literary_soul` (`chunk_0009`): giữ **`86.9%` (`1,043/1,200`)**, chặn đứng **`90` bài chính trị hải ngoại cũ (`7.5%`)** + **`16` bài NSFW**, `36` AI slop, `12` OCR, `7` dấu vỡ TCVN3, `6` lách từ dấu chấm, `4` convert, `3` SEO.
- `general_clean` (`chunk_0010`): giữ **`87.8%` (`1,053/1,200`)**, chặn **`71` bài chính trị (`5.9%`)**, `62` AI slop, `10` OCR, `7` dấu vỡ TCVN3, `4` convert, `4` SEO, `4` NSFW.
- Đóng gói kế tiếp bằng **`meiiie/best_fit_packing.py`** (Best-Fit Decreasing từ `ifm-ai/xllm`, kiểm thử đạt **`>=98.5%`** mật độ token thật với `cu_seqlens` cách ly 0% rò ngữ cảnh liên tài liệu).

