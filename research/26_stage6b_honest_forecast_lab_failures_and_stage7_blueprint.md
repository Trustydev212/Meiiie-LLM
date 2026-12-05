# Research Note 26: Dự Đoán Thực Tế Chặng 6B, Bài Học Thất Bại Từ Các Lab Lớn & Chiến Lược Nuôi Meiiie Giai Đoạn 7 (2025–2026 SOTA)

- **Ngày lập:** 2026-12-05
- **Bối cảnh:** Meiiie-350M-v3 (`350.99M` params, `48L × 768 + Engram-65,536`, `VN-BPE-32768-v2`) đang chạy Chặng 6B trên A100-80GB (`3.96B → 5.46B` token bằng `+1.50B` `VN-Edu` + `SFT v9` + `Dr.GRPO chat_luc_bat`).

---

## 1. Dự đoán thực tế (không tô hồng) cho Chặng 6B

Baseline đã đo thật ở Chặng 6A (`3.96B` token + `SFT v8.2`) trên 100 câu `Benchmark v3`:
- **Khoa học nhân quả (`CAUSAL_SCIENCE_50`):** `3/50 (6.0%)` (giậm chân từ `4/50` dù đã nạp +2B token web/PDF thô).
- **Đa lượt đáp ngắn (`SHORT_ACK_MULTITURN_30`):** `10/30 (33.3%)` (tăng 5× từ `2/30`, lỗi lặp giảm `28 → 16`).
- **Thơ Lục Bát chat 4 câu (`STRICT_LUC_BAT_20`):** `0/20 (0.0%)`.
- **Lỗi thực địa mới bắt được trên Cloudflare Container (`2026-12-05 16:39`):** Hỏi `"Chào bạn, bạn tên là gì?"` → trả lời `"Chào bạn, mình là Khánh Vân."` (trôi danh tính do nhân vật truyện/hội thoại đè mẫu danh tính Meiiie).

### Khoảng dự đoán thực tế sau Chặng 6B (`5.46B` + `SFT v9` + `Dr.GRPO`):
1. **`SHORT_ACK_MULTITURN_30`:** **`15/30 – 21/30` (`50% – 70%`)**
   - *Cơ sở:* `SFT v9` bổ sung trực tiếp `587` chuỗi hội thoại đa lượt chuyển chủ đề gắt (`con gà → con mèo → Đà Lạt`) + cắt `634` dòng lý thuyết viết văn. Lỗi dính ngữ cảnh và lỗi Telex/trêu (`gáy đi`, `vveef`) sẽ cải thiện rõ nhất.
2. **`STRICT_LUC_BAT_20`:** **`4/20 – 10/20` (`20% – 50%`)** (rủi ro biên dưới `1-3/20` nếu tỷ lệ `pass@6` ban đầu của `SFT v9` quá gần 0% khiến `Dr.GRPO` bị `zero-advantage skip`).
3. **`CAUSAL_SCIENCE_50`:** **`5/50 – 11/50` (`10% – 22%`)** — **KHÔNG thể vọt lên 50%+ chỉ bằng +1.5B token web thụ động.**
   - *Cơ sở:* Theo định lý **Physics of Language Models Part 3.1 & 3.3 (Allen-Zhu & Li, Meta FAIR)**, 350M tham số có dung lượng vật lý ~700 triệu bit (~`2 bits/param`, đủ chứa toàn bộ Wikipedia Việt + SGK), nhưng **đọc thụ động văn bản gốc không tự chuyển hóa thành khả năng trích xuất QA** nếu thiếu *Knowledge Augmentation* (viết lại kiến thức dưới nhiều góc nhìn ngay trong Pretraining/Mid-training). Đồng thời các mô hình nhỏ hàng đầu cùng tầm (`Gemma 3 270M`: 6T token; `SmolLM2 360M`: 4T token; `MobileLLM-R1`: 2T–4.2T token + distillation) đều dùng nhiều hơn Meiiie 400×–1.100× số token hoặc dùng On-Policy Distillation.

---

## 2. Mổ xẻ 4 nút thắt gốc hiện tại của Meiiie

1. **Passive Web Reading Bottleneck (~60% nguyên nhân "chưa thông minh"):**
   - Dữ liệu web/PDF dù lọc sạch (`VN-Edu` loại 1,21 triệu bài loãng) vẫn ở dạng văn xuôi tường thuật 1 chiều. Khi người dùng hỏi *"Tại sao..."* hoặc *"Mô tả con gà"*, mô hình không có đủ đường liên kết nhân quả đa góc nhìn để truy xuất.
2. **Hiệu năng phần cứng của hình học `48L × 768` (~20% nút thắt compute & tốc độ):**
   - Đo sống trên A100-80GB: `30.480 tok/s` (`4.30s/step`, VRAM `67.8/81.9 GB`).
   - Đo sống trên Cloudflare Containers (`0.5 vCPU` BF16): `2.1 – 2.3 tok/s`.
   - 48 tầng sâu tuần tự tạo overhead rất cao cho cả backward pass lẫn CPU KV-cache decode. Giữ nguyên trọng số v3 để khai thác hết vốn 5.46B token, nhưng sang v4 cần xem xét kiến trúc cân đối hơn (`24–32L`) hoặc **Hybrid Gated DeltaNet + Full Attention 80:20** kiểu **Olmicro (Ai2, 2026)**.
3. **SFT Drift & Identity Bleed (~15% lỗi hành vi):**
   - Chạy `1.400` bước SFT không có **Pretrain Replay (15–20%)** dễ gây quên cục bộ và trôi danh tính (như câu trả lời `"mình là Khánh Vân"` vừa bắt sống trên production).
4. **Hiệu suất thông tin thấp của Hard-Label CE (~5% đến đòn bẩy 10×):**
   - Học 1 nhãn cứng (hard token) chỉ truyền 1 bit tín hiệu mỗi vị trí; ở ngân sách ~1.900 CU còn lại, **On-Policy Distillation (OPD)** từ một Teacher mở tiếng Việt mạnh (như `Qwen3-8B` / `Gemma-3-12B`) truyền tín hiệu dày gấp 10–30× trên đúng quỹ đạo Meiiie hay sai.

---

## 3. 5 Bài học thất bại đắt giá từ các Lab & Tổ chức lớn (2024–2026)

| Nguồn / Nghiên cứu | Thất bại / Bệnh lý | Bài học áp dụng bắt buộc cho Meiiie |
|---|---|---|
| **Microsoft Phi-1/2 ("Glass Jaw")** | Quá nặng dữ liệu tổng hợp kiểu SGK bóng bẩy → điểm benchmark đẹp nhưng gặp tiếng lóng, lỗi gõ, hội thoại đời thực là vỡ vụn. | Không bao giờ dùng 100% synthetic. Giữ tỷ lệ vàng **~70% tiếng Việt tự nhiên thật + ~30% kiến thức viết lại (rephrased)**. |
| **Model Collapse (Shumailov et al., Nature 2024–2025)** | Tự sinh dữ liệu đệ quy không kiểm soát → xóa sổ đuôi phân phối (từ ngữ vùng miền, thành ngữ), sinh văn mẫu AI slop giống hệt nhau. | Không tự chấm / tự sinh dữ liệu cho chính mình ở cỡ 350M. Mọi dữ liệu viết lại phải **bám nguồn văn bản Việt thật** + lọc `0 AI slop`. |
| **Data Repetition Cliff (Muennighoff et al.)** | Lặp nguyên văn tập dữ liệu >4 epoch làm thuộc vẹt, tụt khả năng suy luận. | Không lặp nguyên văn Wikipedia Việt 10 lần. Dùng **Multi-View Rephrasing** (1 lần gốc + 3–4 góc nhìn Active Reading khác nhau). |
| **Meta OPT-175B Postmortem** | Loss spike, dữ liệu bẩn âm thầm, thiếu checkpoint/eval sớm gây lãng phí lớn GPU-hours. | Giữ kỷ luật `eval_ce` mỗi 750 bước, backup Kaggle mỗi 1.000 bước, `Benchmark v3` 100 câu bắt buộc sau mỗi thay đổi. |
| **SFT Memorizes & Catastrophic Forgetting** | SFT tạo "hố hút phong cách", xóa trí nhớ nền và làm trôi danh tính. | Trộn **15–20% VN-Edu Replay** trong SFT + khóa chặt **Identity Anchor** (`Meiiie`, team Neko Core) + chuyển dần sang **OPD** thay vì nhồi thêm SFT tĩnh. |

---

## 4. Lộ trình Chặng 7 ("Con Nhà Nghèo Vượt Khổ" · Tối ưu ~1.900 CU còn lại)

### Chặng 7A · `VN-ActiveReading / VN-FinePhrase` Mid-Training (~2.0B token, hiệu quả tương đương 10B+ web thô)
- Lấy **toàn bộ Wikipedia Việt (~250M tok) + SGK/khoa học/FinePDFs mật độ cao** làm nguồn neo thật (0 bịa).
- Dùng một mô hình mở cỡ trung (`Qwen2.5-7B` / `Qwen3-8B` chạy batch `vLLM` trên A100-80GB ~30–40 CU) chuyển thể theo 4 khuôn **Active Reading (Meta FAIR 2025)** + **FinePhrase (2025–2026)**:
  1. **Giải thích nhân quả ("Vì sao / Cơ chế nào?")** — đánh thẳng vào `Causal Science 50`.
  2. **Hồ sơ thực thể đời thường** (động vật, thực vật, đồ vật, ẩm thực, địa lý VN) — trị bệnh bịa tả con vật.
  3. **Hội thoại Hỏi-Đáp 2 người + phản ví dụ ("Không phải A mà là B vì...")**.
  4. **Tóm tắt cấu trúc / bảng so sánh** (tăng mật độ trích xuất theo định lý Allen-Zhu Part 3.1).
- Trộn **`30%` VN-ActiveReading + `70%` VN-Edu thật** (chống Phi Glass Jaw + chống Model Collapse) rồi mid-train tiếp trên nền 5.46B của Chặng 6B!

### Chặng 7B · SFT v10 (Pretrain Replay 15% + Identity Lock) + Rejection-Sampled `Dr.GRPO`
- Vá ngay lỗi danh tính `"Khánh Vân"` bằng cụm neo danh tính ngắn, tự nhiên (đa biến thể hỏi tên, Telex, tiếng Anh xen kẽ).
- Trộn 15% đoạn văn `VN-Edu` vào bước SFT để chống quên kiến thức.
- Nếu `STRICT_LUC_BAT_20` ở Chặng 6B < 8/20: chạy **Rejection Sampling (Best-of-32 lọc cứng qua `prosody.py`)** sinh 500 bài Lục Bát chuẩn 100% từ chính Meiiie để warm-start rồi mới chạy `Dr.GRPO`.

### Chặng 7C · On-Policy Distillation (OPD · Bí quyết của `Qwen3-0.6B` & `MobileLLM-R1/R2`)
- Cho **chính Meiiie-350M** tự sinh câu trả lời trên ~8.000 prompt đời thường, khoa học nhân quả, đa lượt chuyển chủ đề và Telex.
- Dùng 1 Teacher tiếng Việt mạnh (chạy 4-bit/BF16 trên cùng A100-80GB) tính **Top-K Reverse-KL** trực tiếp trên quỹ đạo sinh của Meiiie.
- Mục tiêu: Đẩy `CAUSAL_SCIENCE_50` từ vùng `10-20%` lên **`40–60%+`** và giữ nguyên chất tiếng Việt tự nhiên của Meiiie mà **không tăng 1 tham số nào** (vẫn chạy ngon trên `1.08 GB` RAM Cloudflare Containers!).

### Tầm nhìn dài hạn (Meiiie v4 · khi cần bước nhảy kiến trúc)
- Đổi từ `48L × 768` sang **Hybrid Gated DeltaNet + Full Attention (80:20, kiểu Olmicro 2026)** hoặc `28L × 1024` để tăng tốc train A100 từ `30K → 75K+ tok/s` và tăng tốc CPU Cloudflare từ `2.2 → 6+ tok/s`.
