# 29. Tăng Tốc Qwen4 Trên Blackwell G4 & Giải Mã 3 Công Trình SOTA 12/2026 (MiniMax-M4, Basalt, N-Gram Memory)

Ngày ghi nhận: 2026-12-06  
Nguồn trực tiếp:
1. `@HeLi8866` (`2129041389157798343`) · `MiniMax-AI/MiniMax-M4` Technical Report (12/2026)
2. `@mingzi206` (`2129094170182930482`) · `jesdga95/basalt` Blackwell `sm_120` NVFP4 + DFlash 2 Engine
3. `@miyashita_03` (`2129212771908923510`) · DeepSeek `Engram` / Qwen4 PLE QK-Norm Gating vs Herman Brunborg `N-gram Hinted LM` (`brunborg.com/n-gram-hinted-lm`)

---

## 1. Tăng tốc `Qwen/Qwen4-35B-A3B-FP8` trên G4 Blackwell 96 GB (từ `20-21` lên `55-75 bài/s` & `450+ tok/s`)

### Chẩn đoán nút thắt thực tế tại mức `19.7 - 21.0 bài/s` hiện tại
1. **Lãng phí bước decode khi chấm điểm:** Hiện bộ chấm sinh JSON dài ~18-22 token (`{"edu": 4, "voice": 5, "score": 4, "cat": "literary"}`). Với Qwen4 (35B MoE + bảng 20B FP8 PLE N-gram ghim RAM CPU), mỗi bước decode tốn một vòng duyệt + truyền PCIe; 18-22 bước decode chiếm ~65-70% tổng thời gian!
2. **Batch đồng bộ nhỏ (`128` bài / `32` đoạn) và bỏ trống `15.78 GiB` VRAM:** Log vLLM xác nhận `gpu_memory_utilization=0.80` đang để thừa `15.78 GiB` VRAM ngoài KV cache, đồng thời luồng Python streaming chặn GPU nghỉ giữa mỗi batch 128 bài.

### Bốn đòn bẩy tăng tốc cụ thể (phân tách rõ Prefill Grading vs Long Generation)
- **Đòn bẩy 1 (`2.5x - 3.5x` cho chấm điểm đại trà):** Đổi định dạng đầu ra chấm điểm thành **1 token điểm duy nhất (`0..5`, `max_tokens=1`)** hoặc **3 token (`4 5`, `max_tokens=3`)** thay cho JSON 20 token. Giảm 85-95% số bước decode -> đẩy tốc độ vLLM từ `~20` lên **`~55 - 75 bài/giây`** ngay trên cấu hình G4 hiện tại.
- **Đòn bẩy 2 (`+30% - 50%` cho cả 2 pha):** Nâng `gpu_memory_utilization=0.92`, rút `max_model_len=2048` khi chấm điểm, gom batch lớn `1,024 - 2,048` bài (hoặc đẩy thẳng cả 500 đoạn dịch vào 1 lệnh `llm.generate()`), và dùng **luồng nền Producer Thread** chuẩn bị sẵn dữ liệu để GPU không bao giờ chờ CPU/mạng.
- **Đòn bẩy 3 (`--kv-cache-dtype fp8` trên Blackwell `sm_120` + `vllm download-kernels`):** Nhân đôi sức chứa KV cache trên Blackwell và tắt độ trễ biên dịch JIT Triton.
- **Đòn bẩy 4 (`Basalt` NVFP4 + DFlash 2 Speculative Decoding cho sinh dài / chuyển ngữ / Critic thời gian thực):** `github.com/jesdga95/basalt` tối ưu thẳng cho kiến trúc **Blackwell `sm_120`** (đúng dòng card RTX PRO 6000 G4 của ta!), đạt **460-510 tok/s** trên RTX 5090 (tới **1,142 tok/s** đầu ra cấu trúc). Lưu ý kỹ thuật: dùng **vLLM + `max_tokens=1..3` + batch 1024** cho chấm điểm hàng trăm nghìn bài (nghẽn prefill), và cân nhắc **Basalt NVFP4 + DFlash 2** cho chuyển ngữ hàng nghìn chương văn học hoặc làm Giám khảo Logic Critic thời gian thực (nghẽn decode)!

---

## 2. Sàng lọc 3 công trình SOTA cuối 2026 cho `Meiiie-350M` và `Meiiie-1B v4`

### 2.1. `MiniMax-M4` (2.74T/66B MoE, 1M context): Bỏ quy mô khổng lồ, LẤY ĐÚNG 1 viên ngọc quý `Scale-Out-Then-Scale-In RL + MOPD`
- **Bỏ qua cho Meiiie:** MoE 384 chuyên gia, MSA2 1 triệu token và MFlashKV SSD offloading (không phù hợp quy mô 350M-1B).
- **Viên ngọc áp dụng trực tiếp cho Meiiie (`Scale-Out-Then-Scale-In RL` + `MOPD`):**
  - MiniMax chứng minh huấn luyện 1 vòng RL chung cho mọi kỹ năng sẽ gây **nhiễu phần thưởng (reward interference)**: rèn toán/code làm khô giọng văn, rèn thơ lục bát làm hỏng hội thoại (Meiiie từng dính đúng hiện tượng này ở Chặng 4!).
  - **Giải pháp cho Meiiie:** Tách ra huấn luyện **3 chuyên gia Meiiie riêng biệt từ cùng 1 Base** (Chuyên gia A: Toán/Logic/Nhân quả bằng RLVR; Chuyên gia B: Văn chương Nam Cao & Duyên ngầm bằng DPO + chủ dự án chấm mù A/B; Chuyên gia C: Thơ Lục Bát bằng `prosody.py` GRPO), rồi **hợp nhất ngược về 1 mô hình Meiiie duy nhất bằng Multi-Teacher On-Policy Distillation (`MOPD`)**.
  - **Lợi thế tuyệt đối so với chưng cất từ Qwen4:** Tất cả "thầy" đều là **chính các nhánh Meiiie thuần Việt cùng bộ tokenizer `VN-BPE-32k`** -> 0 lệch tokenizer, 0 pha giọng dịch Trung-Anh, triệt tiêu hoàn toàn xung đột giữa lõi tư duy sắc và hồn văn Nam Cao!

### 2.2. `Engram v2` (DeepSeek + Qwen4 PLE) vs `N-gram Hinted LM` (Herman Brunborg, NanoGPT Speedrun `6.7s`)
- **Nâng cấp trực tiếp `EngramLite` trong `meiiie/model.py` cho `Meiiie-1B v4` (ÁP DỤNG CHẮC CHẮN):**
  - `EngramLite` hiện tại (`model.py:235-269`) mới dùng 1 hàm hash, chỉ 2-gram, cổng tuyến tính `d_model -> d_model`.
  - Theo giải phẫu Qwen4 PLE của `@miyashita_03`, nâng lên **Engram v2** gồm:
    1. **Đa bậc N-gram (2-gram + 3-gram + 4-gram)** với **nhiều đầu hash độc lập (Multi-head Hashing)** -> diệt va chạm hash trên thành ngữ/từ ghép 3-4 tiếng Việt.
    2. **Cổng Sigmoid kiểu QK-Norm Attention:** Coi `h` là Query (`RMSNorm(h)`), chiếu vector Engram thành Key `k` (`RMSNorm(k)`) và Value `v`, tính cổng chọn lọc `sigmoid(dot(RMSNorm(h), RMSNorm(k)) / sqrt(d)) * v`. Nhẹ tham số hơn, ổn định hơn và bám ngữ cảnh sắc hơn hẳn cổng tuyến tính cũ.
- **Đánh giá trung thực về `N-gram Hinted LM` (`brunborg.com/n-gram-hinted-lm`, NanoGPT speedrun `6.7s`):**
  - Ý tưởng cực thông minh: dùng thống kê N-gram không tham số (tới 20 token) trên kho huấn luyện để gợi ý token tiếp theo, lấy embedding của token gợi ý bơm vào residual stream -> giúp tăng tốc hội tụ pretrain kinh hoàng trên dữ liệu lặp mẫu.
  - **Cảnh báo rủi ro với văn chương Nam Cao:** Nếu dựa quá mạnh vào gợi ý thống kê kho gốc, mô hình dễ sinh văn lặp khuôn sáo/sao chép nguyên văn và phải mang theo chỉ mục N-gram khổng lồ khi chạy suy luận.
  - **Quyết định:** Chỉ chạy **thí nghiệm A/B có kiểm soát trên `meiiie-60m`** (đo riêng BPC trên tập văn học mới hoàn toàn chưa từng xuất hiện để tránh ảo giác học vẹt!) trước khi quyết định có đưa vào `1B v4` hay không.

### 2.3. Fujitsu `PHOTON` (`@crazyMLguy`, ACL 2026 `2026.acl-long.1778.pdf`): Đánh giá tỉnh táo
- **Bản chất:** Kiến trúc phân tầng Bottom-Up nén nhóm token -> Top-Down giải mã nhẹ để cắt băng thông KV-cache (cùng họ ý tưởng với BLT / H-Net).
- **Soi điều kiện thực đo:** Con số `11.4x` đo trên mô hình khổng lồ `118B-594B`, 4x B300, ngữ cảnh tới 1M token với giả định `90% KV-cache hit rate`. Điểm đáng ghi nhận thật là `PHOTON 35B-A3B` thắng `Gemma 4 26B-A4B` trên 21/26 benchmark.
- **Quyết định cho Meiiie (`350M` & `1B v4`):** **CHƯA ÁP DỤNG (Đưa vào danh sách theo dõi cho mốc >= 3B / ngữ cảnh 128k+).** Ở quy mô `<= 1B` và ngữ cảnh `2k-8k`, KV-cache chỉ tốn vài chục MB (không phải nút thắt), trong khi nén phân tầng làm tăng mạnh độ phức tạp huấn luyện và dễ làm nhòe nhịp âm tiết/luật bằng trắc tinh tế của tiếng Việt.

### 2.4. DatologyAI & UCSD `Generative Curriculum Learning` (`@pratyushmaini`, 12/2026)
- **Phát hiện cốt lõi:** Curriculum learning truyền thống (cố sắp xếp các trang web có sẵn từ dễ đến khó) thất thường vì web gốc không hề được viết theo tiến trình sư phạm. Ngược lại, **Generative Curriculum Learning** thiết kế trước bậc thang phát triển (ví dụ Toán Lớp 1 -> Lớp 7) rồi tạo/cấu trúc dữ liệu bám đúng từng bậc phát triển đó.
- **Kết quả thực chứng ngay tại quy mô của Meiiie (`0.6B` và `1.7B`):** Huấn luyện theo đúng thứ tự bậc phát triển vượt trội **`+3 đến +6 điểm phần trăm`** trên GSM8K và MATH-500 (pass@8) so với xáo trộn đều cùng tập dữ liệu!
- **Ứng dụng trực tiếp vào Meiiie (đã triển khai ngay):** Bộ dữ liệu ưu tiên văn phong & tư duy **`meiiie/build_vn_literary_dpo_v1.py`** (`assets/dpo_literary_v1/train_dpo_literary_v1.jsonl`, 34 cặp CPO-SimPO không AI slop do Antigravity biên soạn trực tiếp) đã được sắp xếp chặt theo đúng 4 bậc phát triển: **Bậc 1 (Thuần Việt gọn gãy) -> Bậc 2 (Duyên ngầm & Tiết chế) -> Bậc 3 (Lõi tư duy & Trung thực) -> Bậc 4 (Chiều sâu tâm lý & Đọc sâu kiểu Nam Cao/Thạch Lam/Chekhov)**.


