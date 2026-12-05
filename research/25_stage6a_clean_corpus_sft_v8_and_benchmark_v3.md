# 25. Chặng 6A (Dữ liệu sạch 2B+ mới), SFT v8 Gỡ Bỏ Nút Tắt & Bộ Benchmark v3 Không Tô Hồng

- **Ngày:** 04/12/2026
- **Mục tiêu:** Giải quyết tận gốc 4 điểm yếu thật vừa soi thấy khi trò chuyện trực tiếp với `Meiiie-350M v3 (SFT v7)`:
  1. Đói dữ liệu pretrain (`1,96B` token duy nhất = `5,6 tok/param` so với `623B` của `Olmicro-275M` và `~36T` của `Qwen3.5-4B`) dẫn tới rỗng kiến thức nhân quả ("mùi đất mưa mùa hạ").
  2. Văn mẫu vòng vo / lặp khung (`"vì vậy ta có thể nói rằng..."`, `"một trong những hiện tượng tự nhiên rất đặc trưng"`).
  3. Tái lặp câu cũ ở lượt 4 khi người dùng đáp ngắn (`"thế hả"`, `"oke bạn"`) và lẫn danh tính đóng vai (`"Mình là Nguyễn Văn Hiếu"`).
  4. Thơ lục bát đúng số chữ `6-8-6-8` nhưng `0` vần trong chế độ `<|hoithoai|>`.

## 1. Bộ lọc làm sạch dữ liệu Pretrain Chặng 6A (`meiiie/stream_pack_vn_corpus.py`)
- **Nguồn hòa trộn mới 100%:** `55% FineWeb2 (vie_Latn) + 25% FinePDFs (vie_Latn) + 20% Wikipedia VI (20231101.vi)`.
- **Cổng lọc cứng (0 đồng GPU):**
  - Chặn spam cờ bạc / cá cược / lô đề / tín dụng đen / nội dung người lớn (`VN_HARD_SPAM_RE`).
  - Chặn khung bán hàng / giỏ hàng / điều khoản / bình luận lặp (`VN_BOILERPLATE_RE` >= 2 lần) và cắt dòng chân trang boilerplate.
  - Chặn rác OCR/PDF: tỷ lệ chữ số `> 12%`, tỷ lệ in hoa `> 25%`, `> 55%` dòng ngắn `< 28` ký tự (mục lục/slide), độ dài từ trung bình `< 2,6` hoặc `> 9,0`.
  - Chặn nhồi từ khóa SEO: tỷ lệ 5-gram duy nhất `< 0,72`.
  - Chặn AI-slop (`vietnamese_ai_slop_hits >= 2`), tách train/eval bằng hash ổn định trước khử trùng lặp, cách ly 0-leak toàn bộ bộ đề đóng băng.
  - Xuất nhật ký kiểm mắt `sample_audit_kept_rejected.jsonl` (30 mẫu giữ + 30 mẫu loại).

## 2. SFT v8 Gỡ Toàn Bộ Nút Tắt (`meiiie/build_sft_v8.py` -> `assets/sft_v8/`)
- **Xóa trắng 5 nguồn nút tắt / rác dịch / cụt ngủn (`3.123` dòng):**
  - `vn_science_multihop_v1` (`946` dòng HotpotQA dịch máy trả lời 1 từ `"có"`/`"không"`).
  - `vn_multiturn_constraints_v1` (`889` dòng cụt trung vị 33 ký tự).
  - `vn_multiturn_grounding_v1` (`500` dòng cụt trung vị 23 ký tự).
  - `viquad2_reading` (`450` dòng cắt span viết thường).
  - `vn_multiturn_recovery_v1` (`338` dòng chèn câu nhại giả trực tiếp vào ngữ cảnh assistant).
- **Lọc từng dòng bằng cổng cứng:** xóa trùng lặp chính xác, xóa câu nhại đề (`naturalness_gate:prompt_echo`), xóa vòng lặp 3/4-gram, xóa câu mở khuôn AI (`"Chắc chắn rồi!"`), xóa văn vòng vo (`TAUTOLOGY_RE`), xóa danh tính giả (`FAKE_PERSONA_RE`), bắt buộc 100% mẫu thơ lục bát đạt `prosody.check_luc_bat().compliant == True` và có vần thật.
- **Cách ly ngữ nghĩa 0-leak:** chặn cả câu diễn đạt lại (paraphrase) có trùng từ khóa chủ đề với 50 câu `CAUSAL_SCIENCE_50`.
- **Nén bài tập tổng hợp & bổ sung lõi tự nhiên:** giới hạn mỗi nguồn bài tập tổng hợp `<= 300` dòng và thêm 3 gói viết tay sạch 0 AI-slop (`meiiie_identity_v8`, `vn_short_ack_multiturn_v8`, `vn_causal_everyday_v8`).

## 3. Bộ Benchmark v3 Không Tô Hồng (`meiiie/benchmark_v3.py`)
- `vn_causal_science_50_v1.jsonl` (`50` câu khoa học đời sống "Tại sao?"): chấm theo nhóm khái niệm cơ chế thật (`>= 2` nhóm) + phạt 0 điểm nếu nói vòng vo.
- `vn_short_ack_multiturn_30_v1.jsonl` (`30` hội thoại 4 lượt): kiểm tra trực tiếp bẫy `"thế hả"`, `"oke bạn"`, `"vậy à"`, đổi chủ đề, chống tái lặp lượt 1 và chống lẫn tên người.
- `vn_strict_luc_bat_20_v1.jsonl` (`20` đề làm thơ lục bát 4 câu): chấm tất định bằng `prosody.check_luc_bat()` (`lines == 4`, `compliant == True`, `violations == 0`, `rhymes >= 2`).
- Đối chiếu thẳng thắn cùng bảng quy mô tham số & số token huấn luyện với `Qwen3.5-4B`, `PhoGPT-4B`, `Sailor2-1B`, `Olmicro-275M`.
