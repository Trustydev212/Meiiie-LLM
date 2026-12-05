# Nuôi Lớn Meiiie-350M Từ Con Số 0 Cho Tiếng Việt: Những Con Số Thật, Cú Ngã Thật Và Bài Học 2 Tỷ Token

*Tác giả: Team Neko Core · Ngày 05/12/2026*

Trong thời đại chỉ cần 10 dòng code là có thể gọi API hoặc dán nhãn lại một mô hình có sẵn, chúng tôi chọn một con đường chậm hơn, khó hơn và thành thật hơn: **tự huấn luyện từ con số 0 (random initialization) một mô hình ngôn ngữ thuần Việt mang tên Meiiie**, không dùng trọng số khởi đầu của bất kỳ mô hình nước ngoài nào, với ngân sách GPU cá nhân cực kỳ tiết kiệm.

Bài viết này không tô hồng kết quả. Chúng tôi chia sẻ trọn vẹn những gì **đã làm được**, những gì **vẫn đang rất yếu**, và bài học thực nghiệm đắt giá nhất sau khi vừa nạp xong **3,96 tỷ token tiếng Việt sạch** trên kiến trúc **351 triệu tham số**.

---

## 1. Tại sao lại làm một mô hình 350M thuần Việt từ con số 0?

Phần lớn mô hình đa ngôn ngữ hiện nay dùng bảng từ vựng tối ưu cho tiếng Anh/Trung nên tiếng Việt thường bị tách vụn thành 2–3 token mỗi âm tiết. Khi tự xây tokenizer **`VN-BPE 32k`**, Meiiie đạt mật độ nén **`4,955 byte/token`** và toàn bộ trọng số FP16 của bản 351M chỉ nặng **`702 MB`**, chạy trực tiếp trên **CPU máy tính cá nhân ở tốc độ `7,3 - 8,1 tok/s`** mà không cần GPU.

## 2. Kiến trúc Meiiie-350M v3: Gói gọn kỹ thuật 2026 vào 351M tham số

Thay vì dùng Transformer vanilla cũ, chúng tôi kiểm chứng từng khối kiến trúc bằng A/B thật trước khi ghép vào `MeiiieV2`:
- **48 tầng sâu (`d_model=768`, `GQA`, `SwiGLU`)** kết hợp **`Canon-4`**, **`Block AttnRes`** (kiểu Kimi), **`Value Residual`** và **`QK-Norm`**.
- **`Engram-65.536` (lấy cảm hứng từ DeepSeek):** bảng băm n-gram tra cứu $O(1)$ giúp tách trí nhớ từ vựng/địa danh tiếng Việt ra khỏi các lớp suy luận.
- **Tối ưu bằng `NorMuon` + `AdamW`**, lịch `WSD` kèm pha *annealing* bằng sách văn học Việt Nam công cộng và `EMA 0,995`.
- **Tăng trưởng bảo toàn hàm 0-spike (`ΔCE = 0.0`, `max_logit_diff = 0.0`):** thay vì vứt bỏ bản `160M` (24 tầng) đã huấn luyện trên 1,96B token, chúng tôi nhân đôi độ sâu lên 48 tầng và mở rộng `Engram 16k -> 65k` với sai số logit đúng bằng `0.0` trước khi chạy tiếp.

## 3. Ba cú vấp ngã thật (và cách soi tận mắt cứu dự án)

Nếu chỉ nhìn `loss` giảm hay `pytest` xanh, mọi thứ trông rất đẹp. Nhưng triết lý của Neko Core là **luôn soi trực tiếp từng câu trả lời thật của mô hình**:

### Cú vấp #1: Khóa lặp đa lượt vì 57% dữ liệu SFT là cắt trích nguyên văn
Ở bản `160M SFT v5`, khi người dùng hỏi *"Vì sao trời mưa mùa hạ có mùi đất đặc trưng?"* rồi nhắn tiếp *"vì sao?"*, *"xin chào"*, mô hình kẹt cứng lặp lại đúng 11 token đề bài. Kiểm toán dữ liệu phơi bày 57,1% tập SFT cũ là bài đọc hiểu cắt trích nguyên văn ngắn cộng thêm lỗi lệch trọng số loss `6,60×` theo độ dài micro-batch.

Sau khi sửa lỗi loss, gỡ bỏ toàn bộ **3.123 dòng nút tắt / HotpotQA dịch 1 từ / câu cụt**, chặn **223 câu rò rỉ ngữ nghĩa** và bổ sung **1.351 hội thoại 4 lượt đáp ngắn tự nhiên** (`"thế hả"`, `"vậy à"`, `"oke bạn"`) trong **SFT v8.2**, điểm trên bài kiểm tra khắc nghiệt `Short-Ack Multi-Turn (30 hội thoại)` nhảy **5 lần (`2/30 -> 10/30`)**, lỗi tái lặp giảm gần một nửa (`28 -> 16`) và vượt qua trọn vẹn bài test 4 lượt thật.

### Cú vấp #2: Nạp thêm 2,0 tỷ token web/PDF sạch mà điểm Khoa học nhân quả vẫn chỉ 3/50 (6%)!
Ở **Chặng 6A**, chúng tôi xây bộ lọc 8 luồng song song trên 48 nhân CPU, loại thẳng tay **`1.094.530` tài liệu rác** (gồm `88.626` bài spam nhà cái/cá cược/lô đề, `34.408` bài AI-slop, `52.722` PDF vỡ OCR, `77` mẫu rò rỉ đề thi) để thu **2,001 tỷ token sạch mới** (`64,6% FineWeb2 + 31,3% FinePDFs + 4,1% Wikipedia VI`).

`eval_ce` trên tập giữ riêng giảm cực đẹp suốt 15.250 bước (`2.4610 -> 2.3803 -> ...`). **NHƯNG** khi chấm trên bộ đề giữ riêng hoàn toàn mới **`Causal Everyday Science 50`** (50 câu hỏi *"Tại sao?"* đời sống, bắt buộc nêu đúng cơ chế thật như *geosmin / tán xạ Rayleigh / liên kết hydro*), điểm vẫn giậm chân ở **`3/50 (6,0%)`**!

**Bài học đắt giá nhất (đúng như Microsoft Phi & HuggingFace SmolLM-Edu đã chứng minh):**
- `FineWeb2` dù đã lọc hết rác cờ bạc vẫn có tới ~65% là **báo chí thời sự & đời sống** (mật độ tri thức STEM cực loãng), còn `Wikipedia VI` chỉ chiếm `4,1%`. Một khái niệm như *geosmin* hay *tán xạ ánh sáng* chỉ xuất hiện 1–5 lần trên 2 tỷ token, không đủ ngưỡng **20–50 ngữ cảnh lặp** (định luật trí nhớ Allen-Zhu) để mô hình 350M tự ghi nhớ và giải thích lại.
- Để một mô hình nhỏ từ đầu thật sự thông minh với ngân sách cá nhân, **phải ngừng nạp báo chí web thô và chuyển sang dữ liệu "Giáo trình & STEM siêu đặc" (`VN-Edu`)** có mật độ tri thức cao gấp 10–20 lần mỗi token!

### Cú vấp #3: Thơ lục bát 4 câu chuẩn vần luật (`0/20`)
Trong chế độ chat, Meiiie đã học được nhịp 6–8 nhưng vẫn trượt vần tiếng thứ 6/8 khi kiểm bằng bộ chấm luật tất định `prosody.py`. SFT không đủ để khóa ràng buộc rời rạc này; bước tiếp theo là **RLVR (`Dr.GRPO-RSI` + `prosody.py`)** nơi mọi câu thơ đều có phần thưởng đúng/sai tuyệt đối 0 đồng GPU.

## 4. Đối chiếu thẳng thắn với cộng đồng từ con số 0

Chúng tôi rất thích các dự án độc lập cùng tinh thần như **`luka0x12/Lyra-326M`** (326M tham số, 6,4B token tiếng Anh trên 1 card RTX 3060 Ti). Meiiie-350M v3 hiện mới đọc ít token hơn Lyra (`3,96B` vs `6,4B`) nhưng đã hoàn thiện đầy đủ hệ kiến trúc 2026 (`NorMuon`, `Engram`, `BlockAttnRes`), app web chat CPU 7–8 tok/s và bộ benchmark 0-leak khắc nghiệt để đo chính xác từng bước tiến.

## 5. Lộ trình kế tiếp: Chặng 6B (`VN-Edu`) & RSI 3 tầng

1. Xây bộ lọc tinh hoa giáo dục **`vn_edu_scorer.py`** (loại công văn hành chính, tin thời sự, tử vi; chỉ giữ giáo trình, bài giảng STEM, giải thích nhân quả, blog kỹ thuật, văn học chuẩn) + nâng tỷ trọng `Wikipedia VI / Wikibooks`.
2. Chạy **Chặng 6B (`VN-Edu`)** nối từ `best_base.pt` tinh khiết.
3. Chạy **RLVR Lục Bát (`Dr.GRPO-RSI` + `prosody.py`)** để kéo điểm thơ chuẩn vần luật từ `0/20` lên thực chất.
4. Mở công khai **Hugging Face Model Card + Hugging Face Space miễn phí** để mọi người tự trò chuyện, chấm 👍/👎 và góp ý trực tiếp cho Meiiie.

---

*Mọi mã nguồn, dữ liệu lọc, bộ kiểm luật và kết quả trung thực của Meiiie đều được Neko Core công khai theo tinh thần "Give a Damn": thấy yếu ở đâu chỉ thẳng ở đó và sửa từ gốc.*
