# 28. Kiến Trúc Meiiie, Hồn Văn Chương Nam Cao và Vai Trò Thầy Dạy Thực Thời Qwen4 (Góc Nhìn SOTA Cuối 2026)

Ngày ghi nhận: 2026-12-06  
Phạm vi kiểm chứng mã nguồn: `meiiie/model.py`, `meiiie/config.py`, `research/22_vietnamese_public_books_harvest_report.md`  
Chuẩn đối chiếu SOTA 2026: Qwen4-35B-A3B (12/2026), DeepSeek Engram & mHC (01/2026), Kimi Linear KDA, Thinking Machines Lab OPD & GOLD Cross-Tokenizer Distillation, nghiên cứu Stylistic Flattening / Mode Collapse (2025-2026).

---

## 1. Chẩn đoán thẳng thắn kiến trúc `Meiiie-350M-v3` hiện tại

### 1.1. Những gì đã thực sự tiệm cận SOTA 2026
1. **Tokenizer thuần Việt `VN-BPE-32768-v2`**: Lợi thế cấu trúc lớn nhất của Meiiie so với các mô hình đa ngôn ngữ. Tỉ lệ nén chữ Việt cao giúp mỗi cửa sổ `2048` token chứa được nhiều nội dung hơn và không phí dung lượng embedding cho hàng chục ngôn ngữ khác.
2. **Tổ hợp lõi hiện đại trong `meiiie/model.py`**: Đã tích hợp sẵn `EngramLite`, `BlockAttnRes` (Kimi/Moonshot), `CanonLayer (k=4)` cho cụm từ ghép/từ láy tiếng Việt, `SmearGate`, `ValueResidual`, `QK-Norm`, `logit_softcap=30.0`, `z_loss_weight=1e-4`, `NorMuon`, và khung `num_loops` cho kiến trúc lặp tầng.

### 1.2. Năm nút thắt thật sự được xác minh trực tiếp trong mã nguồn và vật lý mô hình
1. **Thân hình siêu sâu - siêu hẹp `48L x 768` (tỉ lệ depth/width = 16:1) do Stack-Growth từ `160M`**:
   - Dùng Stack-Growth để kế thừa trọng số `160M` là quyết định rất khôn về mặt ngân sách GPU, nhưng `48L x 768` không phải hình dáng tối ưu để đi đường dài.
   - Trên CPU suy luận (như Cloudflare Containers `standard-1`), mỗi token phải chạy nối tiếp qua 48 tầng + 95 khối `BlockAttnRes` + 96 lớp `Canon`, kéo tốc độ xuống còn khoảng `~2 tok/s`.
   - Đường ống residual `d_model=768` khá chật để vừa giữ mạch logic/sự thật, vừa giữ mạch ẩn ý, mỉa mai và sắc thái xưng hô tinh tế của văn chương Việt.
2. **Nút thắt MFU ẩn ngay trong `meiiie/model.py`**:
   - Dòng 568 & 355-368: Khi `respect_doc_boundaries=True`, `_build_doc_causal_mask` tạo ma trận boolean dày `[B, 1, T, T]`. Nhánh này vô hiệu hóa `is_causal=True, enable_gqa=True` của FlashAttention gốc và ép `k.unsqueeze(2).expand(...)` nhân bản K/V. Thay bằng `FlexAttention` (`block_mask`) hoặc FlashAttention `varlen` (`cu_seqlens`) sẽ lấy lại MFU đáng kể.
   - Dòng 289-297: `BlockAttnRes` chạy vòng lặp Python qua tối đa 13 tensor nguồn ở mỗi nửa tầng (`~600+` lượt duyệt tensor nhỏ cho mỗi forward trên 48 tầng).
3. **`EngramLite` hiện tại còn quá bé và đặt đơn điểm**:
   - Mới chỉ có 1 bảng duy nhất ngay sau `embed`, kích thước `65,536 x 128` (`8.4M` tham số), chỉ hash 2-gram với 1 hàm hash.
   - Tiếng Việt giàu cụm 3-4 âm tiết (thành ngữ, tục ngữ, địa danh, tên tác phẩm như *"bát cháo hành"*, *"nước đổ đầu vịt"*). Bảng 65k 2-gram bị va chạm hash dày đặc, chưa giải phóng được trọng số Transformer khỏi việc học thuộc lòng danh từ và collocation.
   - Đối chiếu 2026: DeepSeek Engram dùng đa bậc N-gram (2-gram + 3-gram) với multi-head hashing chèn ở nhiều tầng và offload lên RAM CPU với độ trễ `O(1)`. Qwen4-35B-A3B dùng bảng PLE N-gram tới 10 triệu mục (20B FP8) ghim trên RAM CPU.
4. **Chưa có Multi-Token Prediction (`MTP`) và Multi-Stream Residual (`mHC` / Gated Residual)**:
   - Thiếu `MTP (d=1..2)` khiến mô hình chỉ tối ưu từng token đơn lẻ thay vì buộc trạng thái ẩn phải lập kế hoạch nhịp câu, tiểu đối và chuỗi lập luận nhiều bước; đồng thời mất miễn phí khả năng tăng tốc suy luận `1.8x-2.2x` nhờ self-speculative decoding.
   - Thiếu `mHC` (DeepSeek, 01/2026) hoặc Gated Residual (Qwen4, 12/2026) để mở rộng băng thông residual theo chiều ngang mà không gây bùng nổ biên độ kích hoạt.
5. **Trần dung lượng vật lý của `350M` tham số dày (Dense)**:
   - Phải nhìn thẳng: `350M` đủ để nói tiếng Việt tự nhiên, trả lời mượt các câu đời thường và làm bản chứng minh công thức xuất sắc. Nhưng để đạt cùng lúc **chiều sâu tâm lý, tiết chế, mỉa mai kiểu Nam Cao** và **logic đa bước chặt chẽ**, `350M` bị đụng trần dung lượng vật lý. Mốc mở khóa thực sự nằm ở **`1.0B - 1.5B` Dense** (hoặc `1.5B - 3B` sparse + bảng Engram lớn trên RAM CPU).

---

## 2. Phân rã nguyên nhân khoảng cách hiện tại (70 / 20 / 10)

- **70% đến từ mật độ tinh hoa của dữ liệu & cách hậu huấn luyện**: Kho văn học kinh điển sạch trong `BOOK-1` (`viwikisource`, gồm Nam Cao, Thạch Lam, Vũ Trọng Phụng, Phạm Quỳnh...) hiện mới có **`2.3M` token** (`research/22_vietnamese_public_books_harvest_report.md`), nằm lọt thỏm trong `~6,000M` token web crawler (**tỉ lệ pha loãng 1 : 2.600**). Khi 99.96% thức ăn là báo mạng, Wikipedia và văn bản web trung bình, không một kiến trúc nào tự đẻ ra được ngòi bút Nam Cao.
- **20% đến từ quy mô mô hình (`350M` lên `1.0B+`)**: Tăng chiều rộng `d_model` từ `768` lên `1664` (`meiiie-1b` trong `meiiie/config.py`) cho không gian biểu diễn phong phú hơn gấp đôi ở mỗi tầng.
- **10% đến từ nâng cấp kiến trúc chuẩn 2026**: `MTP`, `FlexAttention/varlen`, `Multi-Order Engram (CPU-offloaded)`, `mHC` + `Gated Attention`.

---

## 3. Nâng cấp kiến trúc đề xuất cho `Meiiie-1B v4` (Áp dụng kỷ luật Subtract-Before-You-Add)

| Hạng mục SOTA 2026 | Nguồn kiểm chứng | Quyết định cho `Meiiie-1B v4` | Lý do cốt lõi |
|---|---|---|---|
| Thân hình rộng cân đối `28L x 1664` | Preset `meiiie-1b` | **ÁP DỤNG** | Nhanh gấp ~1.7x-2x trên CPU/GPU so với 48L, giảm nút thắt chiều rộng residual |
| `FlexAttention` / `varlen` FlashAttention | PyTorch 2.6+ / FA3 | **ÁP DỤNG** | Xóa ma trận `[B,1,T,T]` và lỗi nhân bản K/V ở `model.py:362-368` |
| Multi-Token Prediction (`MTP`, `k=2`) | DeepSeek-V3/V4, Qwen4 | **ÁP DỤNG** | Ép lập kế hoạch nhịp câu & lập luận dài hơn; tăng tốc decode ~2x |
| Multi-Order CPU-Offloaded `Engram` (`500k-2M` bucket, 2+3-gram, tầng 2 & 14) | DeepSeek Engram (01/2026), Qwen4 PLE (12/2026) | **ÁP DỤNG (Vũ khí chủ lực)** | Chứa toàn bộ thành ngữ, địa danh, sự kiện Việt bằng 1-4 GB RAM CPU rẻ, giải phóng 100% lớp Transformer cho tư duy & văn chương |
| `mHC` (2-4 luồng Sinkhorn) + Gated Attention output (`QSA`) | DeepSeek mHC (01/2026), Qwen4 (12/2026) | **ÁP DỤNG** | Duy trì nhiều mạch suy nghĩ song song, xóa attention sink, giữ chất lượng khi lượng tử hóa INT4/FP8 |
| 3:1 Hybrid `Gated DeltaNet` + Full Attention | Kimi Linear KDA, Qwen4 | **CHỈ BẬT KHI NGỮ CẢNH >= 8K-32K** | Ở `2048-4096` Full GQA đã đủ nhanh và chính xác; chỉ cần lai hóa khi bước sang đọc trọn truyện dài / sách |
| Fine-grained MoE 64-128 chuyên gia | Qwen4-35B, DeepSeek-V3 | **BỎ QUA Ở MỐC <= 1B** | Dễ mất cân bằng định tuyến, ngốn VRAM không tương xứng ở quy mô 1B |

---

## 4. Công thức nuôi "Hồn Nam Cao" + Duyên Ngầm + Lõi Tư Duy (Không AI Slop)

### 4.1. Vì sao SFT/RLHF kiểu phổ thông giết chết văn chương?
Các nghiên cứu năm 2025-2026 về *Stylistic Flattening* và *RLHF Mode Collapse* chỉ ra hai cơ chế phá hủy giọng văn:
1. **Sụp đổ entropy từ vựng (Perplexity Collapse)**: Tối ưu phần thưởng "hữu ích, an toàn, rõ ý" đẩy mô hình về những cụm từ an toàn có xác suất cao nhất, sinh ra khuôn sáo (*"Không chỉ là X, mà còn là Y"*, liệt kê 3 gạch đầu dòng, câu kết giảng đạo lý nhân văn).
2. **Đánh tráo chiều sâu bằng sự xu nịnh**: Văn Nam Cao (*Lão Hạc*, *Chí Phèo*, *Đời thừa*, *Sống mòn*) mạnh ở **cái nhìn lạnh lùng nhưng đầy thương xót, chi tiết cụ thể cực đắt, nhịp ngắt đột ngột và biết dừng đúng lúc**. SFT thông thường lại dạy mô hình giải thích cặn kẽ mọi ẩn ý và kết thúc bằng lời chúc tốt đẹp, điều ngược hoàn toàn với mỹ học văn chương.

### 4.2. Chiến lược 4 lớp
1. **Kho Văn & Tư Tưởng Thuần Việt Đậm Đặc (Mid-train & Annealing 10-15% cuối cùng)**:
   - **Tầng 1 (100% Public Domain theo Điều 27 & 43 Luật SHTT Việt Nam, hết bảo hộ sau 50 năm kể từ năm tác giả mất)**: Nam Cao (1951), Vũ Trọng Phụng (1939), Thạch Lam (1942), Ngô Tất Tố (1954), Hồ Biểu Chánh (1958), Khái Hưng (1947), Nhất Linh (1963), Hoàng Ngọc Phách (1973), Phan Kế Bính (1921), Phạm Quỳnh (1945), Đào Duy Anh (lưu ý mất 1988, chưa hết hạn, không gộp vào nhóm công cộng mà chỉ xét nguồn có phép rõ ràng), cùng báo chí văn chương / tiểu phẩm tiền 1945 và ca dao tục ngữ cổ.
   - **Tầng 2 (Đãi vàng bằng `vn_quality_clf_v2_qwen4.joblib` + bộ phân loại riêng "Độ Văn Học & Chiều Sâu")**: Quét hàng chục triệu bài web/PDF tiếng Việt để nhặt đúng top 2-5% tinh hoa (tản văn xuất sắc, phóng sự điều tra, phê bình văn học, tiểu luận khoa học/triết học viết bằng tiếng Việt đẹp).
   - **Tầng 3 (Luật thép 0% văn giả do AI viết lại)**: Không bao giờ nhờ LLM khác viết nhái Nam Cao để đưa vào tập huấn luyện.
2. **Tách đôi cơ chế rèn Lõi Tư Duy và rèn Giọng Văn**:
   - **Lõi tư duy (Toán, nhân quả, suy luận bẫy mẹo, đọc hiểu trung thực)**: Dùng **RLVR / GRPO** với bộ kiểm tra tất định + Giám khảo Logic Rubric.
   - **Giọng văn & Duyên ngầm**: Giữ tập SFT gọn, sạch, **không khuôn mẫu**. Nâng cấp chủ yếu bằng **DPO / Preference Learning trên cặp đối sánh thật** (câu tiết chế, sắc, có chi tiết đời **thắng** câu dài dòng, sáo rỗng, giảng đạo) + **chấm mù A/B bởi chủ dự án**.
3. **Thẻ phân chế độ rõ ràng (`<|kienthuc|>`, `<|vanhoc|>`, `<|tanvan|>`, `<|doithoai|>`)**: Giúp mô hình không bị pha loãng giọng điệu giữa các ngữ cảnh khác nhau.
4. **Dạy "Phê bình & Đọc sâu" trực tiếp trên văn bản kinh điển**: Huấn luyện mô hình phân tích *vì sao chi tiết ấy đắt, nhân vật đang tự lừa dối mình ở điểm nào, nhịp câu đổi ra sao* để nối liền tư duy phản biện với cảm thụ văn chương.

---

## 5. `Qwen4-35B-A3B-FP8` có thể làm "Thầy Dạy Thời Gian Thực" (`On-Policy Distillation`) cho Meiiie không?

Dựa trên các công trình 2025-2026 về **On-Policy Distillation (Thinking Machines Lab)**, **GOLD (Cross-Tokenizer Logit Distillation)** và hai phát hiện năm 2026 về **Learnability Gap** & **Thinking-Pattern Consistency**:

### 5.1. Ba vai trò Qwen4 làm XUẤT SẮC ngay lập tức
1. **Bộ đãi vàng dữ liệu (`vn_quality_clf_v2_qwen4.joblib`)**: Đang chạy trực tiếp trên G4 (Spearman `0.9157`, Precision `100%` tại ngưỡng `>= 3.0`, `0/19` lọt rác cứng). Bước kế tiếp có thể huấn luyện thêm một nhánh phân loại riêng cho **chất văn / chiều sâu nhân sinh** để đãi vàng văn chương trong hàng tỷ token web và sách PDF.
2. **Giám khảo Rubric / Logic Critic thời gian thực trong GRPO/DPO (0% sao chép câu chữ của Qwen4!)**: Meiiie **tự sinh câu trả lời** bằng đúng giọng thuần Việt của mình; Qwen4 chỉ chấm điểm tính nhất quán nhân quả, bắt lỗi bịa sự thật (hallucination) và lỗi mâu thuẫn logic. Nhờ đó Meiiie khôn lên cực nhanh mà **giữ trọn 100% giọng điệu và bản sắc thuần Việt**.
3. **On-Policy Distillation xuyên tokenizer (`GOLD`) CHỈ DÀNH CHO MẢNG LOGIC / TOÁN / ĐỌC HIỂU**: Do Meiiie (`VN-BPE-32768-v2`) và Qwen4 (`~151k vocab`) khác bộ từ điển, không thể tính KL divergence từng token thô mà phải căn chỉnh ở mức nhóm chữ (`GOLD`). Cần lưu ý **Learnability Gap**: tỉ lệ sức chứa 35B -> 350M chênh 100 lần nên OPD sẽ phát huy sức mạnh rõ rệt nhất trên `Meiiie-1B` và trên các bài toán suy luận có đáp án rõ ràng.

### 5.2. Một cái bẫy chí mạng phải tránh tuyệt đối
- **KHÔNG BAO GIỜ chưng cất trực tiếp văn phong / câu chữ của Qwen4 lên các tác vụ văn học, tản văn hay trò chuyện đời thường.** Nhịp hành văn của Qwen4 mang khung dịch Trung-Anh chuẩn trợ lý an toàn; chưng cất câu chữ của nó sẽ biến Meiiie thành bản sao thu nhỏ nói giọng máy, phá hủy hoàn toàn chất Nam Cao và duyên ngầm.

### 5.3. Có vẫn cần tìm và xây dữ liệu nữa không?
**Bắt buộc CÓ, và đây vẫn là đòn bẩy số 1.** Qwen4 là kính lúp đãi vàng và ông thầy chấm bài logic cực giỏi, nhưng nó không thể thay thế kho lương thực văn chương và tri thức tiếng Việt thật do con người viết. Muốn Meiiie vươn tầm, ta phải vừa có **Qwen4 lọc dữ liệu + chấm logic**, vừa tiếp tục mở rộng kho **15B-30B token tiếng Việt siêu sạch + 100M-500M token sách, văn học kinh điển và tiểu luận tinh hoa**.

---

## 6. Kho Văn Học Tinh Hoa Thế Giới Chuyển Ngữ "Thuần Việt & Hồn Việt" (Định Hướng Đã Chốt 06/12/2026)

Khi nguồn văn học bản địa Public Domain Việt Nam chưa đủ độ dày, ta mở rộng sang **tinh hoa văn học Public Domain thế giới** (Trung Quốc, Nhật Bản, Nga, Pháp, Mỹ; tất cả đã kiểm tra bằng code vượt mốc 50 năm sau khi tác giả mất theo Điều 27 & 43 Luật SHTT Việt Nam trong `meiiie/literary_transcreation.py`):

1. **Việt Nam (Trục hồn cốt):** Nam Cao, Thạch Lam, Vũ Trọng Phụng, Ngô Tất Tố, Hồ Biểu Chánh, Khái Hưng, Nhất Linh, Hoàng Ngọc Phách.
2. **Trung Quốc (Public Domain):** Lỗ Tấn (*AQ chính truyện*, *Nhật ký người điên*, *Cố hương*, *Khổng Ất Kỷ*, *Thuốc* - cực gần mạch giải phẫu tâm lý của Nam Cao), Bồ Tùng Linh (*Liêu Trai chí dị*).
3. **Nhật Bản (Public Domain):** Natsume Sōseki (*Nỗi lòng*, *Cậu ấm*, *Tôi là con mèo*), Akutagawa Ryūnosuke (*Lã Sinh Môn*, *Trong rừng trúc*), Dazai Osamu (*Thất lạc cõi người*, *Tà dương*), Miyazawa Kenji.
4. **Nga / Pháp / Mỹ (Public Domain):** Anton Chekhov (đỉnh cao tiết chế & subtext), Guy de Maupassant, Fyodor Dostoevsky, O. Henry.

### Kỷ luật chuyển ngữ bắt buộc (Cấm tuyệt đối văn dịch / convert)
- **Tầng A (Ưu tiên số 1):** Dùng bản dịch tiếng Việt kinh điển của dịch giả người Việt đã thuộc phạm vi công cộng nếu có.
- **Tầng B (Chuyển ngữ 2 lượt bằng `Qwen4-35B-A3B-FP8` trên G4):** Dùng khung `build_transcreation_system_prompt()` trong `meiiie/literary_transcreation.py`, sau đó **mọi đoạn văn bắt buộc đi qua cổng tất định `audit_vietnamese_literary_purity()`** (bắt sạch văn convert Hán-Việt như *"hắn đem"*, *"liền là"*, *"cư nhiên"*, *"cười lạnh một tiếng"*; bắt sạch cấu trúc dịch Tây *"một cách + tính từ"* lặp, *"đưa ra một quyết định"*; bắt sạch AI slop *"không chỉ... mà còn..."*, *"rút ra bài học"*, gạch ngang dài) + kiểm tra trực tiếp bằng mắt trước khi đưa vào pha Annealing.

---

## 7. Dọn Dẹp Khu Làm Việc Chuẩn `@poteto` (`x.com/poteto/status/2128595523787431957`)

Áp dụng đúng quy trình kiểm kê, chuyển quy tắc thành kiểm thử chạy được rồi cắt bỏ văn bản thừa:
- Chuyển các bất biến bảo vệ dữ liệu gốc (`>= 132` shard VTSNLP), trần dung lượng `AGENTS.md`/`CLAUDE.md`, cấm trùng lặp `.claude/skills`, khóa `.claude/settings.json` và cấm rác `runs/tmp*` thành bài test tự động `tests/test_repo_hygiene.py`.
- Xóa bản sao trùng 100% `.claude/skills/` (`25.5 KiB`), xóa 9 skill `pstack` chưa từng mở trong `.agents/skills/` (`23.0 KiB`), xóa 4 tài liệu `docs/` đã lỗi thời hoặc lặp lại code (`ARCHITECTURE.md`, `DATA_PIPELINE.md`, `EVAL_PROTOCOL.md`, `RESEARCH_2026_SOTA.md`), rút gọn mạnh `AGENTS.md` / `CLAUDE.md` / `README.md`, và dọn sạch `~141.9 MB` thư mục `tmp*` và smoke Stage 5 chết trong `runs/`.

