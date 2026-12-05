# Research Note 27: Sự Thật Về "36.000B Token", Giới Hạn Kho Tiếng Việt & Kiến Trúc Lưu Trữ – Sổ Cái Dữ Liệu Chuẩn SOTA (12/2026)

- **Ngày lập:** 2026-12-05
- **Mục tiêu:** Trả lời thẳng thắn hai câu hỏi sống còn của chủ dự án:
  1. Kiếm đâu ra `36.000B` (36T) token, và tiếng Việt thật sự có bao nhiêu token trên toàn Internet?
  2. Dự án Meiiie đã có kho lưu trữ và hệ thống đánh dấu/truy vết dữ liệu (Data Lineage + Cross-Run Dedup) chưa — nếu chưa thì rủi ro lặp ngầm và hướng xây chuẩn SOTA 12/2026 là gì?

---

## 1. Sự thật trần trụi về con số `36.000B` token & trần dữ liệu tiếng Việt (tính đến 12/2026)

### 1.1. Qwen3 lấy `36.000B` token từ đâu?
Không có tổ chức nào thu thập được `36.000B` token tiếng Việt tự nhiên. Con số `36T` của Qwen3 gồm:
1. **119 ngôn ngữ và phương ngữ** (tiếng Anh, tiếng Trung và mã nguồn chiếm áp đảo >85%; tiếng Việt chỉ chiếm ~0.5%–1.5%).
2. **Trích xuất OCR quy mô lớn** từ hàng trăm triệu tài liệu PDF/sách bằng `Qwen2.5-VL`.
3. **Hàng nghìn tỷ token tổng hợp có kiểm soát** (textbook, Q&A, math, code) do chính thế hệ `Qwen2.5 / Qwen2.5-Math / Qwen2.5-Coder` sinh ra để vượt qua bức tường dữ liệu (*Data Wall*, Epoch AI).

### 1.2. Toàn bộ tiếng Việt trên Internet thật sự có bao nhiêu token?
Theo thống kê chính thức từ hai dự án thu thập mở lớn nhất toàn cầu đến 2025–2026:
- **FineWeb-2 (`vie_Latn`):** `50,89 tỷ token` (`61,06 triệu` văn bản, `121,19 GB` nén / `319,83 GB` giải nén — đã khử trùng toàn cục trên toàn bộ các đợt Common Crawl).
- **HPLT v1.2–v3.0 (`vi`):** `54 GB` nén sau lọc & khử trùng (`~40,1 triệu` văn bản; phần lớn giao cắt với FineWeb-2, bổ sung thêm khoảng `10–15B` token độc nhất).
- **FinePDFs (`vie_Latn`) + Wikipedia VI (`~250M` tok) + sách mở/giáo trình:** khoảng `5–15B` token bổ sung.
- **Kết luận thực tế:** Toàn bộ kho tiếng Việt tự nhiên độc nhất trên Trái Đất hiện chỉ vào khoảng **`~65B – 100B` token** — nhỏ hơn `36.000B` tới **`400 – 550 lần`**.

### 1.3. Meiiie-350M có cần `36.000B` không?
**Không.** Với một mô hình **350M thuần Việt**:
- Mốc Chinchilla tối ưu compute là `7B` token (`20 tok/param`).
- Vùng "overtraining chín muồi" thực dụng cho 350M (dựa trên kinh nghiệm SmolLM / OLMo / MobileLLM) nằm trong khoảng **`20B – 50B` token tinh lọc mật độ cao** (kết hợp `70%` tiếng Việt tự nhiên thật + `30%` dữ liệu viết lại đa góc nhìn kiểu `Active Reading` / `FinePhrase`, cộng thêm `On-Policy Distillation`).
- Con số `20B – 50B` **nằm hoàn toàn trong giới hạn có thật của kho tiếng Việt**, và Chặng 6B (`5.46B`) mới đi được ~15–25% chặng đường này.

---

## 2. Thú nhận thẳng thắn: Lỗ hổng dữ liệu hiện tại của Meiiie

Nhận định của chủ dự án là **chính xác 100%**. Hiện tại Meiiie **CHƯA CÓ** hệ thống lưu trữ kho dữ liệu dài hạn và **CHƯA CÓ** sổ cái khử trùng xuyên chặng:

1. **Hạ tầng cục bộ không đủ sức chứa:**
   - Ổ `C:` chỉ còn `37,2 GB` trống; ổ `D:` còn `120,6 GB` trống.
   - Hiện chỉ lưu bộ nền gốc `data/vietnamese_curated_postfilter_v3_3_exact_dedup_v1/` (~1.96B token cũ).
2. **Các shard Chặng 6A (+2.0B) và 6B (+1.5B) đang mang tính "dùng 1 lần rồi bỏ":**
   - Được stream và đóng gói trực tiếp trên `/content/` của VM Colab rồi mất trắng khi tắt VM.
   - Tránh lặp giữa 6A và 6B hiện chỉ dựa vào mẹo thủ công (`shard 0..7` vs `shard 8..15` của `fineweb2`, `skip_docs=200` cho `finepdfs`).
3. **3 rủi ro chắc chắn sẽ bùng nổ ở Chặng 7, 8, 9 nếu không xây Sổ Cái ngay:**
   - **Vòng lặp ngầm (Silent Multi-Epoch Cliff):** Trùng lặp chéo giữa `FineWeb-2 ↔ HPLT 3.0 ↔ FinePDFs` (vốn cùng đào từ Common Crawl/web Việt) khiến mô hình lặp vượt ngưỡng 4 epoch mà ta không hề hay biết (định luật Muennighoff).
   - **Mù truy vết (Zero Data Provenance):** Khi mô hình phát sinh lỗi hành vi (như câu *"mình là Khánh Vân"* vừa gặp trên production), không thể truy ngược được văn bản nguồn từ shard nào, chặng nào.
   - **Lãng phí CU lặp lại:** Chặng 6B tốn `92 phút` đóng gói trên máy A100 (~18 CU) nhưng không lưu lại tệp `.bin` nén để tái sử dụng cho các thử nghiệm ablation hoặc thế hệ Meiiie v4!

---

## 3. Chuẩn SOTA Quản Trị Dữ Liệu Pretraining (12/2026)

Tổng hợp từ **AllenAI Dolma & OLMo 2/3**, **HuggingFace Datatrove & FineWeb-2**, **LSHBloom (2024–2026)**, và **MosaicML LitData**:

1. **Kho Bất Biến WORM (Write-Once, Read-Many):**
   - Không bao giờ sửa đè dữ liệu thô hoặc shard đã dùng. Mỗi đợt đóng gói xuất ra một thư mục bất biến có mã phiên bản (`stage6b_vn_edu_v1`), kèm `manifest.json` (nguồn, revision HF, bộ lọc, tỷ lệ từ chối, SHA-256).
2. **Khử Trùng Xuyên Chặng & Xuyên Nguồn bằng `LSHBloom` (Persistent Bloom Filter):**
   - Thay vì giữ hàng trăm GB bảng băm MinHashLSH trên RAM/ổ cứng, chuẩn mới (`LSHBloom`) lưu các dải LSH vào **mảng bit Bloom Filter bền vững** (`seen_exact.bloom` + `seen_minhash.bloom`).
   - Với **100 triệu văn bản tiếng Việt** (~toàn bộ Internet Việt Nam!), một bộ Bloom Filter với tỷ lệ dương tính giả `< 0.1%` (và **0% âm tính giả** — không bao giờ lọt bản trùng thật!) chỉ nặng **`~150–250 MB`**.
   - Mỗi chặng mới chỉ cần tải 1 tệp Bloom `~200 MB`, lọc O(1) mọi văn bản đã học từ Chặng 1 đến Chặng N (kể cả trùng chéo giữa FineWeb-2 và HPLT!), rồi ghi đè phiên bản Bloom mới (`bloom_after_stage7.bin`).
3. **Sổ Cái Dữ Liệu Trong Git (`data/DATA_LEDGER.json`) + Cách Ly Đề Thi (`eval_quarantine.bin`):**
   - Mọi shard đã từng cho Meiiie ăn (từ Chặng 1 → Chặng N) đều phải có 1 bản ghi bắt buộc trong `data/DATA_LEDGER.json` (ID, vị trí lưu trữ trên R2/HF, số token, chính sách epoch, chặng đã dùng, chữ ký SHA-256).
4. **Hạ tầng lưu trữ sẵn có của chính dự án Meiiie (chi phí cực thấp):**
   - **Cloudflare R2 (đã kích hoạt sẵn trên tài khoản `a7cec31eaddd4eb5858167c4aa7d0bca`, hiện có 4 bucket):**
     - Miễn phí 10 GB đầu, sau đó chỉ **`$0.015 / GB / tháng`** và **`$0` phí tải ra (egress)**!
     - `1.5B` token `uint16` nén `zstd` ≈ **`2.0 GB`** (`$0.03/tháng`).
     - Toàn bộ `50B` token chín muồi cho Meiiie 350M/v4 ≈ **`65–70 GB`** nén = **`~$0.90/tháng` (~23.000đ/tháng)**, tải thẳng vào A100/Colab với tốc độ cloud!
   - **Hugging Face Private Datasets (`$0` miễn phí):** Dự phòng/lưu bản sạch cho các tập SFT, ActiveReading, Bloom Filter & Manifest.
   - **Quy tắc tiết kiệm CU:** Tách hẳn bước **Đóng gói & Lọc dữ liệu (CPU rẻ / máy cục bộ hoặc Colab CPU 0.1 CU/h)** ra khỏi bước **Huấn luyện GPU (A100 ~12 CU/h)**! Không bao giờ để A100 nằm chờ 92 phút đóng gói dữ liệu như Chặng 6B nữa!

---

## 4. Hành động cụ thể ngay sau Chặng 6B (không ảnh hưởng run đang chạy)

1. **Trước khi tắt VM A100 Chặng 6B:** Nén `zstd` tệp `/content/meiiie_stage6b/stage6b_vn_edu_1b5/train_shard_000.bin` (~`2.0 GB`) + `eval_stage6.bin` + `manifest.json` và đẩy thẳng vào **bucket Cloudflare R2 mới `meiiie-corpus-vault`** (không bỏ phí 92 phút đóng gói!).
2. **Xây `meiiie/data_ledger.py` + `data/DATA_LEDGER.json`:**
   - Khởi tạo **Persistent Exact + LSHBloom Filter** quét lại toàn bộ dữ liệu gốc Chặng 1–5 + Chặng 6B, ghi ra `seen_v1.bloom` lưu trên R2/HF.
   - Mọi script đóng gói từ Chặng 7 trở đi bắt buộc đọc `seen_vN.bloom`, cập nhật `seen_v(N+1).bloom` và ghi sổ `DATA_LEDGER.json`.
3. **Tách dây chuyền CPU vs GPU:** Đóng gói shard Chặng 7 (`VN-Edu` + `VN-ActiveReading`) trên CPU rẻ / lưu sẵn lên R2 `meiiie-corpus-vault`, tới khi bấm chạy A100 chỉ việc tải shard nén về trong **~30 giây** rồi vắt 100% GPU ngay từ phút đầu!
