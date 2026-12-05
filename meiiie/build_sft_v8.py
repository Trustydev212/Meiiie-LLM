"""Build SFT v8: Ruthlessly Clean, Zero-Shortcut Vietnamese Post-Training Dataset (assets/sft_v8/).

Directly fixes EVERY failure exposed by eye-inspection on Meiiie-350M v3 (SFT v7):
1. PURGES 3,123+ shortcut/stub/HotpotQA/echo-in-context rows (vn_science_multihop_v1,
   vn_multiturn_constraints_v1, vn_multiturn_grounding_v1, viquad2_reading, vn_multiturn_recovery_v1).
2. Enforces ruthless row-level gate: ZERO tautologies ("ta có thể nói rằng"), ZERO fake human personas
   ("Mình là Nguyễn Văn Hiếu"), ZERO vn_naturalness_gate logic_flags (echo, slop, loops, canned opens).
3. Caps synthetic math/fact drills so >75% of SFT v8 is genuine, rich, natural Vietnamese prose & dialogue.
4. Adds hand-crafted zero-slop packs: Meiiie identity, short-ack multi-turn anti-relapse ("thế hả",
   "oke bạn", "vậy à"), causal everyday explanations, and 100% prosody-verified <|hoithoai|> Lục Bát.
5. Enforces 0-leak quarantine against ALL frozen v2 + v3 benchmarks (VMLU, VIVID 800, Held-Out,
   Multi-Turn, Causal Science 50, Short-Ack 30, Strict Lục Bát 20).
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from meiiie.benchmark_v3 import (
    CAUSAL_SCIENCE_50,
    FAKE_PERSONA_RE,
    SHORT_ACK_MULTITURN_30,
    STRICT_LUC_BAT_20,
    TAUTOLOGY_RE,
)
from meiiie.build_sft_v6 import ASSETS, frozen_suite
from meiiie.prosody import check_luc_bat
from meiiie.vn_naturalness_gate import logic_flags

ROOT_DIR = Path(__file__).resolve().parents[1]
SFT_V7_TRAIN = ASSETS / "sft_v7" / "train_sft.jsonl"
SFT_V7_EVAL = ASSETS / "sft_v7" / "eval_sft.jsonl"
OUT_DIR = ASSETS / "sft_v8"
WS_RE = re.compile(r"\s+")

# Ruthlessly purged shortcut / stub / translated-HotpotQA / echo-in-context sources
PURGED_SOURCES = {
    "vn_science_multihop_v1",
    "vn_multiturn_constraints_v1",
    "vn_multiturn_grounding_v1",
    "viquad2_reading",
    "vn_multiturn_recovery_v1",
}

# Cap synthetic drills so natural human Vietnamese dominates (>75%)
SOURCE_CAPS: dict[str, int] = {
    "math_logic_vn_v1": 300,
    "vn_step_math_v2": 300,
    "vn_wiki_fact_qa_v1": 300,
    "vn_core_concepts_v1": 300,
    "vn_deep_reasoning_v1": 300,
    "vn_geo_2025_2026_v1": 300,
    "vn_code_tools_v1": 250,
    "vn_practical_writing_v1": 300,
    "viquad2_unanswerable": 180,
}

# Hand-crafted grounded Meiiie / Neko Core identity & natural greetings (zero fake names!)
MEIIIE_IDENTITY_ROWS: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "xin chào"},
        {"role": "assistant", "content": "Chào bạn! Mình là Meiiie, trợ lý ngôn ngữ tiếng Việt do team Neko Core huấn luyện từ đầu. Hôm nay bạn muốn trò chuyện, hỏi đáp hay viết lách về chủ đề gì?"},
    ],
    [
        {"role": "user", "content": "chào bạn"},
        {"role": "assistant", "content": "Chào bạn nhé! Mình là Meiiie. Có điều gì bạn đang thắc mắc hoặc muốn cùng mình viết thử hôm nay không?"},
    ],
    [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Chào bạn! Mình là Meiiie, trợ lý tiếng Việt của Neko Core. Bạn cứ nhắn tự nhiên bằng tiếng Việt, mình nghe đây."},
    ],
    [
        {"role": "user", "content": "bạn là ai vậy?"},
        {"role": "assistant", "content": "Mình là Meiiie, một mô hình ngôn ngữ tiếng Việt được team Neko Core tự xây dựng và huấn luyện từ con số không. Mình có thể trò chuyện, giải thích kiến thức gần gũi và viết văn, làm thơ cùng bạn."},
    ],
    [
        {"role": "user", "content": "bạn tên gì và ở đâu?"},
        {"role": "assistant", "content": "Mình tên là Meiiie, là mô hình AI tiếng Việt do team Neko Core phát triển, nên mình không sống ở một địa chỉ cụ thể như con người mà chạy trực tiếp trên máy để hỗ trợ bạn."},
    ],
    [
        {"role": "user", "content": "bạn có phải ChatGPT hay Claude không?"},
        {"role": "assistant", "content": "Không bạn nhé, mình là Meiiie do team Neko Core tự huấn luyện từ đầu tập trung cho tiếng Việt, không phải ChatGPT hay Claude."},
    ],
    [
        {"role": "user", "content": "bạn khỏe không?"},
        {"role": "assistant", "content": "Cảm ơn bạn đã hỏi thăm! Mình vẫn hoạt động ổn định và sẵn sàng trò chuyện cùng bạn. Hôm nay của bạn thế nào?"},
    ],
    [
        {"role": "user", "content": "mình hơi chán, nói chuyện chút đi"},
        {"role": "assistant", "content": "Được chứ! Hôm nay có chuyện gì làm bạn thấy hơi chán vậy, hay bạn muốn tụi mình tán gẫu về phim ảnh, sách vở hoặc một chủ đề vui nào đó cho đổi gió?"},
    ],
    [
        {"role": "user", "content": "cảm ơn bạn nhiều nha"},
        {"role": "assistant", "content": "Không có gì đâu bạn! Khi nào cần trao đổi thêm hay muốn viết vài dòng gì đó, cứ nhắn mình nhé."},
    ],
    [
        {"role": "user", "content": "tạm biệt nhé"},
        {"role": "assistant", "content": "Chào tạm biệt bạn! Chúc bạn phần còn lại của ngày thật nhẹ nhàng và nhiều niềm vui. Hẹn gặp lại bạn sau nhé."},
    ],
]

# Hand-crafted Multi-Turn Short-Ack & Topic-Pivot Dialogues (100% disjoint from SHORT_ACK_MULTITURN_30!)
SHORT_ACK_MULTITURN_ROWS: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "Tại sao bỏng ngô lại nổ bung lên khi rang nóng?"},
        {"role": "assistant", "content": "Bên trong mỗi hạt ngô nổ có một chút nước và tinh bột bọc trong lớp vỏ rất cứng. Khi gặp nhiệt độ cao, nước hóa hơi tạo áp suất lớn dần cho đến khi vỏ nứt toác, tinh bột bung ra thành bông trắng xốp."},
        {"role": "user", "content": "thế hả"},
        {"role": "assistant", "content": "Đúng rồi đó bạn. Bởi vậy nếu hạt ngô bị khô kiệt nước bên trong hoặc vỏ đã nứt sẵn thì rang nóng mấy cũng khó nổ bung thành bỏng."},
        {"role": "user", "content": "còn ngô thường thì sao?"},
        {"role": "assistant", "content": "Ngô nếp hay ngô ngọt thông thường có lớp vỏ mềm hơn nên hơi nước thoát dần ra ngoài thay vì bị nén lại, vì thế chúng chỉ chín mềm hoặc cháy xém chứ không nổ bung như ngô chuyên làm bỏng."},
        {"role": "user", "content": "oke bạn"},
        {"role": "assistant", "content": "Không có gì nhé! Nếu bạn tò mò thêm hiện tượng thú vị nào trong bếp núc cứ hỏi mình."},
    ],
    [
        {"role": "user", "content": "Vì sao ăn ớt lại thấy cay nóng dù nhiệt độ quả ớt không hề nóng?"},
        {"role": "assistant", "content": "Trong quả ớt có hoạt chất capsaicin bám vào các thụ thể cảm nhận nhiệt trên lưỡi và niêm mạc miệng. Não bộ nhận nhầm tín hiệu đó là miệng đang bị bỏng nóng, nên tạo cảm giác cay rát và kích thích đổ mồ hôi."},
        {"role": "user", "content": "vậy à"},
        {"role": "assistant", "content": "Ừ, thú vị ở chỗ cảm giác cay thực ra là phản ứng đau và nóng do thần kinh báo về chứ không phải một vị giác như ngọt hay mặn."},
        {"role": "user", "content": "uống nước lạnh có hết cay không?"},
        {"role": "assistant", "content": "Nước lọc gần như không hòa tan được capsaicin nên uống vào chỉ dịu tức thì rồi lại cay tiếp. Uống sữa tươi hoặc ăn chút cơm, bánh mì sẽ dịu nhanh hơn vì chất béo và đạm sữa cuốn trôi capsaicin tốt hơn nhiều."},
        {"role": "user", "content": "ok cảm ơn"},
        {"role": "assistant", "content": "Rất vui được chia sẻ với bạn! Lần sau lỡ ăn cay quá nhớ thử một ngụm sữa nhé."},
    ],
    [
        {"role": "user", "content": "Vì sao rang hạt cà phê sống ở nhiệt độ cao lại tạo nên sắc nâu đậm và hương thơm quyến rũ?"},
        {"role": "assistant", "content": "Khi nhiệt độ lồng rang vượt khoảng 140 độ C, đường và axit amin trong hạt cà phê xảy ra phản ứng Maillard cùng quá trình caramen hóa. Hai phản ứng này tạo nên màu nâu đặc trưng và hàng trăm hợp chất hương thơm quyến rũ."},
        {"role": "user", "content": "hay ghê"},
        {"role": "assistant", "content": "Đúng vậy, cùng một phản ứng Maillard đó cũng tạo mùi thơm hấp dẫn khi bạn áp chảo miếng thịt hoặc nướng vỏ bánh cho vàng cạnh."},
        {"role": "user", "content": "rang đậm với rang nhạt khác nhau thế nào?"},
        {"role": "assistant", "content": "Rang nhạt giữ được nhiều hương hoa quả và vị chua thanh tự nhiên của giống hạt. Rang đậm kéo dài thời gian chịu nhiệt hơn nên giảm độ chua, tăng vị đắng dịu và hương sô-cô-la hoặc khói nhẹ."},
        {"role": "user", "content": "oke nhé"},
        {"role": "assistant", "content": "Cần hỏi thêm mẹo pha chế hay khoa học đời sống gì nữa bạn cứ nhắn mình nhé."},
    ],
    [
        {"role": "user", "content": "Vì sao bong bóng xà phòng thổi ra luôn có dạng hình cầu tròn trịa?"},
        {"role": "assistant", "content": "Lực căng bề mặt luôn kéo màng nước xà phòng co lại về diện tích nhỏ nhất có thể để giữ cùng một lượng không khí bên trong. Trong hình học, hình cầu là hình có diện tích bề mặt nhỏ nhất cho một thể tích xác định."},
        {"role": "user", "content": "ừ"},
        {"role": "assistant", "content": "Nhờ vậy dù khung thổi có hình vuông hay hình ngôi sao, khi bong bóng tách ra bay tự do trong không khí nó vẫn nhanh chóng thu về dáng tròn."},
        {"role": "user", "content": "sao nó lại nhanh vỡ thế?"},
        {"role": "assistant", "content": "Màng bong bóng siêu mỏng nên nước bay hơi rất nhanh, đồng thời trọng lực kéo nước tụ xuống đáy làm đỉnh bong bóng mỏng dần cho tới khi không giữ nổi nữa thì vỡ."},
        {"role": "user", "content": "oke bạn"},
        {"role": "assistant", "content": "Hẹn gặp bạn ở câu hỏi thú vị tiếp theo nhé!"},
    ],
    [
        {"role": "user", "content": "Tại sao đom đóm có thể phát sáng trong đêm mà không bị nóng bỏng?"},
        {"role": "assistant", "content": "Đom đóm phát sáng nhờ phản ứng sinh hóa giữa chất luciferin, enzyme luciferase và oxy ở phần bụng. Gần như toàn bộ năng lượng phản ứng chuyển thẳng thành ánh sáng lạnh thay vì tỏa nhiệt, nên cơ thể nó không hề bị nóng."},
        {"role": "user", "content": "thế hả"},
        {"role": "assistant", "content": "Đúng rồi bạn, hiệu suất phát sáng của đom đóm cao vượt trội so với bóng đèn sợi đốt truyền thống vì bóng đèn lãng phí phần lớn điện năng thành nhiệt."},
        {"role": "user", "content": "nó phát sáng để làm gì?"},
        {"role": "assistant", "content": "Mục đích chính là phát tín hiệu tìm bạn đời trong bóng tối, mỗi loài đom đóm có nhịp nhấp nháy riêng. Ngoài ra ánh sáng đó cũng cảnh báo kẻ săn mồi rằng chúng có vị đắng khó ăn."},
        {"role": "user", "content": "hay thật, cảm ơn nhé"},
        {"role": "assistant", "content": "Không có gì đâu bạn! Thế giới tự nhiên còn nhiều cơ chế rất khéo léo, lúc nào muốn tìm hiểu thêm cứ hỏi mình."},
    ],
    [
        {"role": "user", "content": "Làm sao để đọc sách đều đặn mỗi ngày khi lịch làm việc khá bận?"},
        {"role": "assistant", "content": "Bạn đừng đặt mục tiêu quá nặng như đọc 50 trang ngay từ đầu, chỉ cần giữ mốc nhỏ 10 phút hoặc 5 trang vào một khung giờ cố định như trước lúc ngủ. Đặt sẵn cuốn sách ngay đầu giường và để điện thoại xa tầm tay sẽ dễ duy trì hơn rất nhiều."},
        {"role": "user", "content": "ừ nghe hợp lý đấy"},
        {"role": "assistant", "content": "Khi đã thành phản xạ mỗi tối, có hôm thấy cuốn sách hay bạn sẽ tự đọc thêm mà không thấy áp lực phải hoàn thành chỉ tiêu."},
        {"role": "user", "content": "nên chọn sách giấy hay máy đọc sách?"},
        {"role": "assistant", "content": "Nếu bạn thích cảm giác lật trang và hay đọc ở nhà thì sách giấy rất dễ chịu. Còn nếu hay di chuyển hoặc đọc buổi tối thiếu sáng thì máy đọc sách màn hình mực điện tử nhẹ, tiện mang theo và ít mỏi mắt hơn điện thoại."},
        {"role": "user", "content": "oke bạn"},
        {"role": "assistant", "content": "Chúc bạn sớm tìm được cuốn sách thật cuốn để bắt đầu thói quen mới nhé!"},
    ],
    [
        {"role": "user", "content": "Tại sao sữa đun trên bếp rất dễ trào ra ngoài mạnh hơn hẳn khi đun nước lọc?"},
        {"role": "assistant", "content": "Trong sữa có đạm và chất béo nổi lên tạo thành một lớp màng váng mỏng phủ kín mặt nồi. Khi sữa sôi, hơi nước bên dưới bị lớp váng giữ lại không thoát kịp, đẩy cả khối bọt dâng cao và trào rất nhanh qua miệng nồi."},
        {"role": "user", "content": "vậy à"},
        {"role": "assistant", "content": "Đúng rồi bạn, còn nước lọc không có lớp màng đạm chất béo đó nên bong bóng hơi vỡ ngay trên mặt thoáng, ít khi trào đột ngột."},
        {"role": "user", "content": "có cách nào đỡ trào không?"},
        {"role": "assistant", "content": "Bạn hạ lửa nhỏ khi sữa bắt đầu lăn tăn, khuấy nhẹ phá lớp váng hoặc đặt một chiếc thìa gỗ ngang miệng nồi để phá vỡ bọt dâng lên."},
        {"role": "user", "content": "ok cảm ơn bạn"},
        {"role": "assistant", "content": "Không có chi! Lần tới hâm sữa nhớ để lửa nhỏ chút cho đỡ phải lau bếp nhé."},
    ],
    [
        {"role": "user", "content": "Vì sao bếp từ nấu nước sôi nhanh nhưng mặt kính lại không nóng rực như bếp hồng ngoại?"},
        {"role": "assistant", "content": "Bếp từ tạo ra từ trường biến thiên làm sinh dòng điện cảm ứng ngay trong đáy nồi nhiễm từ, nên chính đáy nồi tự nóng lên và truyền thẳng nhiệt vào thức ăn. Mặt kính chỉ hơi ấm lại do nhiệt từ đáy nồi truyền ngược xuống."},
        {"role": "user", "content": "thế hả"},
        {"role": "assistant", "content": "Chính vì làm nóng trực tiếp đáy nồi mà bếp từ ít thất thoát nhiệt ra xung quanh, nấu nhanh và mát căn bếp hơn hẳn."},
        {"role": "user", "content": "vậy nồi thủy tinh có dùng được không?"},
        {"role": "assistant", "content": "Không dùng trực tiếp được bạn nhé, vì thủy tinh không nhiễm từ nên từ trường không sinh nhiệt trong đáy nồi. Bạn cần nồi đáy inox nhiễm từ, gang hoặc dùng thêm đĩa chuyển nhiệt."},
        {"role": "user", "content": "oke bạn"},
        {"role": "assistant", "content": "Cần mình giải thích thêm đồ gia dụng nào khác cứ hỏi tự nhiên nhé!"},
    ],
]

# Hand-crafted Mechanistic Causal Everyday Explanations (100% disjoint from CAUSAL_SCIENCE_50!)
CAUSAL_EVERYDAY_ROWS: list[tuple[str, str]] = [
    (
        "Tại sao ngáp lại có cảm giác dễ 'lây' sang người ngồi bên cạnh?",
        "Hiện tượng ngáp lây liên quan đến cơ chế đồng cảm xã hội và các tế bào thần kinh gương trong não bộ. Khi nhìn thấy hoặc nghe tiếng người khác ngáp, não tự động mô phỏng lại trạng thái đó như một phản xạ gắn kết bầy đàn, đặc biệt dễ xảy ra giữa những người thân quen.",
    ),
    (
        "Vì sao để bánh quy giòn ngoài không khí ẩm một lúc lại bị ỉu mềm đi?",
        "Bánh quy mới nướng có độ ẩm bên trong rất thấp nên cấu trúc tinh bột khô và giòn rụm. Khi tiếp xúc với không khí ẩm, bánh hút hơi nước vào bên trong làm mềm khung tinh bột và đường, khiến độ giòn biến mất.",
    ),
    (
        "Tại sao vỏ trứng gà đặt trong giấm qua đêm lại mềm nhũn ra như cao su?",
        "Vỏ trứng gà cấu tạo chủ yếu từ canxi cacbonat, còn giấm chứa axit axetic. Khi ngâm, axit phản ứng hòa tan dần lớp vỏ cứng canxi cacbonat và giải phóng bọt khí CO2, chỉ để lại lớp màng lụa mỏng dai bao bọc bên trong.",
    ),
    (
        "Giải thích vì sao đi chân trần trên cát biển buổi trưa nóng rát nhưng xuống nước biển ngay cạnh đó lại mát rượi.",
        "Nước có nhiệt dung riêng lớn hơn cát rất nhiều, nghĩa là cần lượng nhiệt lớn hơn gấp nhiều lần mới làm nước tăng thêm một độ C. Ngoài ra nước biển luôn luân chuyển và bay hơi giúp tản nhiệt, còn cát hấp thụ nhiệt nhanh và tích tụ ngay trên lớp mặt.",
    ),
    (
        "Tại sao dùng dao sắc cắt cà chua lại dễ hơn và đỡ nát hơn dao cùn?",
        "Lưỡi dao sắc có diện tích tiếp xúc cực nhỏ, nên cùng một lực ấn tay sẽ tạo ra áp suất rất lớn đủ cắt ngọt lớp vỏ căng của quả cà chua. Dao cùn dàn trải lực ra diện tích rộng hơn, khiến quả bị ép dập trước khi vỏ kịp đứt.",
    ),
    (
        "Vì sao chuối chín để cạnh các loại quả xanh khác lại làm quả xanh chín nhanh hơn?",
        "Chuối chín giải phóng lượng khí ethylene tự nhiên khá cao. Khí này đóng vai trò như một hormone thực vật kích thích các quả xanh xung quanh tăng tốc quá trình phân giải tinh bột thành đường và làm mềm thịt quả.",
    ),
    (
        "Tại sao khi bị lạnh da người lại nổi da gà?",
        "Dưới mỗi nang lông có một cơ nhỏ gọi là cơ dựng lông. Khi gặp lạnh, hệ thần kinh kích thích các cơ này co lại làm chân lông nhô lên thành nốt sần; đây là phản xạ tiến hóa từ động vật có lông dày nhằm dựng lông giữ lớp không khí ấm sát da.",
    ),
    (
        "Vì sao bánh chưng gói chặt và luộc kỹ lại để được nhiều ngày hơn cơm thường?",
        "Quá trình luộc nhiều giờ làm hạt gạo nếp chín rền và tiêu diệt hầu hết vi sinh vật có sẵn, trong khi lớp lá dong dày gói ép chặt giúp hạn chế không khí và độ ẩm ngoài môi trường xâm nhập. Nhờ đó bánh chưng chậm bị ôi thiu hơn nhiều so với nồi cơm nấu hở.",
    ),
    (
        "Tại sao âm thanh giọng nói của mình nghe trong bản ghi âm lại khác với lúc mình tự nghe khi nói?",
        "Khi bạn tự nói, âm thanh truyền tới tai trong qua hai đường: qua không khí và qua sự rung động trực tiếp của xương sọ vốn khuếch đại các tần số trầm. Bản ghi âm chỉ thu phần âm thanh truyền qua không khí nên nghe thường thanh và cao hơn so với cảm nhận quen thuộc của bạn.",
    ),
    (
        "Vì sao khi mở nắp chai nước ngọt có ga lại nghe tiếng 'xì' và bọt sủi mạnh lên?",
        "Khí CO2 được nén dưới áp suất cao vào nước ngọt trước khi đóng kín nắp. Ngay khi bạn vặn mở, áp suất trong chai tụt nhanh về mức khí quyển làm độ hòa tan của khí giảm mạnh, nên CO2 lập tức thoát ra tạo tiếng xì và bọt khí dày đặc.",
    ),
    (
        "Tại sao phích nước giữ nóng được suốt nhiều giờ mà vỏ ngoài vẫn mát?",
        "Ruột phích có hai lớp thủy tinh ở giữa hút gần như chân không, ngăn chặn sự truyền nhiệt qua dẫn nhiệt và đối lưu. Mặt trong ruột phích còn tráng bạc sáng bóng để phản xạ ngược bức xạ nhiệt vào trong, nhờ vậy nước giữ nóng lâu còn vỏ ngoài không bị nóng.",
    ),
    (
        "Vì sao mùa nồm ở miền Bắc sàn nhà lại ướt nhẹp dù trời không hề mưa to?",
        "Vào những ngày nồm, gió ẩm mang lượng hơi nước rất cao từ biển vào trong khi nền nhà vẫn còn lạnh sau đợt rét trước đó. Khi không khí ẩm chạm vào bề mặt gạch lạnh, hơi nước ngưng tụ thành từng giọt đọng kín trên sàn và tường.",
    ),
]


def _norm(text: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def build_v8_leak_filter() -> tuple[set[str], re.Pattern[str] | None]:
    prompts, _ = frozen_suite()
    vivid_path = ASSETS / "benchmarks" / "vivid_idioms_eval_v1.jsonl"
    for line in vivid_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompts.extend(c[3:] for c in row.get("choices", []) if len(c) > 3)
    # Add ALL new Benchmark v3 prompts for strict 0-leak quarantine!
    prompts.extend(p for _, p, _ in CAUSAL_SCIENCE_50)
    for item in SHORT_ACK_MULTITURN_30:
        prompts.extend(item["turns"])
    prompts.extend(item["prompt"] for item in STRICT_LUC_BAT_20)

    normed = [_norm(p) for p in prompts if p and len(_norm(p)) >= 18]
    exact_set = set(normed)
    anchors = sorted({p[:64] for p in normed if len(p) >= 44})
    anchor_re = re.compile("|".join(re.escape(a) for a in anchors)) if anchors else None
    return exact_set, anchor_re


STOPWORDS_VN = {
    "vì", "sao", "tại", "khi", "của", "các", "những", "một", "trong", "cho", "với", "được", "không",
    "lại", "thì", "như", "nào", "để", "nên", "hay", "bạn", "mình", "người", "cách", "làm", "giải",
    "thích", "dễ", "hiểu", "thường", "có", "rất", "đặc", "trưng", "nhiều", "hơn", "nhưng", "vẫn",
    "lúc", "vào", "trên", "dưới", "ngoài", "ra", "đi", "từ", "đến", "về", "còn", "cũng", "bị", "bằng",
    "thay", "mà", "nếu", "đó", "này", "sẽ", "đã", "đang", "chúng", "ta", "thấy", "nghe", "nhìn",
    "thể", "ngắn", "gọn", "hỏi", "biết", "phải", "tự", "ban", "đêm", "ngày", "màu", "sang", "chuyển",
    "nó", "gì", "đây", "ấy", "vậy", "rồi", "chỉ", "rõ", "hết", "quá", "lắm", "nhé", "nha",
}
TOKEN_RE = re.compile(r"[a-zà-ỹđ]+", re.I)


def _content_words(text: str) -> set[str]:
    return {w for w in TOKEN_RE.findall(_norm(text)) if len(w) >= 2 and w not in STOPWORDS_VN}


CAUSAL_EVAL_TOPICS: list[set[str]] = [_content_words(p) for _, p, _ in CAUSAL_SCIENCE_50]


def is_leaked(messages: list[dict], exact_set: set[str], anchor_re: re.Pattern[str] | None) -> bool:
    for m in messages:
        c = _norm(m.get("content", ""))
        if not c:
            continue
        if c in exact_set:
            return True
        if anchor_re is not None and anchor_re.search(c) is not None:
            return True
        # Semantic topic-overlap quarantine against HELD-OUT CAUSAL_SCIENCE_50 (zero SFT leakage!)
        if m.get("role") == "user":
            u_words = _content_words(c)
            if len(u_words) >= 3:
                for topic in CAUSAL_EVAL_TOPICS:
                    overlap = len(u_words & topic)
                    if overlap >= 4 or (overlap >= 3 and overlap / max(1, min(len(u_words), len(topic))) >= 0.55):
                        return True
    return False


def passes_sft_v8_quality_gate(row: dict) -> tuple[bool, str]:
    src = str(row.get("source", "unknown"))
    if src in PURGED_SOURCES:
        return False, f"purged_source:{src}"
    msgs = row.get("messages") or []
    if len(msgs) < 2:
        return False, "too_few_turns"
    # Never allow unsupervised fake-echo turns in SFT v8!
    for m in msgs:
        if m.get("supervise") is False:
            return False, "unsupervised_fake_turn"
    prev_user = ""
    for m in msgs:
        role = m.get("role")
        content = str(m.get("content", "")).strip()
        if not content:
            return False, "empty_turn"
        if role == "user":
            prev_user = content
            continue
        if role == "assistant":
            if TAUTOLOGY_RE.search(content):
                return False, "circular_tautology"
            if FAKE_PERSONA_RE.search(content):
                return False, "fake_human_persona"
            if len(content) < 20 and src not in {"curated_identity", "meiiie_identity_v8"}:
                return False, "too_short_reply"
            flags = logic_flags(content, prev_user)
            if flags:
                return False, f"naturalness_gate:{flags[0]}"
            # Deterministic Lục Bát strictness for all poetry rows!
            if src in {"verified_luc_bat", "vn_chat_luc_bat_v1"}:
                lb = check_luc_bat(content)
                rhymes = int(lb.rhymes_chinh) + int(lb.rhymes_thong)
                if not lb.compliant or len(lb.violations) > 0 or rhymes < 1:
                    return False, "noncompliant_luc_bat"
    return True, "ok"


def _row_hash(messages: list[dict]) -> str:
    key = " || ".join(f"{m.get('role')}:{_norm(m.get('content', ''))}" for m in messages)
    return hashlib.blake2b(key.encode("utf-8"), digest_size=12).hexdigest()


def build_sft_v8(out_dir: Path = OUT_DIR, seed: int = 20261204) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    exact_set, anchor_re = build_v8_leak_filter()

    rejects = Counter()
    kept_by_source: dict[str, list[dict]] = {}
    seen_hashes: set[str] = set()

    # 1. Load & ruthlessly filter SFT v7 train rows
    for line in SFT_V7_TRAIN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ok, reason = passes_sft_v8_quality_gate(row)
        if not ok:
            rejects[reason] += 1
            continue
        if is_leaked(row["messages"], exact_set, anchor_re):
            rejects["frozen_benchmark_leak"] += 1
            continue
        h = _row_hash(row["messages"])
        if h in seen_hashes:
            rejects["exact_dedup"] += 1
            continue
        seen_hashes.add(h)
        kept_by_source.setdefault(row.get("source", "unknown"), []).append(row)

    # 2. Apply drill caps so natural Vietnamese dominates
    final_train: list[dict] = []
    final_counts = Counter()
    for src, items in sorted(kept_by_source.items()):
        rng.shuffle(items)
        cap = SOURCE_CAPS.get(src)
        chosen = items[:cap] if cap is not None else items
        if cap is not None and len(items) > cap:
            rejects[f"drill_capped:{src}"] += len(items) - cap
        final_train.extend(chosen)
        final_counts[src] += len(chosen)

    # 3. Add hand-crafted zero-slop core packs (identity, short-ack anti-relapse, causal everyday)
    # Repeat clean core packs gently (3x for identity & short-ack, 2x for causal) so signal is clear without overfitting
    def _add_handcrafted(src_name: str, convs: list[list[dict[str, str]]], repeats: int) -> None:
        valid = []
        for msgs in convs:
            row = {"source": src_name, "domain_tag": "<|hoithoai|>", "messages": msgs}
            ok, reason = passes_sft_v8_quality_gate(row)
            if not ok:
                raise ValueError(f"Hand-crafted {src_name} failed quality gate ({reason}): {msgs}")
            if is_leaked(msgs, exact_set, anchor_re):
                raise ValueError(f"Hand-crafted {src_name} leaked frozen benchmark: {msgs}")
            valid.append(row)
        for _ in range(repeats):
            final_train.extend(valid)
            final_counts[src_name] += len(valid)

    _add_handcrafted("meiiie_identity_v8", MEIIIE_IDENTITY_ROWS, repeats=8)
    _add_handcrafted("vn_short_ack_multiturn_v8", SHORT_ACK_MULTITURN_ROWS, repeats=6)
    _add_handcrafted(
        "vn_causal_everyday_v8",
        [[{"role": "user", "content": q}, {"role": "assistant", "content": a}] for q, a in CAUSAL_EVERYDAY_ROWS],
        repeats=4,
    )

    # 3b. Synthesize ~1,600 genuinely diverse 4-turn casual Vietnamese dialogues with short-acks & topic pivots!
    # Raises multi-turn share from ~4% -> ~30% so the 48L induction head stops relapsing to Turn 1 on "thế hả" / "oke bạn".
    mt_pool: list[dict] = []
    for src_name in (
        "hoanghai_vn_chat",
        "vn_natural_dialogue_v1",
        "vn_everyday_wisdom_v1",
        "vn_creative_craft_v3",
        "curated_vn_chat",
        "vn_literary_craft_v2",
    ):
        for r in kept_by_source.get(src_name, []):
            msgs = r.get("messages") or []
            if len(msgs) == 2 and len(msgs[0]["content"]) <= 180 and 35 <= len(msgs[1]["content"]) <= 320:
                mt_pool.append(r)
    rng.shuffle(mt_pool)

    ack_users = [
        "thế hả",
        "vậy à",
        "ừ hay đấy",
        "ra là vậy",
        "nghe hợp lý nhỉ",
        "ừ đúng rồi",
        "hay ghê",
        "à hiểu rồi",
        "thú vị thật",
        "ừ",
    ]
    ack_replies = [
        "Đúng rồi đó bạn, ngoài điểm đó ra thực tế còn phụ thuộc thêm vào từng hoàn cảnh cụ thể nữa.",
        "Ừ, hiểu được mấu chốt đó sẽ thấy chuyện này khá đơn giản và dễ nhớ.",
        "Đúng vậy đó bạn. Điểm thú vị là nhiều người hay bỏ qua chi tiết nhỏ này.",
        "Chuẩn rồi bạn nhé, nắm nguyên lý chính là áp dụng được ngay trong đời sống.",
        "Ừ đúng rồi, nghe qua có vẻ nhỏ nhưng lại tạo khác biệt khá rõ khi làm thực tế.",
        "Đúng thế bạn, có dịp để ý thử ngoài đời là thấy ngay.",
        "Chính xác đó bạn. Nhiều khi chỉ cần chỉnh một bước nhỏ như vậy thôi là kết quả đã khác hẳn.",
        "Ừ bạn nhé, nắm ý chính đó trước là ổn rồi.",
        "Đúng rồi, phần lớn mọi người cũng bất ngờ khi lần đầu nghe giải thích theo cách này.",
        "Ừ, nhớ mẹo gọn vậy là đủ dùng rồi bạn.",
        "Đúng vậy, cứ giữ đúng nguyên tắc đó là ít bị nhầm lẫn hơn hẳn.",
        "Chuẩn luôn bạn! Thử áp dụng vài lần sẽ thấy quen tay ngay.",
    ]
    close_users = [
        "oke bạn",
        "ok cảm ơn",
        "cảm ơn nhé",
        "oke nhé",
        "ok bạn",
        "cảm ơn bạn nhiều",
        "ok hiểu rồi",
        "tốt quá, cảm ơn bạn",
    ]
    close_replies = [
        "Không có gì đâu bạn! Lúc nào cần trao đổi thêm hay muốn viết vài dòng tiếng Việt cứ nhắn Meiiie nhé.",
        "Rất vui được hỗ trợ bạn! Chúc bạn một ngày nhẹ nhàng và nhiều niềm vui.",
        "Không có chi bạn nhé! Khi nào có câu hỏi mới cứ quay lại trò chuyện cùng mình.",
        "Cảm ơn bạn đã trò chuyện cùng Meiiie nhé. Cần giúp gì thêm cứ gọi mình bất cứ lúc nào!",
        "Ổn áp luôn bạn! Chúc bạn mọi việc suôn sẻ, hẹn gặp lại bạn ở câu hỏi tới nhé.",
        "Luôn sẵn sàng hỗ trợ bạn nhé! Nếu cần tra cứu, giải thích hay làm vài câu thơ cứ nhắn mình.",
    ]

    n_pairs = min(1600, len(mt_pool) // 2)
    for idx in range(n_pairs):
        r1 = mt_pool[2 * idx]
        r2 = mt_pool[2 * idx + 1]
        u1, a1 = r1["messages"][0]["content"], r1["messages"][1]["content"]
        u2, a2 = r2["messages"][0]["content"], r2["messages"][1]["content"]
        # Use 3-turn or 4-turn casual Vietnamese conversation structure
        msgs_mt = [
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": ack_users[idx % len(ack_users)]},
            {"role": "assistant", "content": ack_replies[(idx * 5) % len(ack_replies)]},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2},
            {"role": "user", "content": close_users[(idx * 3) % len(close_users)]},
            {"role": "assistant", "content": close_replies[(idx * 7) % len(close_replies)]},
        ]
        row_mt = {"source": "vn_multiturn_natural_synth_v81", "domain_tag": "<|hoithoai|>", "messages": msgs_mt}
        ok_mt, _ = passes_sft_v8_quality_gate(row_mt)
        if ok_mt and not is_leaked(msgs_mt, exact_set, anchor_re):
            final_train.append(row_mt)
            final_counts["vn_multiturn_natural_synth_v81"] += 1

    # 3c. Strict 4-line <|hoithoai|> Lục Bát Chat Pack from verified classical Vietnamese poetry (100% prosody.py verified!)
    lb_rl_path = ASSETS / "simpo_v5" / "luc_bat_rl_train.jsonl"
    lb_prompts_tpl = [
        "Viết 4 câu thơ lục bát mang âm hưởng cổ điển gợi hình ảnh: {hint}.",
        "Sáng tác giúp mình 4 câu thơ lục bát chuẩn vần luật về {hint}.",
        "Làm 4 câu thơ lục bát theo thể truyền thống gợi nhắc {hint}.",
        "Viết giúp mình một khổ 4 câu thơ lục bát có nhắc tới {hint}.",
    ]
    if lb_rl_path.exists():
        lb_added = 0
        for idx, line in enumerate(lb_rl_path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            stanza = f"{item['prefix'].strip()}\n{item['reference'].strip()}"
            rep = check_luc_bat(stanza)
            rhymes = int(rep.rhymes_chinh) + int(rep.rhymes_thong)
            if not (rep.compliant and rep.lines == 4 and len(rep.violations) == 0 and rhymes >= 2):
                continue
            # Build a short natural imagery hint from the first line (never echoing the full line)
            words_l1 = [w for w in item["prefix"].splitlines()[0].split() if len(w) >= 2]
            hint = " ".join(words_l1[-3:]).strip(".,!?;:\"'()").lower()
            if len(hint) < 4:
                continue
            prompt_lb = lb_prompts_tpl[idx % len(lb_prompts_tpl)].format(hint=hint)
            msgs_lb = [
                {"role": "user", "content": prompt_lb},
                {"role": "assistant", "content": stanza},
            ]
            row_lb = {"source": "vn_strict_luc_bat_4line_v81", "domain_tag": "<|hoithoai|>", "messages": msgs_lb}
            ok_lb, _ = passes_sft_v8_quality_gate(row_lb)
            if ok_lb and not is_leaked(msgs_lb, exact_set, anchor_re):
                final_train.append(row_lb)
                final_counts["vn_strict_luc_bat_4line_v81"] += 1
                lb_added += 1
        # Also repeat clean 4-line chat Lục Bát examples from vn_chat_luc_bat_v1 (2x) for strong chat-mode format binding
        for r in kept_by_source.get("vn_chat_luc_bat_v1", []):
            asst = r["messages"][-1]["content"]
            rep = check_luc_bat(asst)
            if rep.compliant and rep.lines == 4 and (rep.rhymes_chinh + rep.rhymes_thong) >= 2:
                final_train.append(r)
                final_counts["vn_chat_luc_bat_v1_boost"] += 1

    # 4. Build clean eval split from SFT v7 eval (same ruthless filter + 0 overlap with train!)
    final_eval: list[dict] = []
    if SFT_V7_EVAL.exists():
        for line in SFT_V7_EVAL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ok, _ = passes_sft_v8_quality_gate(row)
            if not ok:
                continue
            if is_leaked(row["messages"], exact_set, anchor_re):
                continue
            h = _row_hash(row["messages"])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            final_eval.append(row)

    rng.shuffle(final_train)
    rng.shuffle(final_eval)

    with (out_dir / "train_sft.jsonl").open("w", encoding="utf-8") as f:
        for r in final_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "eval_sft.jsonl").open("w", encoding="utf-8") as f:
        for r in final_eval:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "version": "sft_v8_ruthless_clean",
        "train_rows": len(final_train),
        "eval_rows": len(final_eval),
        "purged_sources": sorted(PURGED_SOURCES),
        "source_counts": dict(final_counts.most_common()),
        "rejects": dict(rejects.most_common()),
        "frozen_leak_blocked": int(rejects["frozen_benchmark_leak"]),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_sft_v8()
    print(json.dumps(m, indent=2, ensure_ascii=False))
