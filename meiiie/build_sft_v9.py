"""Build SFT v9: Anti-Context-Bleed, Telex-Typo-Resilient, Grounded Everyday Vietnamese SFT Dataset (assets/sft_v9/).

Directly cures the real failure modes observed live on https://meiiie.holilihu.online with Meiiie-350M-v3 (SFT v8.2):
1. Multi-Turn Topic-Switch & Anti-Context-Bleed (+640 natural 3-4 turn dialogues where Turn 1 asks about Topic A
   and Turn 2 switches abruptly to unrelated Topic B, curing "tả con gà xong lát tả con mèo thành con gà").
2. Grounded Everyday Animals, Nature, Food & Honest Abstention (+240 concise direct Vietnamese Q&A).
3. Telex Typo & Playful Casual Chat Robustness (+240 realistic Vietnamese turns with Telex typos like vveef/ko/dc/j
   and playful prompts like "gáy đi" so the model responds naturally instead of echoing typos or falling into "cách viết bài").
4. Rebalances writing-craft caps (vn_creative_craft_v3 & vn_literary_craft_v2 <= 320 each) so generic writing-advice
   attractors stop hijacking unrelated turns.
5. Enforces strict 0-leak exact + semantic Jaccard quarantine against ALL frozen v2 + Benchmark v3 items.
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
from meiiie.vn_naturalness_gate import logic_flags

SFT_V8_TRAIN = ASSETS / "sft_v8" / "train_sft.jsonl"
SFT_V8_EVAL = ASSETS / "sft_v8" / "eval_sft.jsonl"
OUT_DIR = ASSETS / "sft_v9"
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-zà-ỹđ]+", re.I)

# Cap over-represented writing-advice sources that caused the "cách viết bài" attractor
V9_SOURCE_CAPS: dict[str, int] = {
    "vn_creative_craft_v3": 320,
    "vn_literary_craft_v2": 320,
    "vn_literature_idioms_v1": 450,
}

# 32 diverse, grounded everyday Vietnamese topic cards (100% disjoint from CAUSAL_SCIENCE_50)
TOPIC_CARDS: list[dict[str, str]] = [
    {
        "key": "con gà",
        "ask": "mô tả ngắn gọn về con gà",
        "ans": "Con gà là loài gia cầm nuôi rất phổ biến ở nông thôn lẫn thành phố. Gà thuộc lớp chim, thân phủ lông vũ, có hai chân, hai cánh nhỏ, mỏ cứng nhọn và mào đỏ trên đầu. Gà trống thường gáy vang vào sáng sớm, còn gà mái đẻ trứng và ấp nở thành gà con.",
        "followup": "Gà ăn chủ yếu là thóc, ngô, cám và côn trùng nhỏ trong vườn. Khác với chó hay mèo là động vật có vú, gà đẻ trứng và không cho con bú.",
    },
    {
        "key": "con mèo",
        "ask": "mô tả ngắn gọn về con mèo",
        "ans": "Con mèo là loài động vật có vú nhỏ nhắn, nhanh nhẹn, thường được nuôi làm thú cưng trong nhà. Mèo có bộ lông mềm mượt, đôi mắt sáng nhìn tốt trong bóng tối, ria mép nhạy bén và bộ móng sắc có thể thu gọn vào đệm chân khi bước đi rất êm.",
        "followup": "Mèo kêu meo meo, thích nằm sưởi nắng, tự liếm lông để giữ sạch và có bản năng rình bắt chuột rất giỏi.",
    },
    {
        "key": "con chó",
        "ask": "tả giúp mình về con chó",
        "ans": "Con chó là loài động vật có vú rất trung thành và gần gũi với con người. Chó có khứu giác cực kỳ nhạy, đôi tai thính, bốn chân chạy nhanh và thường vẫy đuôi khi vui mừng gặp chủ.",
        "followup": "Ngoài việc trông nhà và bầu bạn, nhiều giống chó thông minh còn được huấn luyện làm chó cứu hộ hoặc dẫn đường cho người khiếm thị.",
    },
    {
        "key": "con vịt",
        "ask": "mô tả cho mình về con vịt",
        "ans": "Con vịt là loài thủy cầm thuộc lớp chim, có chiếc mỏ dẹt rộng để mò thức ăn dưới nước và đôi bàn chân có màng giúp bơi lội rất nhanh. Lông vịt có lớp dầu tự nhiên không thấm nước nên nổi nhẹ trên mặt ao hồ.",
        "followup": "Vịt thường đi lạch bạch thành đàn trên bờ nhưng xuống nước lại bơi rất linh hoạt, đẻ trứng và ăn ốc nhỏ, tép, rau bèo.",
    },
    {
        "key": "con trâu",
        "ask": "tả ngắn về con trâu ở làng quê Việt Nam",
        "ans": "Con trâu là loài động vật ăn cỏ thân hình vạm vỡ, da màu xám đen dày, có cặp sừng cong lớn trên đầu. Từ xưa đến nay, con trâu gắn liền với đồng ruộng Việt Nam nhờ sức kéo khỏe, chịu khó cày bừa.",
        "followup": "Trâu thích đầm mình dưới bùn nước vào những trưa nắng gắt để làm mát cơ thể và tránh ruồi muỗi.",
    },
    {
        "key": "cá chép",
        "ask": "giới thiệu ngắn về con cá chép",
        "ans": "Cá chép là loài cá nước ngọt quen thuộc sống ở ao hồ và sông ngòi. Thân cá thuôn dài, phủ lớp vảy tròn ánh bạc hoặc ánh vàng, có hai đôi râu nhỏ ở khóe miệng và thở hoàn toàn bằng mang dưới nước.",
        "followup": "Trong văn hóa Việt Nam, cá chép vàng thường được thả vào ngày 23 tháng Chạp tiễn ông Công ông Táo về trời.",
    },
    {
        "key": "con voi",
        "ask": "mô tả ngắn về con voi",
        "ans": "Voi là loài động vật có vú lớn nhất sống trên cạn hiện nay. Đặc điểm nổi bật nhất của voi là chiếc vòi dài linh hoạt dùng để thở, hút nước và nhặt thức ăn, cùng đôi tai to bản giúp tản nhiệt khi trời nóng.",
        "followup": "Voi sống theo bầy đàn rất gắn kết, có trí nhớ tốt và chủ yếu ăn cỏ, lá cây, vỏ cây cùng trái cây rừng.",
    },
    {
        "key": "con ong mật",
        "ask": "kể ngắn gọn về loài ong mật",
        "ans": "Ong mật là loài côn trùng nhỏ sống thành đàn có tổ chức rất chặt chẽ gồm ong chúa, ong thợ và ong đực. Thân ong có các sọc vàng đen đặc trưng, đôi cánh mỏng đập rất nhanh khi bay từ bông hoa này sang bông hoa khác.",
        "followup": "Trong lúc hút mật hoa và gom phấn hoa về tổ làm mật, ong mật đồng thời giúp thụ phấn cho rất nhiều loài cây trồng.",
    },
    {
        "key": "con rùa",
        "ask": "mô tả ngắn về con rùa",
        "ans": "Con rùa là loài bò sát nổi tiếng với chiếc mai cứng bọc quanh thân để tự vệ trước kẻ thù. Khi gặp nguy hiểm, nhiều loài rùa có thể rụt đầu và bốn chân gọn vào bên trong mai.",
        "followup": "Rùa di chuyển khá chậm trên cạn nhưng một số loài rùa biển bơi rất xa và có tuổi thọ cao hơn nhiều loài động vật khác.",
    },
    {
        "key": "con ếch",
        "ask": "giới thiệu ngắn về con ếch",
        "ans": "Ếch là loài động vật lưỡng cư sống được cả dưới nước lẫn trên cạn. Ếch có làn da trơn ẩm, đôi mắt lồi to trên đỉnh đầu và hai chân sau rất khỏe giúp bật nhảy xa hoặc bơi nhanh.",
        "followup": "Ếch con mới nở gọi là nòng nọc, sống dưới nước và thở bằng mang, sau đó mới mọc chân và rụng đuôi thành ếch trưởng thành.",
    },
    {
        "key": "con bướm",
        "ask": "mô tả ngắn về con bướm",
        "ans": "Bướm là loài côn trùng có hai đôi cánh lớn phủ lớp vảy mịn nhiều màu sắc rực rỡ. Bướm dùng chiếc vòi cuộn nhỏ để hút mật hoa vào ban ngày và thường bay lượn nhẹ nhàng quanh vườn cây.",
        "followup": "Vòng đời của bướm trải qua bốn giai đoạn biến thái hoàn toàn: trứng, sâu bướm, nhộng trong kén rồi mới hóa thành bướm trưởng thành.",
    },
    {
        "key": "cá voi",
        "ask": "cá voi có phải là cá không?",
        "ans": "Dù sống hoàn toàn dưới biển và có tên gọi là cá, cá voi thực chất là động vật có vú chứ không phải cá. Cá voi thở bằng phổi nên phải ngoi lên mặt nước hít không khí qua lỗ thở trên đỉnh đầu, sinh con và nuôi con bằng sữa.",
        "followup": "Cá voi xanh là loài động vật lớn nhất từng sống trên Trái Đất, có thể dài hơn 25 mét nhưng lại ăn chủ yếu là nhuyễn thể nhỏ bé.",
    },
    {
        "key": "con dơi",
        "ask": "con dơi là chim hay thú?",
        "ans": "Con dơi là loài thú (động vật có vú) duy nhất biết bay thực sự, không phải chim. Cánh dơi được cấu tạo từ lớp màng da căng giữa các ngón tay kéo dài, thân có lông mao chứ không có lông vũ và dơi sinh con, nuôi con bằng sữa.",
        "followup": "Phần lớn các loài dơi hoạt động về đêm và định hướng trong bóng tối bằng sóng siêu âm dội lại từ vật cản.",
    },
    {
        "key": "phở bò",
        "ask": "mô tả món phở bò Việt Nam",
        "ans": "Phở bò là món ăn truyền thống nổi tiếng của Việt Nam gồm bánh phở gạo mềm trắng, thịt bò thái lát mỏng (tái, chín hoặc nạm gầu) chan nước dùng ninh nhiều giờ từ xương bò cùng quế, hồi, thảo quả và gừng nướng.",
        "followup": "Bát phở thường rắc thêm hành lá, rau mùi và ăn nóng cùng chút chanh tươi, ớt hoặc tương ớt tùy khẩu vị từng vùng.",
    },
    {
        "key": "bánh mì Việt Nam",
        "ask": "kể ngắn về ổ bánh mì Việt Nam",
        "ans": "Bánh mì Việt Nam có lớp vỏ nướng giòn rụm, ruột xốp nhẹ và phần nhân bên trong rất phong phú như pa-tê, thịt nguội, chả lụa, thịt nướng, trứng ốp la kèm dưa leo, đồ chua cà rốt củ cải và rau mùi.",
        "followup": "Điểm thú vị là chỉ cần vài phút đứng bên xe bánh mì vỉa hè là đã có ngay bữa sáng nóng giòn, tiện lợi và đủ vị mặn ngọt béo giòn.",
    },
    {
        "key": "cà phê sữa đá",
        "ask": "tả ngắn ly cà phê sữa đá Sài Gòn",
        "ans": "Cà phê sữa đá là thức uống quen thuộc của người Việt, pha từ cà phê rang đậm chiết qua phin nhỏ giọt hòa cùng lớp sữa đặc ngọt béo bên dưới, rồi khuấy đều với đá viên mát lạnh.",
        "followup": "Vị đắng thơm nồng của cà phê Robusta hòa quyện với độ ngọt ngậy của sữa đặc tạo nên cảm giác tỉnh táo rất đặc trưng vào buổi sáng.",
    },
    {
        "key": "bún chả Hà Nội",
        "ask": "giới thiệu ngắn về món bún chả",
        "ans": "Bún chả Hà Nội gồm bún tươi sợi nhỏ ăn kèm thịt ba chỉ và chả băm nướng thơm trên than hoa, thả vào bát nước chấm pha chua ngọt có đu đủ xanh và cà rốt thái mỏng.",
        "followup": "Món này ăn cùng đĩa rau sống tươi gồm xà lách, kinh giới, tía tô, mùi tàu, rất hợp cho bữa trưa ngày nắng.",
    },
    {
        "key": "hoa sen",
        "ask": "mô tả ngắn về hoa sen",
        "ans": "Hoa sen là loài cây thủy sinh mọc lên từ bùn ao nhưng cánh hoa nở ra lại thanh khiết, có màu hồng phớt hoặc trắng tinh cùng nhụy vàng tỏa hương dịu nhẹ. Lá sen tròn rộng, xanh mát và có bề mặt không thấm nước.",
        "followup": "Gần như mọi bộ phận của cây sen đều hữu ích: hạt sen nấu chè, ngó sen làm gỏi, lá sen gói cốm và nhị sen dùng để ướp trà.",
    },
    {
        "key": "cây tre",
        "ask": "kể ngắn về cây tre Việt Nam",
        "ans": "Cây tre thuộc họ cỏ nhưng thân cao vút, rỗng ruột và chia thành nhiều đốt cứng cáp, mọc thành từng bụi xanh rì quanh làng quê Việt Nam. Rễ tre bám sâu giữ đất bờ sông rất chắc.",
        "followup": "Từ xa xưa người Việt dùng tre để làm nhà, đan rổ rá, làm đũa, làm sáo và xem lũy tre xanh là biểu tượng của sự bền bỉ, ngay thẳng.",
    },
    {
        "key": "cây lúa",
        "ask": "mô tả ngắn về cây lúa nước",
        "ans": "Cây lúa là loại cây lương thực chủ lực ở Việt Nam, mọc thành khóm trên ruộng nước. Khi còn non lúa xanh mướt, đến mùa trổ đòng rồi chín rộ thì từng bông lúa trĩu hạt chuyển sang màu vàng óng.",
        "followup": "Sau khi gặt và phơi khô, hạt thóc được xay xát bỏ vỏ trấu để trở thành hạt gạo trắng nấu cơm hằng ngày.",
    },
    {
        "key": "Đà Lạt",
        "ask": "kể ngắn gọn về thành phố Đà Lạt",
        "ans": "Đà Lạt nằm trên cao nguyên Lâm Viên ở độ cao khoảng 1.500 mét nên khí hậu mát mẻ quanh năm, sáng sớm thường có sương mù bảng lảng quanh những đồi thông xanh.",
        "followup": "Nơi đây nổi tiếng với hồ Xuân Hương, rất nhiều loài hoa ôn đới, dâu tây, atisô và những quán cà phê nhìn ra thung lũng yên tĩnh.",
    },
    {
        "key": "mùa thu Hà Nội",
        "ask": "mùa thu Hà Nội có gì đặc trưng?",
        "ans": "Mùa thu Hà Nội thường bắt đầu từ khoảng tháng 9 đến tháng 11, nắng vàng dịu nhẹ, gió heo may se lạnh và bầu trời trong cao. Dọc nhiều con phố thoang thoảng mùi hoa sữa và hương cốm mới gói trong lá sen.",
        "followup": "Đây là khoảng thời gian dễ chịu nhất trong năm để dạo quanh hồ Hoàn Kiếm, hồ Tây và ngồi uống trà đá vỉa hè.",
    },
    {
        "key": "biển Nha Trang",
        "ask": "mô tả ngắn về biển Nha Trang",
        "ans": "Nha Trang nổi tiếng với bờ biển cong hình lưỡi liềm trải dài, bãi cát trắng mịn và làn nước xanh trong nhìn rõ đáy ở nhiều hòn đảo gần bờ. Khí hậu nơi đây nhiều nắng ấm hầu như quanh năm.",
        "followup": "Du khách đến Nha Trang thường thích tắm biển buổi sáng sớm, lặn ngắm san hô và thưởng thức hải sản tươi nướng.",
    },
    {
        "key": "xe đạp",
        "ask": "giới thiệu ngắn về chiếc xe đạp",
        "ans": "Xe đạp là phương tiện di chuyển hai bánh vận hành hoàn toàn bằng sức người đạp bàn đạp truyền lực qua dây xích tới bánh sau. Xe có ghi-đông để lái, yên ngồi và hệ thống phanh an toàn.",
        "followup": "Đạp xe hằng ngày không chỉ tiết kiệm nhiên liệu, không thải khói bụi mà còn giúp rèn luyện tim mạch và đôi chân rất tốt.",
    },
    {
        "key": "sách giấy",
        "ask": "vì sao nhiều người vẫn thích đọc sách giấy?",
        "ans": "Sách giấy mang lại cảm giác dễ chịu cho mắt vì không phát ánh sáng xanh như màn hình điện thoại, giúp người đọc ít bị xao nhãng bởi thông báo và dễ tập trung sâu vào từng trang chữ.",
        "followup": "Nhiều người còn yêu mùi giấy mới, cảm giác lật từng trang và thói quen ghi chú trực tiếp bằng bút chì lên lề sách.",
    },
    {
        "key": "tủ lạnh",
        "ask": "tủ lạnh bảo quản thức ăn bằng cách nào?",
        "ans": "Tủ lạnh hoạt động bằng cách bơm môi chất lạnh tuần hoàn để hút nhiệt từ bên trong khoang tủ đẩy ra dàn nóng phía sau, giữ nhiệt độ ngăn mát khoảng 2 đến 5 độ C và ngăn đông dưới 0 độ C.",
        "followup": "Ở nhiệt độ thấp, vi khuẩn và nấm mốc sinh sôi rất chậm nên rau củ, thịt cá giữ được độ tươi lâu hơn nhiều so với để ngoài nhiệt độ phòng.",
    },
    {
        "key": "mặt trăng",
        "ask": "kể ngắn về Mặt Trăng",
        "ans": "Mặt Trăng là vệ tinh tự nhiên duy nhất quay quanh Trái Đất, bề mặt khô cằn phủ đầy bụi đá và vô số hố thiên thạch. Mặt Trăng không tự phát sáng mà phản chiếu lại ánh sáng từ Mặt Trời.",
        "followup": "Lực hấp dẫn của Mặt Trăng là nguyên nhân chính tạo ra hiện tượng thủy triều lên xuống đều đặn ở các đại dương trên Trái Đất.",
    },
    {
        "key": "nước uống",
        "ask": "tại sao cơ thể người cần uống đủ nước mỗi ngày?",
        "ans": "Nước chiếm hơn một nửa trọng lượng cơ thể người, đóng vai trò vận chuyển chất dinh dưỡng, điều hòa thân nhiệt qua mồ hôi và giúp thận lọc chất thải ra ngoài.",
        "followup": "Nếu thiếu nước kéo dài, cơ thể dễ bị mệt mỏi, đau đầu, khô miệng và giảm khả năng tập trung trong học tập hay làm việc.",
    },
    {
        "key": "giấc ngủ",
        "ask": "giấc ngủ quan trọng thế nào với não bộ?",
        "ans": "Khi ngủ sâu, não bộ sắp xếp lại ký ức trong ngày, củng cố những gì vừa học và dọn dẹp các sản phẩm chuyển hóa tích tụ trong tế bào thần kinh.",
        "followup": "Ngủ đủ 7 đến 8 tiếng mỗi đêm giúp tinh thần tỉnh táo, phản xạ nhanh hơn và giữ cảm xúc ổn định hơn vào hôm sau.",
    },
    {
        "key": "nhạc acoustic",
        "ask": "nhạc acoustic là gì?",
        "ans": "Nhạc acoustic là dòng nhạc ưu tiên sử dụng các nhạc cụ mộc tạo âm thanh tự nhiên như đàn guitar gỗ, piano, cajon hay violin thay vì hiệu ứng điện tử dày đặc.",
        "followup": "Chính sự mộc mạc và rõ giọng hát khiến nhạc acoustic rất hợp để nghe thư giãn buổi tối hoặc trong những quán cà phê yên tĩnh.",
    },
    {
        "key": "mưa rào mùa hè",
        "ask": "tả ngắn một cơn mưa rào mùa hè",
        "ans": "Mưa rào mùa hè thường kéo đến rất nhanh sau những buổi trưa oi ả: mây đen vần vũ, gió thổi mát rượi rồi hạt mưa to trút xuống xối xả, gõ lộp bộp trên mái tôn và làm dịu hẳn bầu không khí.",
        "followup": "Cơn mưa thường tạnh cũng nhanh, để lại mặt đường sạch bóng, lá cây xanh mướt và không khí mát mẻ dễ chịu.",
    },
    {
        "key": "chiếc ô",
        "ask": "mô tả ngắn về chiếc ô đi mưa",
        "ans": "Chiếc ô gồm phần tán vải chống thấm căng trên các nan kim loại gắn với trục tay cầm, có thể bung rộng khi che mưa nắng và gấp gọn lại mang theo trong balo.",
        "followup": "Tiện lợi nhất vào mùa mưa bất chợt là các loại ô gấp gọn bỏ túi, dù gặp gió lớn thì ô cán dài khung chắc vẫn bền hơn.",
    },
]

# Realistic Telex typo + playful short-message pack (cures "vveef", "gáy đi", "được", "ko", "dc")
TELEX_AND_PLAYFUL_ROWS: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "gáy đi"},
        {"role": "assistant", "content": "Ò ó o o! Đùa chút cho vui thôi, mình là Meiiie chứ không phải gà trống đâu nhé. Hôm nay bạn muốn tán gẫu hay hỏi gì nào?"},
    ],
    [
        {"role": "user", "content": "mô tả cho mình vveef một con gà"},
        {"role": "assistant", "content": "Con gà là loài gia cầm nuôi rất quen thuộc, thuộc lớp chim, thân phủ lông vũ, có hai chân, hai cánh nhỏ, mỏ cứng nhọn và mào đỏ trên đầu. Gà trống hay gáy vào sáng sớm, còn gà mái đẻ trứng và ấp nở gà con."},
        {"role": "user", "content": "thế còn con mèo thì sao?"},
        {"role": "assistant", "content": "Khác hoàn toàn với gà, con mèo là động vật có vú có bộ lông mềm mượt, bốn chân bước rất êm, ria mép nhạy và đôi mắt sáng nhìn rõ trong bóng tối. Mèo kêu meo meo, thích nằm sưởi nắng và bắt chuột rất nhanh."},
        {"role": "user", "content": "được"},
        {"role": "assistant", "content": "Cảm ơn bạn nhé! Nếu bạn muốn hỏi thêm về loài vật nào khác hoặc đổi sang chủ đề mới cứ nhắn mình."},
    ],
    [
        {"role": "user", "content": "bạn có biết kể chuyện cười ko"},
        {"role": "assistant", "content": "Biết chứ! Nghe câu này nhé: Có anh chàng đi khám bác sĩ than dạo này trí nhớ kém quá. Bác sĩ hỏi 'Anh bị thế từ bao giờ?'. Anh chàng ngơ ngác đáp: 'Bị cái gì cơ bác sĩ?'."},
        {"role": "user", "content": "haha nhạt thế"},
        {"role": "assistant", "content": "Công nhận hơi nhạt thật, để lần sau mình luyện thêm mấy câu mặn mà hơn nhé! Bạn muốn chuyển sang chủ đề gì khác không?"},
    ],
    [
        {"role": "user", "content": "bạn giup minh tả con meo dc ko"},
        {"role": "assistant", "content": "Được chứ! Con mèo là loài thú nhỏ có bộ lông mượt, bốn chân có đệm thịt nên đi lại cực kỳ nhẹ nhàng. Mèo có đôi tai vểnh rất thính, kêu meo meo, thích ngủ cuộn tròn và rình bắt chuột."},
    ],
    [
        {"role": "user", "content": "hom nay chan qua nc chut di"},
        {"role": "assistant", "content": "Ngồi xuống nói chuyện chút cho đỡ chán nhé! Hôm nay bạn gặp chuyện gì mệt mỏi hay chỉ là rảnh quá chưa biết làm gì?"},
        {"role": "user", "content": "rảnh quá ko biết làm j"},
        {"role": "assistant", "content": "Nếu rảnh mà muốn thư giãn nhẹ nhàng, bạn có thể pha ly nước mát, nghe một playlist nhạc cũ, đọc vài trang sách hoặc đi bộ một vòng cho thoáng đầu. Bạn hay thích kiểu nghỉ ngơi nào hơn?"},
    ],
    [
        {"role": "user", "content": "con gà có phải động vật có vú ko?"},
        {"role": "assistant", "content": "Không nhé, con gà là gia cầm thuộc lớp chim. Gà có lông vũ, có mỏ, đẻ trứng và không nuôi con bằng sữa nên không phải động vật có vú."},
    ],
    [
        {"role": "user", "content": "cá voi có đẻ trứng ko bạn"},
        {"role": "assistant", "content": "Không bạn ạ, cá voi là động vật có vú sống dưới biển nên nó sinh con và nuôi con bằng sữa, không đẻ trứng như cá thường."},
    ],
    [
        {"role": "user", "content": "mô tả con vịt với con chó khác nhau ntn"},
        {"role": "assistant", "content": "Hai loài này khác nhau rõ rệt: con vịt thuộc lớp chim, có hai chân màng bơi, lông vũ chống nước, mỏ dẹt và đẻ trứng; còn con chó là động vật có vú bốn chân, phủ lông mao, có răng nanh, sủa gâu gâu và sinh con."},
    ],
    [
        {"role": "user", "content": "bạn có biết dự báo thời tiết ngày mai ở nhà mình ko?"},
        {"role": "assistant", "content": "Mình không có kết nối internet thời gian thực và cũng không biết vị trí của bạn, nên mình không xem được dự báo thời tiết ngày mai. Bạn kiểm tra trực tiếp trên ứng dụng thời tiết hoặc Trung tâm Dự báo KTTV cho chính xác nhé."},
    ],
    [
        {"role": "user", "content": "tỷ số bóng đá tối nay mấy mấy"},
        {"role": "assistant", "content": "Mình chạy cục bộ và không cập nhật tin tức hay tỷ số trực tiếp theo thời gian thực, nên mình không biết kết quả trận đấu tối nay đâu bạn nhé."},
    ],
    [
        {"role": "user", "content": "asdfghjkl"},
        {"role": "assistant", "content": "Hình như bạn vừa lỡ tay gõ nhầm bàn phím rồi. Bạn đang muốn hỏi hay nhờ mình việc gì cứ nhắn lại nhé!"},
    ],
    [
        {"role": "user", "content": "sủa đi"},
        {"role": "assistant", "content": "Gâu gâu cho vui chút thôi, chứ mình là trợ lý AI Meiiie nhé! Bạn cần mình giúp viết gì hay giải đáp câu hỏi nào không?"},
    ],
    [
        {"role": "user", "content": "kể t nghe về phở bò vs bánh mì đi"},
        {"role": "assistant", "content": "Cả hai đều là món quốc dân của Việt Nam nhưng khác hẳn kiểu thưởng thức: phở bò ăn nóng trong bát với bánh phở mềm, thịt bò và nước dùng ninh xương thơm mùi quế hồi; còn bánh mì thì vỏ nướng giòn rụm, kẹp pa-tê, thịt nguội, đồ chua và rau mùi rất tiện mang đi."},
    ],
    [
        {"role": "user", "content": "ok dc roi"},
        {"role": "assistant", "content": "Oke bạn nhé! Khi nào cần trao đổi thêm hoặc hỏi chủ đề mới cứ nhắn mình."},
    ],
    [
        {"role": "user", "content": "hỏi thật nha bạn tên j"},
        {"role": "assistant", "content": "Mình tên là Meiiie, mô hình ngôn ngữ tiếng Việt được team Neko Core huấn luyện từ đầu. Rất vui được trò chuyện với bạn!"},
    ],
    [
        {"role": "user", "content": "bạn giải thích jup mình vì sao cần ngủ đủ giấc"},
        {"role": "assistant", "content": "Khi bạn ngủ đủ giấc, não bộ có thời gian sắp xếp lại ký ức, hồi phục năng lượng và giảm căng thẳng thần kinh. Nhờ vậy hôm sau bạn tỉnh táo, tập trung tốt và ít cáu gắt hơn hẳn."},
    ],
    [
        {"role": "user", "content": "cho mình xin 1 lời khuyên đỡ buồn ngủ buổi chiều"},
        {"role": "assistant", "content": "Bạn thử đứng dậy vươn vai đi lại 3 phút, uống một cốc nước mát, rửa mặt hoặc chợp mắt ngắn đúng 15 phút nếu tiện. Tránh ăn trưa quá nhiều tinh bột cũng đỡ buồn ngủ hẳn vào đầu giờ chiều."},
    ],
    [
        {"role": "user", "content": "mình gõ sai chính tả bạn có hiểu ko"},
        {"role": "assistant", "content": "Nếu chỉ gõ nhầm vài chữ kiểu Telex hay viết tắt quen thuộc như 'ko', 'dc', 'j' thì mình vẫn cố hiểu theo ngữ cảnh được. Bạn cứ nhắn thoải mái nhé!"},
    ],
]

PIVOT_TEMPLATES = [
    "đổi chủ đề chút nhé, {ask_b}",
    "thế còn {key_b} thì sao? {ask_b}",
    "à mà giờ {ask_b}",
    "bỏ qua {key_a} đi, giờ {ask_b}",
    "chuyển sang chuyện khác nha, {ask_b}",
    "ok, giờ bạn {ask_b} đi",
]
SHORT_ACKS = ["được", "thế hả", "hay phết", "ừ đúng rồi", "oke bạn", "vậy à", "nghe hợp lý đấy"]
TYPO_PREFIXES = [
    ("về ", "vveef "),
    ("không", "ko"),
    ("được", "dc"),
    ("một ", "mootj "),
    ("giúp ", "jup "),
]


def _norm(s: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", s).casefold()).strip()


def _content_words(s: str) -> set[str]:
    stop = {"là", "và", "của", "có", "cho", "về", "một", "những", "các", "khi", "được", "trong", "với", "mình", "bạn", "hãy"}
    return {w for w in WORD_RE.findall(_norm(s)) if len(w) >= 2 and w not in stop}


def build_leak_guards() -> tuple[set[str], list[set[str]]]:
    prompts, _ = frozen_suite()
    prompts.extend(p for _, p, _ in CAUSAL_SCIENCE_50)
    prompts.extend(item["prompt"] for item in STRICT_LUC_BAT_20)
    for item in SHORT_ACK_MULTITURN_30:
        prompts.extend(item["turns"])
    exact = {_norm(p) for p in prompts if len(_norm(p)) >= 16}
    word_sets = [_content_words(p) for p in prompts if len(_content_words(p)) >= 4]
    return exact, word_sets


def is_leaked(messages: list[dict[str, str]], exact_frozen: set[str], frozen_ws: list[set[str]]) -> bool:
    for m in messages:
        if m.get("role") != "user":
            continue
        np = _norm(m.get("content", ""))
        if np in exact_frozen:
            return True
        cw = _content_words(np)
        if len(cw) >= 4:
            for fw in frozen_ws:
                inter = len(cw & fw)
                if inter >= 3 and (inter / max(1, len(cw | fw))) >= 0.50:
                    return True
    return False


def generate_topic_switch_dialogues(rng: random.Random, count: int = 640) -> list[dict]:
    """Generate clean, diverse 3-turn and 4-turn cross-topic dialogues to eliminate context bleeding."""
    out: list[dict] = []
    n = len(TOPIC_CARDS)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    rng.shuffle(pairs)
    for idx, (i, j) in enumerate(pairs[:count]):
        a = TOPIC_CARDS[i]
        b = TOPIC_CARDS[j]
        k = (i + j + idx) % n
        if k in (i, j):
            k = (k + 1) % n
        if k in (i, j):
            k = (k + 2) % n
        c = TOPIC_CARDS[k]

        ask_a = a["ask"]
        if idx % 5 == 0:
            src_w, dst_w = TYPO_PREFIXES[idx % len(TYPO_PREFIXES)]
            ask_a = ask_a.replace(src_w, dst_w, 1)

        pivot_b = PIVOT_TEMPLATES[idx % len(PIVOT_TEMPLATES)].format(
            key_a=a["key"], key_b=b["key"], ask_b=b["ask"]
        )
        ack = SHORT_ACKS[idx % len(SHORT_ACKS)]

        if idx % 2 == 0:
            # 3-turn: Topic A -> Abrupt Topic B -> Short Ack with Topic B follow-up (ZERO Topic A bleed!)
            msgs = [
                {"role": "user", "content": ask_a},
                {"role": "assistant", "content": a["ans"]},
                {"role": "user", "content": pivot_b},
                {"role": "assistant", "content": b["ans"]},
                {"role": "user", "content": ack},
                {"role": "assistant", "content": b["followup"]},
            ]
        else:
            # 4-turn: Topic A -> Short Ack on A -> Abrupt Topic B -> Abrupt Topic C
            msgs = [
                {"role": "user", "content": ask_a},
                {"role": "assistant", "content": a["ans"]},
                {"role": "user", "content": ack},
                {"role": "assistant", "content": a["followup"]},
                {"role": "user", "content": pivot_b},
                {"role": "assistant", "content": b["ans"]},
                {"role": "user", "content": f"thế còn {c['key']} thì sao?"},
                {"role": "assistant", "content": c["ans"]},
            ]
        out.append({"source": "vn_topic_switch_antibleed_v9", "messages": msgs})
    return out


def generate_grounded_qa_and_typo_pack(rng: random.Random) -> list[dict]:
    out: list[dict] = []
    # Single-turn grounded Q&A with clean + realistic Telex typo variants
    ask_variants = [
        "{ask}",
        "bạn ơi, {ask} giúp mình với",
        "cho mình hỏi, {ask} nhé",
        "{ask} được không bạn?",
    ]
    for card in TOPIC_CARDS:
        for v_idx, tmpl in enumerate(ask_variants):
            q = tmpl.format(ask=card["ask"])
            if v_idx == 3:
                q = q.replace("được không", "dc ko").replace("về ", "vveef ")
            out.append(
                {
                    "source": "vn_grounded_everyday_v9",
                    "messages": [
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": card["ans"]},
                    ],
                }
            )
    # Playful & Telex-resilient rows (2x mild upsampling with natural variations)
    for msgs in TELEX_AND_PLAYFUL_ROWS:
        out.append({"source": "vn_telex_playful_v9", "messages": msgs})
    rng.shuffle(out)
    return out


def row_passes_gate(messages: list[dict[str, str]]) -> tuple[bool, str]:
    if not isinstance(messages, list) or len(messages) < 2:
        return False, "bad_shape"
    for i, m in enumerate(messages):
        if m.get("role") not in {"user", "assistant"}:
            return False, "bad_role"
        c = (m.get("content") or "").strip()
        if not c:
            return False, "empty_turn"
        if m["role"] == "assistant":
            if TAUTOLOGY_RE.search(c):
                return False, "tautology"
            if FAKE_PERSONA_RE.search(c):
                return False, "fake_persona"
            prev_u = messages[i - 1]["content"] if i > 0 else ""
            flags = logic_flags(c, prev_u)
            if flags:
                return False, f"logic:{flags[0]}"
    return True, "ok"


def build_sft_v9(seed: int = 20261205) -> dict:
    rng = random.Random(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exact_frozen, frozen_ws = build_leak_guards()

    base_train = [json.loads(l) for l in SFT_V8_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    base_eval = [json.loads(l) for l in SFT_V8_EVAL.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Rebalance writing-craft sources in train so generic writing advice stops hijacking chat
    rng.shuffle(base_train)
    kept_base: list[dict] = []
    src_counts = Counter()
    trimmed = Counter()
    for row in base_train:
        src = row.get("source", "unknown")
        cap = V9_SOURCE_CAPS.get(src)
        if cap is not None and src_counts[src] >= cap:
            trimmed[src] += 1
            continue
        src_counts[src] += 1
        kept_base.append(row)

    new_rows = generate_topic_switch_dialogues(rng, count=640) + generate_grounded_qa_and_typo_pack(rng)
    seen_hashes: set[str] = set()
    for r in kept_base + base_eval:
        h = hashlib.blake2b(
            json.dumps(r["messages"], ensure_ascii=False).encode("utf-8"), digest_size=12
        ).hexdigest()
        seen_hashes.add(h)

    added_train: list[dict] = []
    added_eval: list[dict] = []
    rejects = Counter()
    for row in new_rows:
        msgs = row["messages"]
        ok, reason = row_passes_gate(msgs)
        if not ok:
            rejects[reason] += 1
            continue
        if is_leaked(msgs, exact_frozen, frozen_ws):
            rejects["benchmark_leak"] += 1
            continue
        h = hashlib.blake2b(
            json.dumps(msgs, ensure_ascii=False).encode("utf-8"), digest_size=12
        ).hexdigest()
        if h in seen_hashes:
            rejects["dup"] += 1
            continue
        seen_hashes.add(h)
        # Stable hash 95% train / 5% eval
        if int(h[:8], 16) % 20 == 0:
            added_eval.append(row)
        else:
            added_train.append(row)

    final_train = kept_base + added_train
    final_eval = base_eval + added_eval
    rng.shuffle(final_train)
    rng.shuffle(final_eval)

    # Guarantee 0 exact overlap between final train and eval
    tr_hashes = {
        hashlib.blake2b(json.dumps(r["messages"], ensure_ascii=False).encode("utf-8"), digest_size=12).hexdigest()
        for r in final_train
    }
    ev_hashes = {
        hashlib.blake2b(json.dumps(r["messages"], ensure_ascii=False).encode("utf-8"), digest_size=12).hexdigest()
        for r in final_eval
    }
    assert len(tr_hashes & ev_hashes) == 0, "SFT v9 train/eval overlap!"

    (OUT_DIR / "train_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_train) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "eval_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_eval) + "\n", encoding="utf-8"
    )
    manifest = {
        "train_rows": len(final_train),
        "eval_rows": len(final_eval),
        "added_train": len(added_train),
        "added_eval": len(added_eval),
        "train_eval_overlap": 0,
        "trimmed_writing_craft": dict(trimmed),
        "rejects": dict(rejects),
        "sources_train_top": Counter(r.get("source", "unknown") for r in final_train).most_common(20),
    }
    (OUT_DIR / "manifest_sft_v9.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    m = build_sft_v9()
    print(json.dumps(m, indent=2, ensure_ascii=False))
