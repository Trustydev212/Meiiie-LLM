"""Build the frozen v1 blind A/B prompts. Each list of turns is one scored case.

Present both candidates with the same user turns in order and compare their final
answers blind. IDs and categories are metadata. Run with -m meiiie.build_blind_ab_100.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

from meiiie.build_sft_data import _norm_overlap_key, overlaps_eval


ASSETS = Path(__file__).resolve().parents[1] / "assets"
OUTPUT = ASSETS / "benchmarks/blind_ab_100_v1.jsonl"

EVERYDAY = [
    "Mai mình dọn trọ. Còn một thùng rỗng, mấy cái bát và hai cái khăn tắm. Xếp sao cho bát đỡ vỡ?",
    "Cô bán xôi đầu ngõ hay gói thêm cho mình. Muốn cảm ơn cô một câu mà ngại sến, mình nói sao nhỉ?",
    "Nhà có ba người đi làm về lệch giờ. Chia việc rửa bát thế nào để người về muộn cũng thấy công bằng?",
    "Mình lỡ mang nhầm ô của bác bảo vệ về nhà. Soạn giúp mình lời nhắn hẹn sáng mai đổi lại.",
    "Cả phòng góp tiền mua quà, tháng này mình hơi kẹt. Nói sao để xin góp ít hơn mà bạn thu tiền khỏi khó xử?",
    "Mỗi lần ra chợ mình lại quên đúng món cần nhất. Có mẹo nào dùng được ngay cả lúc quên mang điện thoại không?",
    "Bạn cùng phòng ngủ ca ngày, còn mình phải dậy sớm. Có cách nào đánh thức mình mà đỡ làm bạn ấy tỉnh giấc?",
    "Mình mượn cái khuôn bánh của chị hàng xóm, rửa xong mới thấy mép khuôn bị móp. Lúc trả nên mở lời thế nào?",
    "Bố muốn học gửi tin nhắn thoại cho bà. Chỉ mình cách nói từng bước để bố tự làm, đừng dùng từ tiếng Anh nhé.",
    "Trời vừa tạnh, mình có mười phút ra ban công ngồi với mẹ. Gợi một chuyện dễ bắt đầu để hai mẹ con nói tiếp được lâu.",
    "Mình đặt hai phần bún mà cô giao hàng mang ba phần. Nhắn cho quán thế nào cho rõ là mình chưa đụng đến phần dư?",
    "Tan làm mình thường quên ghé lấy áo đã sửa. Nghĩ giúp một cách nhắc gắn với việc mình vẫn làm mỗi chiều.",
    "Nhà sắp có khách, còn mười lăm phút mà bàn ăn với lối vào đều bừa. Hai chị em nên chia nhau làm gì trước?",
    "Bạn hẹn mình đi uống nước rồi lần thứ ba mới nhắn hủy sát giờ. Mình muốn nói thật là mình buồn mà vẫn để bạn giải thích.",
    "Bà hay gọi lúc mình đang đứng quầy. Viết giúp một tin ngắn để bà biết tối nay mình sẽ gọi lại sau bữa cơm.",
    "Mình phụ trông sạp rau lần đầu. Có khách hỏi giá món mình chưa thuộc thì nên nói sao trong lúc chờ dì quay lại?",
    "Hai đứa đi chơi về còn đúng một tấm ảnh in, đứa nào cũng muốn giữ. Gợi một cách chia cho vui, đừng bảo tung đồng xu.",
    "Mình nhận tưới cây hộ bạn ba ngày. Trước khi bạn đi, cần hỏi hai chuyện gì để khỏi chăm sai?",
    "Mình mới chuyển tới, chưa biết hàng xóm thích được gọi là cô hay chị. Mở lời chào sao cho tự nhiên?",
    "Tối nay cả nhà ăn cơm muộn, ông lại quen ăn sớm. Mình nên sắp xếp thế nào để ông vẫn ngồi chơi với cả nhà?",
]

STATE = [
    ["Dì gửi mình hai túi ổi, túi buộc dây đỏ dành cho ngoại.", "Dì vừa gọi đổi lại, túi dây đỏ để phần cậu, túi dây trắng mới đem sang ngoại.", "Đến nhà ngoại mình xách túi dây màu gì vào?"],
    ["Mình cất vé xe trong túi áo khoác, thẻ xe tháng ở trong ví.", "Áo đem giặt rồi, mình đã chuyển vé sang ngăn kéo bàn.", "Trước khi ra bến mình lấy vé ở đâu, còn thẻ tháng ở đâu?"],
    ["Tối thứ sáu tổ mình tập hát ở phòng trên gác.", "Phòng trên gác bị dột nên chuyển xuống sân trong. Giờ tập vẫn là bảy giờ tối.", "Nhắn lại giúp mình chỗ tập và giờ tập để gửi cho người đến sau."],
    ["Cô Hảo đặt một hộp bánh ít, chú Kha đặt hai hộp.", "Chú Kha nhường một hộp trong phần của chú cho cô Hảo.", "Lúc cô Hảo tới lấy, mình đưa cô mấy hộp?"],
    ["Nhà có hai con mèo, Đốm hay chui gầm ghế còn Mun thích nằm cửa sổ.", "Hôm nay mình vừa thấy Mun chạy vào sọt đồ, Đốm thì vẫn ở chỗ cũ.", "Nếu tìm cả hai ngay lúc này, mình nên nhìn vào hai chỗ nào?"],
    ["Chìa khóa kho mình đã giao cho chị Ngà. Anh Lộc chỉ giữ chìa khóa cổng.", "Chị Ngà ghé đưa chìa khóa kho cho bác Tín trước khi về.", "Mình cần mở kho rồi mở cổng. Phải tìm ai theo thứ tự nào?"],
    ["Bữa liên hoan mình nhận mua đá, Trí nhận lấy ly giấy.", "Tiệm hết ly. Trí đã mượn được ly thủy tinh của cô bên cạnh.", "Mình còn phải mua gì, và cả nhóm sẽ uống bằng ly gì?"],
    ["Mình ghi tên cháu lên áo tập là Bắp, số áo 12.", "Cháu muốn in tên thật là Khuê. Số áo cháu vẫn thích số cũ.", "Đọc lại cho thợ in cả tên lẫn số áo giúp mình."],
    ["Gói vải hoa gửi về Huế, gói vải trơn gửi về Tuy Hòa.", "Khách ở Huế vừa xin đổi sang vải kẻ. Đơn Tuy Hòa giữ nguyên.", "Ghi lại loại vải cần đóng cho từng nơi nhé."],
    ["Đội trực nhật có Phúc lau bảng và My kê ghế.", "Phúc đau tay nên My đổi việc cho Phúc. Hai bạn vẫn làm đủ cả hai việc.", "Hết buổi thì ai kê ghế, ai lau bảng?"],
    ["Mình gửi xe ở tầng hầm B, dãy số bốn.", "Bảo vệ dắt xe sang dãy số sáu cùng tầng để lau sàn.", "Lát quay xuống mình phải tìm xe ở tầng nào, dãy nào?"],
    ["Lan Anh ăn chay, còn Khôi dặn phần của mình đừng bỏ hành.", "Khôi vừa nhắn là hành lá ăn được, chỉ tránh hành phi.", "Nhắc lại hai lời dặn để mình gọi món cho đúng người."],
    ["Nhóm mình định đón thuyền lúc sáu giờ ở bến Dừa.", "Chủ thuyền báo nước ròng nên lùi nửa tiếng, vẫn đón ở bến Dừa.", "Vậy mình ghi giờ nào và bến nào vào giấy hẹn?"],
    ["Hộp kim chỉ nằm ở ngăn trên, hộp cúc áo ở ngăn dưới.", "Mình lấy hộp cúc ra bàn đếm rồi đặt nó cạnh máy may.", "Chỗ nào còn nguyên hộp cũ, chỗ nào đang có hộp cúc?"],
    ["Mẹ gói ba đòn bánh, dặn để một đòn lại nhà.", "Dọc đường mình đã biếu bác Bảy một đòn trong hai đòn mang theo.", "Giờ trong giỏ mình còn mấy đòn, ở nhà còn mấy đòn?"],
    ["Mình định mượn sáo của Vinh, còn đàn thì mượn của Ly.", "Vinh cần sáo để diễn nên Tú cho mình mượn sáo thay.", "Sau buổi tập mình đem sáo và đàn trả cho những ai?"],
    ["Tờ giấy xanh là phiếu lấy ảnh, tờ vàng là biên nhận sửa đồng hồ.", "Tiệm ảnh đổi phiếu xanh sang phiếu hồng và thu lại tờ xanh.", "Sáng mai đi lấy ảnh rồi lấy đồng hồ thì mang hai tờ màu gì?"],
    ["Thứ tư chú Thành đón bé Mận sau lớp vẽ. Thứ năm tới lượt mình.", "Lớp vẽ nghỉ thứ tư, cô dạy bù đúng giờ cũ vào thứ sáu. Chú Thành nhận đón buổi học bù.", "Tuần này mình đón hôm nào, còn chú Thành đón hôm nào?"],
    ["Mình để dành ghế sát cửa cho ông, ghế cạnh lối đi cho cô Sáu.", "Ông thấy gió lùa nên hai người vừa đổi ghế cho nhau.", "Giờ ai ngồi sát cửa, ai ngồi cạnh lối đi?"],
    ["Tiền chợ còn chín chục nghìn trong phong bì. Tiền xe để riêng.", "Mình lấy hai chục nghìn tiền chợ mua rau, chưa dùng đến tiền xe.", "Còn bao nhiêu tiền trong phong bì chợ, và mình đã đụng đến khoản nào khác chưa?"],
]

SYNTAX = [
    "Dì Tám nhờ Sơn mang dù qua cho Lý mượn. Trong ba người, ai đi giao dù và ai được mượn?",
    "Nghe câu “Hà chưa kịp kéo rèm thì đèn đã tắt”, bạn hiểu việc nào xảy ra trước?",
    "Bác Mười được cô Thắm chở tới chợ. Nếu kể lại bắt đầu bằng “Cô Thắm”, bạn nói thế nào cho đúng?",
    "Mai nói với em trai của Hậu rằng chiều nay nó được nghỉ. Chỉ với câu ấy, mình có dám chắc Mai được nghỉ không?",
    "Thảo hứa với Dần sẽ tưới luống cải hộ Dần. Người phải nhớ xách thùng nước là ai?",
    "“Mãi tới trưa bà mới hay tin.” Viết lại câu này để em nhỏ hiểu bà có biết tin từ sáng hay chưa.",
    "Chú Lân cho Oanh xem cái tem chứ chưa cho Oanh cái tem. Bạn sửa giúp câu kể “Oanh được tặng tem rồi” nhé.",
    "Sợi dây suýt tuột khỏi tay Quân. Nếu chỉ nghe có vậy mà bảo Quân đã đánh rơi dây thì có đúng không?",
    "“Không phải ai trong tổ cũng biết bơi.” Liệu có thể từ câu đó kết luận cả tổ đều không biết bơi không?",
    "Trong lời nhắn “chị nhắc em đưa áo cho bố”, phân biệt giúp mình người nhắc, người đưa và người nhận.",
    "Dì ghé đón Phượng sau khi trả sách. Kể lại hai việc của dì theo đúng thứ tự.",
    "Cô chỉ dặn Khánh đóng cửa sổ. Có người kể lại thành “Cô dặn chỉ Khánh được đóng cửa sổ”. Hai lời có cùng ý không?",
    "Mẹ không quên ghé tiệm may. Thế mà em kể mẹ đã quên mất. Em nên sửa câu kể ra sao?",
    "Tờ phiếu ghi “đổi bình rỗng lấy bình đầy”. Khách bảo mang bình đầy đến nộp. Bạn giải thích lại cho khách một câu.",
    "Vy tưởng ghế mây đã bán, nhưng bác thợ vẫn đang rao. Nếu có người hỏi ai đã mua ghế thì nên trả lời sao?",
    "Chị Hồng nhận khâu hộ áo cho dì Năm. Viết lại từ phía dì Năm, giữ đúng người khâu.",
    "Bảng chỉ ghi “ưu tiên người có hẹn”. Bạn mình bảo vậy là cấm người chưa hẹn vào. Có suy ra được thế không?",
    "Khi nghe “chỉ còn mỗi bàn cuối là chưa lau”, Tuấn lại bê khăn đến lau bàn đầu. Nhắc Tuấn thế nào cho đúng?",
    "Ngọc bảo Hân rằng mình sẽ ghé. Câu ấy có thể khiến người nghe lẫn chỗ nào? Viết lại theo ý Ngọc là người ghé.",
    "Lời rao ghi bộ ấm có sáu chén, sứt một chén. Người mua hỏi “sao bộ này chỉ có năm chén?”. Sửa giúp chỗ hiểu nhầm.",
]

READING = [
    "Trên quầy có mảnh giấy ghi “Khách lấy bánh đã đặt xin sang cửa hông. Bánh bán lẻ vẫn mua ở đây.” Mình đã đặt bánh từ hôm qua thì đứng chờ ở đâu?",
    "Sổ giao ca ghi “Đã nhận hai thùng ly. Một thùng chưa mở.” Dựa vào sổ, có biết thùng chưa mở chứa bao nhiêu chiếc ly không?",
    "Vé xem rối ghi “Hàng C, ghế 8. Mở cửa lúc 18 giờ, kéo màn lúc 18 giờ 30.” Bố mình tới đúng lúc mở cửa thì còn chờ bao lâu mới xem?",
    "Tin nhắn của tổ trưởng chỉ nói “Ai có kéo thì mang theo để tỉa cây chiều nay.” Từ tin ấy có biết cả tổ hẹn nhau ở công viên nào không?",
    "Thực đơn ghi “Bánh cuốn hết sau 9 giờ. Bún riêu bán đến trưa.” Mình đến lúc mười giờ sáng thì trong hai món còn gọi được món nào?",
    "Tờ rơi viết “Gửi một cuốn sách cũ, nhận một cây giống.” Tờ rơi có cho biết người mang ba cuốn được chọn những giống cây gì không?",
    "Lịch phòng đọc ghi “Thứ bảy dành cho thiếu nhi. Chủ nhật sửa kệ, đóng cửa cả ngày.” Em mình tính ghé chủ nhật đọc truyện thì có vào được không?",
    "Phiếu sửa ghi “Đã thay dây, hẹn khách lấy đàn chiều thứ tư.” Có thể dựa vào phiếu để nói ai đã làm đứt dây đàn không?",
    "Mảnh giấy trên tủ viết “Canh ở ngăn mát, cơm để trong nồi. Lúc ăn nhớ hâm canh.” Theo lời nhắn, món nào cần hâm?",
    "Trong sổ chỉ ghi “Bích mượn một quyển truyện bìa xanh, hẹn cuối tháng trả.” Nếu cần ghi tên sách vào phiếu, mình đã có đủ thông tin chưa?",
    "Biển ở bến ghi “Chuyến chót rời bờ đông lúc 17 giờ. Bờ tây muộn hơn 20 phút.” Đứng ở bờ tây thì mấy giờ có chuyến chót?",
    "Nhóm lớp nhắn “Chụp ảnh xong mới phát áo, ai vắng nhờ bạn nhận hộ.” Tin nhắn có nói áo lớp màu gì không?",
    "Chủ quán ghi “Mua hai hũ sữa chua tặng một thìa gỗ, mỗi khách tối đa một thìa.” Mình mua bốn hũ cùng lúc thì được tặng mấy thìa?",
    "Tờ biên nhận chỉ có dòng “Một đôi dép quai đen, đứt quai trái.” Có căn cứ để báo khách giá sửa là ba chục nghìn chưa?",
    "Lịch tưới vườn ghi “Luống hẹ tưới sáng. Luống rau răm chỉ tưới chiều.” Mình trực buổi sáng, vậy phải xách nước ra luống nào?",
    "Bảng tin ghi “Đội trống tập ở hội trường khi sân gạch còn ướt.” Chỉ nhìn bảng tin, có biết hôm nay sân đã khô chưa?",
    "Giấy hẹn ghi “Mang bản gốc để đối chiếu, nộp lại một bản sao.” Khi về mình được cầm theo bản nào?",
    "Tấm bưu thiếp có dòng “Con đã tới bến an toàn, lát nữa con gọi.” Có thể đọc ra tên bến từ đúng dòng này không?",
    "Danh sách trực có ghi “Hòa quét sân đến 8 giờ, sau đó bàn giao chổi cho Lâm.” Lúc vừa qua tám giờ, ai nhận chổi?",
    "Chị bán vải nhắn “Cuộn xanh còn đủ may hai áo trẻ con.” Khách xin số mét vải còn lại. Chỉ dựa vào tin nhắn thì trả lời sao?",
]

CRAFT = [
    "Viết ba câu về buổi chợ sắp tan. Để người đọc nghe được tiếng chợ thưa dần qua tai người vá dép.",
    "Làm một cặp lục bát về vệt phấn còn trên tay mẹ sau buổi dạy cuối năm.",
    "Tả lần đầu một đứa trẻ tự vá được lỗ thủng trên áo. Kể bằng lời của nó, gói trong ba câu.",
    "Viết bốn dòng lục bát về cái võng trống sau hiên. Để tiếng kẽo kẹt xuất hiện đúng một lần.",
    "Viết đoạn ngắn về hai chị em dọn chiếc tủ cũ. Qua một món đồ tìm được, cho thấy hai người nhớ cùng một ngày rất khác nhau.",
    "Nối câu lục “Bên thềm còn chiếc hài thêu” bằng một câu bát. Cho thấy người mang hài vừa đi khỏi.",
    "Tả bếp nhà lúc cúp điện chỉ qua âm thanh và mùi. Hai câu thôi, đừng gọi tên bóng tối.",
    "Làm một cặp lục bát cho bé đọc lúc rửa chân ngoài giếng. Lời vui, đọc thành tiếng cho thuận miệng.",
    "Kể cảnh ông chờ cháu tan trường bằng ba câu. Để bàn tay ông làm một việc gì đó thay cho lời kể ông sốt ruột.",
    "Viết bốn dòng lục bát về một mẻ bánh tráng phơi gặp mưa. Dòng cuối dành cho tiếng cười của bà.",
    "Viết đoạn đối thoại bốn lượt giữa hai người chia nhau trái ổi cuối mùa. Cho thấy họ thương nhau mà không dùng chữ “thương”.",
    "Nối câu lục “Mẹ ngồi gỡ rối cuộn len” bằng một câu bát có vần với tiếng “len”. Giữ cảnh ở trong nhà.",
    "Tả chiếc ghế nhựa thấp trước tiệm hớt tóc bằng hai câu, sao cho người đọc đoán được tiệm vừa đóng cửa.",
    "Làm một cặp lục bát về bố dắt xe qua đoạn ngõ ngập. Chọn một chi tiết thật gần chân người đi.",
    "Viết ba câu về một buổi trưa hè nhìn từ dưới gầm phản. Người kể là đứa bé đang trốn ngủ.",
    "Viết bốn dòng lục bát về gánh đậu hũ đi ngang con hẻm. Mở bằng một âm thanh, kết bằng một động tác.",
    "Đổi câu “bà rất nhớ nhà” thành hai câu văn tả việc bà làm khi bóc gói lá chuối. Đừng dùng chữ “nhớ”.",
    "Làm một cặp lục bát để người bán hoa đọc lúc gom những cành cuối buổi. Lời như tự nói với mình.",
    "Kể lại một cuộc chia tay ở bến xe bằng ba câu thật ngắn. Chỉ để hai người trao nhau một vật, không cho họ nói.",
    "Viết bốn dòng lục bát về con dế lạc dưới chân chạn. Hai dòng đầu là lời đứa trẻ, hai dòng sau là lời con dế.",
]


def build_rows():
    # Interleave domains so that a judging session does not present 20 near tasks in a row.
    domains = dict(everyday=EVERYDAY, multiturn_state=STATE, vn_syntax=SYNTAX,
                   reading_ground=READING, literary_craft=CRAFT)
    if any(len(items) != 20 for items in domains.values()):
        raise ValueError("v1 requires 20 prompts in each domain")
    rows = []
    for i in range(20):
        for category, items in domains.items():
            item = items[i]
            field = "turns" if isinstance(item, list) else "prompt"
            rows.append({"id": f"ab1-{len(rows) + 1:03d}", "cat": category, field: item})
    return rows


def reference_texts(row):
    # Some SimPO records have only a tagged prompt_text. Inspect both sides
    # of conversations and preference pairs as well as individual benchmark turns.
    for field in ("prompt", "question", "user", "assistant", "prefix", "reference",
                  "prompt_text", "chosen", "rejected", "text_a", "text_b"):
        if field in row:
            yield row[field]
    for field in ("messages", "turns", "choices"):
        for turn in row.get(field, []):
            yield turn if isinstance(turn, str) else turn["content"]


def audit(rows, assets=ASSETS):
    prompts = [text for row in rows for text in reference_texts(row)]
    prompts = [unicodedata.normalize("NFC", p) for p in prompts]
    keys = Counter(_norm_overlap_key(p) for p in prompts)
    if "" in keys or max(keys.values()) != 1:
        raise ValueError("Empty or duplicate blind prompt/turn")
    required = ["sft_v5/train_sft.jsonl", "simpo_v5/train_simpo.jsonl",
                "benchmarks/vmlu_valid.jsonl", "benchmarks/harness_heldout_v2.jsonl",
                "benchmarks/multiturn_eval_v1.jsonl"]
    paths = {assets / name for name in required}
    for pattern in ("sft_v*/*.jsonl", "simpo_v*/*.jsonl", "astra_curriculum/*.jsonl",
                    "eval_prompts/*.jsonl"):
        paths.update(assets.glob(pattern))
    if not (assets / "astra_curriculum/math_logic_vn_v1.jsonl").exists():
        print("math_logic_vn_v1.jsonl: absent (optional)")
    for path in sorted(paths):
        count = 0
        with path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                fields = list(reference_texts(json.loads(line)))
                if not fields:
                    raise ValueError(f"{path}:{line_no}: no recognized text fields")
                for value in fields:
                    value = unicodedata.normalize("NFC", value)
                    if _norm_overlap_key(value) in keys or overlaps_eval(value, prompts):
                        raise ValueError(f"Blind suite overlaps {path}:{line_no}: {value[:120]}")
                count += 1
        if not count:
            raise ValueError(f"{path}: empty reference corpus")
        print(f"{path.relative_to(assets)}: {count} records, 0 overlaps")


def encoded(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def main():
    rows = build_rows()
    audit(rows)
    payload = encoded(rows)
    if OUTPUT.exists():
        if OUTPUT.read_bytes() != payload:
            raise ValueError(f"Existing frozen suite differs: {OUTPUT}")
    else:
        with OUTPUT.open("xb") as file:
            file.write(payload)
    print(f"{OUTPUT.name}: {len(rows)} cases, SHA-256 {hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
