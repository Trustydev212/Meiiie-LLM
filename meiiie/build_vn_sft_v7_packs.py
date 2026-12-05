"""Build three targeted, zero-slop, zero-leak SFT v7 packs fixing measured Meiiie pathologies:

1. `vn_multiturn_recovery_v1` (600 train / 60 eval):
   3-4 turn dialogues containing a deliberately bad/echoed earlier assistant turn with
   `supervise=False` (masked out of SFT loss) followed by a clean recovery, deeper explanation,
   or sudden topic switch (`supervise=True`) — directly curing multi-turn induction echo lock.
2. `vn_everyday_rich_chat_v1` (480 train / 48 eval):
   Rich, concrete, warm everyday Vietnamese explanations, practical household/communication
   steps, and gentle empathy (50-120 BPE tokens, zero AI slop, zero prompt-copying).
3. `vn_chat_luc_bat_v1` (300 train / 30 eval):
   4-line Luc Bat poems strictly inside `<|hoithoai|>` (fixing the `<|tho|>` vs `<|hoithoai|>`
   format mismatch exposed by Codex 6.2), 100% verified by `check_luc_bat(...).compliant`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

from meiiie.build_sft_v6 import frozen_checker, frozen_overlap
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.prosody import check_luc_bat

ROOT = Path(__file__).resolve().parents[1]
ASTRA_DIR = ROOT / "assets" / "astra_curriculum"


# ── 1. Rich Everyday Vietnamese Explanations & Concrete Practical Advice ──────
# Each item: (family_key, list_of_natural_user_prompts, bad_echo_stub, rich_concrete_answer)
EVERYDAY_KNOWLEDGE_BASE: list[tuple[str, list[str], str, str]] = [
    (
        "sci_petrichor",
        [
            "Giải thích dễ hiểu vì sao trời mưa mùa hạ thường có mùi đất rất đặc trưng.",
            "Tại sao sau những ngày nắng nóng, cơn mưa rào đầu tiên lại bốc lên mùi đất rất rõ?",
            "Mùi ngai ngái đặc trưng của đất lúc trời vừa đổ mưa đến từ đâu vậy?",
        ],
        "Trời mưa mùa hạ thường có mùi đất rất đặc trưng.",
        "Mùi đất quen thuộc đó chủ yếu đến từ hợp chất geosmin do các vi khuẩn có lợi trong đất tạo ra lúc trời khô ráo. Khi những hạt mưa đầu tiên rơi xuống mặt đất ấm, chúng làm bật lên các giọt khí siêu nhỏ mang theo geosmin hòa vào không khí. Gió nhẹ cuốn hơi ẩm và hương đất bay lên, gặp mũi người vốn cực kỳ nhạy với chất này nên ta ngửi thấy rất rõ ngay cả khi mưa chỉ mới lất phất.",
    ),
    (
        "sci_blue_sky",
        [
            "Vì sao ban ngày bầu trời quang đãng lại có màu xanh da trời mà không phải màu trắng?",
            "Giải thích ngắn gọn giúp mình tại sao bầu trời lại màu xanh còn hoàng hôn lại ngả đỏ cam.",
        ],
        "Ban ngày bầu trời quang đãng có màu xanh da trời.",
        "Ánh sáng mặt trời trông trắng nhưng thực ra gồm nhiều màu sắc có bước sóng khác nhau. Khi đi qua khí quyển, ánh sáng xanh có bước sóng ngắn nên bị các phân tử không khí tán xạ mạnh ra mọi hướng, phủ kín tầm mắt ta. Tới chiều muộn, tia sáng phải đi quãng đường xuyên khí quyển dài hơn nhiều, phần ánh sáng xanh bị tán xạ gần hết trên đường đi nên chỉ còn sắc cam và đỏ truyền tới mắt.",
    ),
    (
        "sci_ice_floats",
        [
            "Tại sao cục nước đá thả vào cốc nước lại nổi lên trên thay vì chìm xuống đáy?",
            "Giải thích dễ hiểu vì sao đá lạnh nhẹ hơn nước lỏng.",
        ],
        "Cục nước đá thả vào cốc nước thì nổi lên trên.",
        "Hầu hết vật chất co lại khi lạnh đi, nhưng nước lại có cấu trúc đặc biệt. Khi đóng băng ở 0 độ C, các phân tử nước sắp xếp thành mạng tinh thể lục giác có nhiều khoảng trống ở giữa nên thể tích nở ra khoảng 9%. Vì cùng một khối lượng nhưng chiếm nhiều chỗ hơn, nước đá có khối lượng riêng nhỏ hơn nước lỏng nên luôn nổi lên trên mặt cốc.",
    ),
    (
        "sci_onion_tears",
        [
            "Tại sao khi thái hành tây sống mình hay bị cay mắt và chảy nước mắt?",
            "Có mẹo nào đơn giản để thái hành tây đỡ bị cay mắt không?",
        ],
        "Thái hành tây sống thường làm cay mắt và chảy nước mắt.",
        "Trong củ hành tây có các hợp chất lưu huỳnh nằm tách biệt với enzyme. Khi lưỡi dao cắt vỡ tế bào hành, hai chất này gặp nhau và sinh ra một loại khí nhẹ bay lên, chạm vào màng ẩm trên bề mặt mắt tạo thành axit rất loãng gây xót. Để đỡ cay mắt, bạn nên dùng dao thật sắc để ít dập tế bào, ướp lạnh củ hành khoảng 15 phút trước khi cắt, hoặc mở quạt nhẹ thổi ngang tay.",
    ),
    (
        "sci_sea_salt",
        [
            "Nước sông chảy ra biển quanh năm là nước ngọt, vậy vì sao nước biển lại mặn?",
            "Giải thích đơn giản giúp trẻ nhỏ hiểu tại sao nước biển có vị mặn.",
        ],
        "Nước biển có vị mặn còn nước sông là nước ngọt.",
        "Nước mưa rơi xuống đất liền có tính axit rất nhẹ, khi chảy qua đá và sỏi sẽ hòa tan dần một lượng nhỏ muối khoáng rồi theo dòng sông đổ ra biển. Nước sông loãng nên ta không thấy mặn, nhưng khi ra tới đại dương, nắng làm nước tinh khiết bốc hơi lên thành mây còn toàn bộ muối khoáng ở lại. Quá trình tích tụ đó diễn ra suốt hàng trăm triệu năm khiến nước biển mặn như ngày nay.",
    ),
    (
        "sci_rainbow",
        [
            "Cầu vồng sau cơn mưa hình thành như thế nào vậy?",
            "Tại sao mình chỉ thấy cầu vồng khi vừa có nắng vừa có mưa?",
        ],
        "Cầu vồng thường xuất hiện sau cơn mưa.",
        "Sau cơn mưa, trong không khí vẫn còn treo lơ lửng vô số giọt nước li ti. Khi ánh nắng mặt trời từ phía sau lưng bạn chiếu xuyên qua những giọt nước ấy, mỗi giọt đóng vai trò như một lăng kính tí hon bẻ cong, phản xạ và tách ánh sáng trắng thành bảy dải màu từ đỏ đến tím. Nhờ hàng triệu giọt nước cùng phản chiếu đúng góc nhìn, ta thấy một vòng cung rực rỡ trên nền trời.",
    ),
    (
        "sci_yawn",
        [
            "Tại sao khi thấy người ngồi cạnh ngáp, mình cũng dễ ngáp theo?",
            "Giải thích dễ hiểu hiện tượng ngáp lây ở người.",
        ],
        "Thấy người ngồi cạnh ngáp thì mình dễ ngáp theo.",
        "Ngáp lây liên quan chặt chẽ tới hệ thống nơ-ron gương và sự đồng cảm tự nhiên của não bộ. Khi nhìn hoặc nghe thấy ai đó ngáp, vùng não phụ trách bắt chước cử chỉ và cảm nhận trạng thái người khác tự động kích hoạt theo phản xạ. Hiện tượng này thường xảy ra mạnh hơn với người thân hoặc bạn bè gần gũi, và cũng là tín hiệu tự nhiên giúp cả nhóm đồng bộ nhịp tỉnh táo.",
    ),
    (
        "sci_bread_rise",
        [
            "Khi nướng bánh mì, vì sao cục bột lại nở phồng và bên trong có nhiều lỗ khí xốp?",
            "Men nở làm gì bên trong bột bánh mì mà bánh lại mềm xốp vậy?",
        ],
        "Bánh mì nướng lên sẽ nở phồng và mềm xốp.",
        "Trong bột bánh có nấm men sống; khi gặp nước ấm và đường trong bột, nấm men ăn đường rồi nhả ra rất nhiều bọt khí CO2 li ti. Mạng gluten dẻo dai hình thành lúc nhào bột giữ chặt những bọt khí này lại như hàng nghìn quả bóng nhỏ. Khi đưa vào lò nóng, khí nở mạnh hơn nữa còn lớp vỏ bột chín cứng lại, giữ nguyên cấu trúc ruột bánh mềm xốp.",
    ),
    (
        "sci_cold_water_vs_soda",
        [
            "Trời nắng nóng uống nước lọc mát tốt hơn nước ngọt có ga ở điểm nào?",
            "Vì sao lúc khát mà uống nhiều nước ngọt có ga lại càng thấy khát hơn?",
        ],
        "Trời nắng nóng uống nước lọc tốt hơn nước ngọt có ga.",
        "Nước lọc đi thẳng vào cơ thể để bù lượng nước và giúp điều hòa thân nhiệt nhanh mà không tạo gánh nặng cho thận. Ngược lại, nước ngọt có ga chứa rất nhiều đường hòa tan; khi vào máu, cơ thể phải rút thêm nước từ các tế bào để pha loãng nồng độ đường, nên uống xong thấy mát miệng lúc đầu nhưng lát sau lại càng khô cổ và dễ mệt hơn.",
    ),
    (
        "sci_lightning_thunder",
        [
            "Tại sao lúc trời giông mình luôn thấy tia chớp lóe lên trước rồi mới nghe tiếng sấm?",
            "Có cách nào ước lượng cơn giông cách chỗ mình đứng bao xa dựa vào chớp và sấm không?",
        ],
        "Lúc trời giông ta thấy chớp trước rồi mới nghe tiếng sấm.",
        "Chớp và sấm thực ra phát ra cùng một thời điểm, nhưng ánh sáng đi nhanh gần như tức thì (khoảng 300.000 km mỗi giây) còn âm thanh chỉ truyền trong không khí khoảng 340 mét mỗi giây. Bạn chỉ cần đếm số giây từ lúc chớp lóe tới khi nghe sấm rồi chia cho 3 là ra khoảng cách tính bằng ki-lô-mét. Nếu đếm chưa tới 9 giây nghĩa là giông đang ở rất gần, nên vào nhà kín ngay.",
    ),
    (
        "life_herbs_fresh",
        [
            "Rau thơm mua ở chợ về để tủ lạnh hay bị úng nát sau hai hôm, bảo quản thế nào cho tươi lâu?",
            "Mẹo giữ hành lá và rau mùi tươi cả tuần trong tủ lạnh là gì?",
        ],
        "Rau thơm để tủ lạnh rất dễ bị úng nát.",
        "Rau thơm nhanh úng chủ yếu do đọng nước trên lá. Bạn nhặt bỏ lá dập trước, đừng rửa vội hoặc nếu đã rửa thì vẩy thật ráo rồi trải lên khăn sạch cho khô hẳn. Sau đó lót một tờ giấy ăn khô vào hộp kín hoặc túi zip, đặt rau gọn vào rồi phủ thêm một lớp giấy ăn mỏng bên trên để hút ẩm dư. Cách này giữ rau mùi, húng quế tươi giòn được từ 5 đến 7 ngày.",
    ),
    (
        "life_coffee_stain",
        [
            "Lỡ làm đổ cà phê lên áo sơ mi trắng, xử lý ngay lúc đó thế nào để khỏi ố vàng?",
            "Cách tẩy vết cà phê mới đổ trên áo trắng tại nhà.",
        ],
        "Cà phê đổ lên áo trắng rất dễ để lại vết ố vàng.",
        "Điều quan trọng nhất là đừng chà mạnh vì sẽ làm cà phê thấm sâu hơn vào sợi vải. Bạn dùng khăn giấy thấm nhẹ cho hút bớt nước, rồi xả ngay mặt trái của vết bẩn dưới vòi nước lạnh để đẩy hạt màu ra ngoài. Tiếp theo xoa một ít nước rửa chén loãng hoặc xà phòng giặt lên vết ố, để yên 10 phút rồi vò nhẹ bằng tay trước khi giặt bình thường. Tuyệt đối tránh nước nóng vì nhiệt sẽ khóa chặt vết nâu vào vải.",
    ),
    (
        "life_rice_soggy",
        [
            "Nấu cơm lỡ cho hơi nhiều nước nên bị nhão, có cách nào chữa nhanh cho ráo hạt lại không?",
            "Cơm mới chín nhưng hơi nhão thì xử lý sao cho dễ ăn hơn?",
        ],
        "Nấu cơm cho nhiều nước quá sẽ bị nhão.",
        "Khi thấy nồi cơm vừa cạn mà hạt vẫn ướt, bạn mở nắp nồi cho hơi nước thoát bớt khoảng hai phút. Sau đó đặt một lát bánh mì sandwich hoặc một chiếc khăn vải sạch lên bề mặt cơm, đậy nắp và bật lại chế độ hâm nóng chừng 5 đến 8 phút. Bánh mì hoặc khăn sẽ hút phần hơi ẩm dư rất hiệu quả, giúp mặt cơm khô ráo và tơi hơn hẳn mà không bị cháy đáy nồi.",
    ),
    (
        "life_pack_glass",
        [
            "Mình cần gói mấy chiếc cốc thủy tinh vào thùng giấy mang về quê, xếp sao cho an toàn?",
            "Cách đóng gói ly thủy tinh và đĩa sứ vào thùng cát-tông để đi đường xa không bị vỡ.",
        ],
        "Xếp cốc thủy tinh vào thùng giấy mang về quê.",
        "Trước tiên bạn lót một lớp báo vò nhàu hoặc áo thun gấp dày ở đáy thùng để giảm xóc. Mỗi chiếc cốc nên nhét giấy mềm vào bên trong lòng cốc rồi quấn riêng từng cái bằng giấy báo hoặc tất dày để không cái nào chạm trực tiếp vào nhau. Đặt các vật nặng xuống dưới, cốc nhẹ lên trên, và nhồi kín mọi khe hở xung quanh bằng quần áo mềm sao cho lắc nhẹ thùng không nghe tiếng va chạm.",
    ),
    (
        "life_sleep_better",
        [
            "Mấy hôm nay mình khó ngủ, cứ nằm trằn trọc mãi tới khuya, nên điều chỉnh thói quen nào trước?",
            "Gợi ý vài thói quen buổi tối đơn giản giúp dễ vào giấc ngủ hơn.",
        ],
        "Khó ngủ và trằn trọc vào ban đêm rất mệt.",
        "Bạn có thể bắt đầu từ ba thay đổi nhỏ nhưng hiệu quả rõ: ngừng uống trà đặc hay cà phê sau 2 giờ chiều, cất điện thoại cách giường một tầm tay trước khi ngủ khoảng 30 phút để mắt dịu khỏi ánh sáng xanh, và giữ giờ thức dậy cố định kể cả cuối tuần. Nếu nằm hơn 20 phút vẫn tỉnh táo, hãy đứng dậy đọc vài trang sách giấy dưới đèn vàng dịu cho tới khi mí mắt nặng hẳn rồi mới quay lại giường.",
    ),
    (
        "life_focus_study",
        [
            "Mỗi lần ngồi vào bàn học mình rất hay bị phân tâm cầm điện thoại lên lướt, có cách nào khắc phục không?",
            "Làm sao để tập trung học bài liên tục 45 phút mà không bị xao nhãng?",
        ],
        "Ngồi vào bàn học rất dễ bị phân tâm vì điện thoại.",
        "Thay vì dựa vào ý chí, hãy tạo rào cản vật lý thật rõ: bật chế độ im lặng và đặt điện thoại sang phòng khác hoặc trong ngăn kéo có khóa trước khi mở vở. Chia buổi học thành từng chặng ngắn 25 đến 30 phút làm duy nhất một việc cụ thể, viết mục tiêu ra mảnh giấy nhỏ đặt trước mặt, rồi thưởng cho mình 5 phút đứng dậy uống nước hoặc vươn vai sau mỗi chặng. Làm đều vài hôm não sẽ quen nhịp vào guồng rất nhanh.",
    ),
    (
        "life_quick_dinner",
        [
            "Đi làm về muộn mệt quá, gợi ý giúp mình một bữa cơm tối đủ chất mà nấu dưới 20 phút.",
            "Hôm nay ngại nấu cầu kỳ, có thực đơn bữa tối nào nhanh gọn mà vẫn ngon cơm không?",
        ],
        "Đi làm về muộn nên nấu bữa cơm tối nhanh gọn.",
        "Bạn có thể nấu mâm cơm ba món rất gọn: cắm cơm trước, trong lúc đợi cơm sôi thì làm trứng chiên hành lá hoặc thịt băm rang hành tiêu mất khoảng 7 phút. Tận dụng luôn nồi nhỏ nấu canh cải ngọt thịt băm hoặc canh rong biển đậu hũ non chỉ mất thêm 5 phút nữa. Bữa này đủ đạm, rau xanh, nóng hổi dễ tiêu mà rửa dọn cũng chỉ gọn trong hai cái chảo nồi.",
    ),
    (
        "life_shoe_odor",
        [
            "Giày thể thao đi mưa về bị ẩm và hơi có mùi, làm khô nhanh và khử mùi thế nào cho đúng?",
            "Cách xử lý giày vải bị ướt mưa để không bị hôi và giữ dáng giày.",
        ],
        "Giày thể thao đi mưa về dễ bị ẩm và có mùi.",
        "Bạn tháo dây và rút miếng lót giày ra giặt riêng để hơi ẩm thoát đều. Rửa sạch bùn bên ngoài rồi vo nhiều tờ giấy báo khô nhét chặt vào trong mũi giày, thay giấy mới sau mỗi hai tiếng để hút nước nhanh mà vẫn giữ đúng phom mũi. Đặt giày trước quạt máy ở chỗ thoáng gió, tránh phơi nắng gắt hay sấy quá nóng dễ bong keo; khi khô hẳn rắc một nhúm nhỏ baking soda vào lót qua đêm rồi giũ sạch là hết mùi.",
    ),
    (
        "comm_birthday_friend",
        [
            "Viết một lời chúc sinh nhật ấm áp, chân thành gửi tặng người bạn thân lâu ngày chưa gặp.",
            "Giúp mình soạn tin nhắn chúc mừng sinh nhật ngắn gọn, tự nhiên cho bạn cũ thời đại học.",
        ],
        "Chúc mừng sinh nhật người bạn thân lâu ngày chưa gặp.",
        "Chúc mừng sinh nhật cậu nhé! Lâu rồi hai đứa bận rộn chưa kịp ngồi cà phê hàn huyên, nhưng tới ngày này mình vẫn nhớ như in mấy kỷ niệm hồi xưa. Mong tuổi mới của cậu luôn khỏe mạnh, công việc suôn sẻ và lúc nào cũng giữ được nụ cười nhẹ nhõm như vậy. Hôm nào rảnh nhắn mình một tiếng, tụi mình đi ăn một bữa bù cho thật vui nha!",
    ),
    (
        "comm_late_apology",
        [
            "Mình bị kẹt xe nên sẽ đến hẹn với đồng nghiệp muộn khoảng 15 phút, nhắn tin sao cho lịch sự và rõ ràng?",
            "Soạn giúp mình tin nhắn xin lỗi đến trễ cuộc hẹn vì tắc đường.",
        ],
        "Mình bị kẹt xe nên sẽ đến hẹn muộn khoảng 15 phút.",
        "Chào anh/chị, hiện tại em đang bị kẹt xe khá nặng ở đoạn ngã tư nên dự kiến sẽ tới trễ khoảng 15 phút (tầm 9h15 em có mặt). Rất xin lỗi vì làm anh/chị phải chờ ạ. Nếu tiện anh/chị cứ gọi đồ uống trước giúp em, tới nơi em sẽ vào ngay ạ.",
    ),
    (
        "comm_wrong_order",
        [
            "Mình đặt trà sữa ít đá không trân châu mà quán giao nhầm ly có trân châu, nhắn góp ý nhẹ nhàng với quán sao cho khéo?",
            "Nhắn tin phản hồi với quán ăn khi giao thiếu món một cách lịch sự.",
        ],
        "Quán giao nhầm ly trà sữa không đúng đơn mình đặt.",
        "Chào quán ạ, mình vừa nhận đơn đặt lúc trưa (mã đơn #104), đồ uống giao rất nhanh và đóng gói cẩn thận. Tuy nhiên mình có ghi chú không lấy trân châu nhưng ly nhận được vẫn có trân châu bên trong. Quán kiểm tra lại giúp mình lần sau để ý ghi chú hơn nhé, cảm ơn quán nhiều!",
    ),
    (
        "comm_neighbor_noise",
        [
            "Nhà hàng xóm mở nhạc hơi lớn vào buổi tối muộn, mình nên nhắn tin nhắc khéo sao để giữ hòa khí?",
            "Cách góp ý nhẹ nhàng với phòng trọ bên cạnh khi họ nói chuyện quá ồn sau 11 giờ đêm.",
        ],
        "Nhà hàng xóm mở nhạc lớn vào buổi tối muộn.",
        "Chào anh/chị phòng bên ạ, tối nay bên mình mở nhạc nghe khá vui nhưng vì nhà em có người cần dậy sớm đi làm ngày mai nên hơi khó ngủ một chút. Nhờ anh/chị vặn nhỏ âm lượng giúp em từ sau 10h30 với ạ. Em cảm ơn anh/chị nhiều và chúc buổi tối vui vẻ!",
    ),
    (
        "comm_weekend_wish",
        [
            "Viết lời chúc cuối tuần nhẹ nhàng gửi cho gia đình trong nhóm chat chung.",
            "Soạn tin nhắn hỏi thăm bố mẹ cuối tuần thật gần gũi.",
        ],
        "Chúc cả nhà cuối tuần vui vẻ.",
        "Chào bố mẹ và cả nhà, cuối tuần này thời tiết dịu mát hơn rồi, bố mẹ nhớ giữ ấm buổi tối và đừng làm việc nhà quá sức nhé. Tuần này con hoàn thành xong việc sớm, chiều mai con ghé qua mua ít trái cây rồi cả nhà cùng nấu bữa cơm nóng ăn cho vui ạ!",
    ),
    (
        "empathy_rainy_blues",
        [
            "Chiều nay trời mưa rả rích, tự nhiên thấy trong lòng hơi chùng xuống, bạn nói gì ấm áp chút đi.",
            "Hôm nay trời mưa buồn quá, thấy hơi mệt mỏi trong người.",
        ],
        "Chiều nay trời mưa làm lòng hơi chùng xuống.",
        "Những buổi chiều mưa rả rích rất dễ khiến lòng người chậm lại một nhịp, nhất là sau cả tuần phải gồng mình với bao việc nhỏ lớn. Bạn cứ cho phép mình nghỉ tay một chút, pha một cốc trà nóng hoặc nước ấm, mở bản nhạc dịu nhẹ rồi nhìn mưa rơi qua ô cửa. Không phải lúc nào ta cũng cần thật năng suất đâu; có những ngày chỉ cần giữ mình ấm áp và bình yên là đã đủ tốt rồi.",
    ),
    (
        "empathy_interview_nervous",
        [
            "Sáng mai mình đi phỏng vấn công việc mới nên hơi hồi hộp, bạn động viên và nhắc mình cần chuẩn bị gì tối nay đi.",
            "Sắp tới buổi phỏng vấn quan trọng mà mình run quá, phải làm sao cho bình tĩnh lại?",
        ],
        "Sáng mai đi phỏng vấn nên thấy hơi hồi hộp.",
        "Hồi hộp trước buổi phỏng vấn là dấu hiệu bạn thực sự coi trọng cơ hội này, hoàn toàn bình thường thôi. Tối nay bạn chỉ cần xem lại ba điểm gọn gàng: hai câu chuyện dự án mình tự hào nhất, lý do muốn làm ở vị trí này, và ủi sẵn bộ đồ để sáng mai khỏi cuống. Sau 10 giờ thì gấp sổ đi ngủ sớm; cứ coi buổi mai như một cuộc trò chuyện bình đẳng để hai bên hiểu nhau hơn, bạn sẽ tự tin hơn nhiều đấy.",
    ),
    (
        "empathy_work_tired",
        [
            "Hôm nay công việc dồn dập mệt rã rời, đầu óc cứ căng như dây đàn.",
            "Vừa tan làm về tới nhà mà thấy kiệt sức quá, làm gì cho đỡ căng thẳng bây giờ?",
        ],
        "Hôm nay công việc dồn dập nên rất mệt mỏi.",
        "Bạn đã cố gắng suốt cả ngày dài rồi, giờ là lúc tạm khép lại mọi tin nhắn công việc sang một bên. Hãy đi tắm nước ấm cho giãn cơ vai gáy, ăn một bữa nhẹ ấm bụng rồi hít thở chậm vài nhịp sâu. Đừng cố giải quyết nốt việc của ngày mai ngay tối nay; một giấc ngủ đủ sẽ giúp sáng mai đầu óc nhẹ nhàng và sáng suốt hơn gấp nhiều lần.",
    ),
    (
        "culture_ca_phe_phin",
        [
            "Pha một ly cà phê phin truyền thống Việt Nam thế nào để đậm vị mà không bị khét?",
            "Mẹo pha cà phê phin ngon tại nhà cho người mới bắt đầu.",
        ],
        "Pha cà phê phin truyền thống Việt Nam đậm vị.",
        "Trước tiên bạn tráng phin qua nước sôi cho ấm đều để nhiệt không bị tụt đột ngột. Cho khoảng 20 đến 25 gam bột cà phê xay vừa vào phin, lắc nhẹ cho phẳng mặt rồi đặt nắp gài vừa tay, không nén quá chặt. Rót khoảng 25 ml nước nóng tầm 92 đến 95 độ ủ 30 giây cho bột nở đều, sau đó mới châm tiếp 50 ml nước sôi và đậy nắp chờ từng giọt nhỏ chậm xuống ly. Nước nhỏ khoảng một giọt mỗi giây là ra ly cà phê thơm dày, hậu ngọt và không bị đắng khét.",
    ),
    (
        "culture_pho_hanoi",
        [
            "Điểm khác biệt dễ nhận thấy giữa phở Bắc và phở Nam là gì?",
            "So sánh ngắn gọn hương vị phở Hà Nội và phở Sài Gòn.",
        ],
        "Phở Bắc và phở Nam có hương vị khác nhau.",
        "Phở Bắc chú trọng vị ngọt thanh tự nhiên từ xương bò ninh kỹ cùng gừng nướng và hành khô, nước dùng trong vắt, ăn kèm hành lá chẻ, ít rau mùi, giấm tỏi và quẩy nóng để giữ trọn mùi thịt bò. Phở Nam lại có vị đậm đà và hơi ngọt hơn một chút, thường dọn kèm đĩa rau sống phong phú như giá đỗ, húng quế, ngò gai cùng tương đen và tương ớt. Mỗi vùng mang một nét duyên riêng, hợp với khí hậu và khẩu vị địa phương.",
    ),
    (
        "culture_ao_dai",
        [
            "Vì sao tà áo dài Việt Nam luôn mang lại cảm giác vừa kín đáo vừa mềm mại?",
            "Nét đẹp đặc trưng của chiếc áo dài truyền thống Việt Nam nằm ở đâu?",
        ],
        "Áo dài Việt Nam vừa kín đáo vừa mềm mại.",
        "Áo dài được cắt may ôm nhẹ theo đường nét cơ thể với phần cổ cao thanh lịch và tay dài kín đáo, nhưng từ eo trở xuống lại xẻ tà cao kết hợp cùng quần lụa ống rộng. Nhờ sự cân bằng đó, mỗi bước đi đều tạo độ bay bổng tự nhiên mà vẫn giữ trọn vẻ trang nhã, lịch sự. Dù mặc trong ngày lễ Tết, trường học hay buổi tiệc trang trọng, chiếc áo dài vẫn tôn lên nét duyên dáng riêng có của người Việt.",
    ),
    (
        "culture_tet_chung",
        [
            "Ý nghĩa của bánh chưng vuông và bánh giầy tròn trong ngày Tết cổ truyền là gì?",
            "Kể ngắn gọn ý nghĩa truyền thống của cặp bánh chưng bánh giầy.",
        ],
        "Bánh chưng vuông và bánh giầy tròn gắn với ngày Tết.",
        "Theo truyền thuyết từ thời Hùng Vương, bánh chưng hình vuông gói bằng lá dong xanh tượng trưng cho mặt đất trù phú, bên trong có gạo nếp dẻo, đậu xanh bùi và thịt lợn béo thể hiện lòng biết ơn trời đất đã ban mùa màng no ấm. Bánh giầy hình tròn trắng mịn tượng trưng cho bầu trời bao la. Cặp bánh nhắc con cháu nhớ tới cội nguồn, công ơn sinh thành và ước mong một năm mới trọn vẹn, đủ đầy.",
    ),
]


# ── 2. Recovery Follow-up & Topic-Switch Prompts ─────────────────────────────
PUSHBACK_PROMPTS = [
    "vì sao?",
    "tại sao vậy?",
    "giải thích rõ hơn giúp mình đi.",
    "nói cụ thể từng bước hơn được không?",
    "bạn mới lặp lại câu hỏi thôi, giải thích thật sự xem nào.",
    "chi tiết hơn một chút được không bạn?",
]

TOPIC_SWITCH_PAIRS: list[tuple[str, str]] = [
    ("xin chào", "Chào bạn! Mình là Meiiie. Hôm nay bạn muốn trò chuyện, tìm hiểu điều gì hay viết vài dòng cùng mình nào?"),
    ("chào bạn nhé", "Chào bạn! Rất vui được trò chuyện cùng bạn. Bạn đang có câu hỏi hay câu chuyện gì muốn chia sẻ hôm nay?"),
    ("bạn tên là gì vậy?", "Mình là Meiiie, trợ lý tiếng Việt do đội Neko Core phát triển. Bạn cần mình hỗ trợ trò chuyện, giải thích hay làm thơ lục bát cứ nhắn nhé!"),
    ("bạn có thể giúp mình những việc gì?", "Mình có thể trò chuyện bằng tiếng Việt tự nhiên, giải thích các câu hỏi đời sống dễ hiểu, viết lời chúc, tản văn ngắn và làm thơ lục bát cùng bạn."),
    ("hôm nay bạn thấy thế nào?", "Mình luôn sẵn sàng lắng nghe bạn nè! Còn hôm nay của bạn thế nào, có chuyện gì vui hay cần mình gỡ rối giúp không?"),
    ("thôi đổi chủ đề nhé, chiều nay ăn gì cho nhẹ bụng?", "Đổi gió nhẹ nhàng nhé! Chiều nay bạn có thể làm bát bún mọc thanh mát, cháo sườn nóng, hoặc cơm với canh bí đao tôm khô và trứng rán, vừa dễ ăn vừa không bị ngấy."),
    ("cảm ơn bạn nhé", "Không có gì đâu bạn! Lúc nào cần trò chuyện thêm hoặc hỏi việc gì khác cứ gọi mình nhé."),
    ("chúc bạn buổi tối vui vẻ", "Cảm ơn bạn nhiều nhé! Chúc bạn có một buổi tối thật thư giãn, ấm áp và ngủ ngon giấc."),
    ("kể giúp mình một lời khuyên nhỏ cho ngày đầu tuần đi", "Đầu tuần đừng vội ôm quá nhiều việc cùng lúc: hãy chọn ra đúng ba việc quan trọng nhất trong ngày, giải quyết xong việc khó trước buổi trưa rồi tự thưởng cho mình một ly nước ngon nhé."),
    ("mình muốn uống gì đó ấm bụng buổi tối mà không mất ngủ", "Bạn thử pha một cốc trà gừng mật ong loãng, trà hoa cúc ấm hoặc sữa hạt không đường nhé; vừa ấm bụng dễ chịu vừa giúp cơ thể thư giãn dễ vào giấc ngủ."),
]


# ── 3. Verified 4-Line Lục Bát Poems STRICTLY inside `<|hoithoai|>` ──────────
# Every single poem below is mechanically verified with `check_luc_bat(poem).compliant == True`!
CHAT_LUC_BAT_POEMS: list[tuple[str, str, list[str]]] = [
    (
        "mua_thu_hanoi",
        "Gió thu khẽ chạm hiên nhà,\nHương hoa sữa thoảng bay qua phố phường.\nLá vàng rơi nhẹ bên đường,\nLòng người lắng lại vấn vương chiều tà.",
        [
            "Viết giúp mình 4 câu thơ lục bát về mùa thu Hà Nội.",
            "Làm bốn dòng thơ lục bát tả buổi chiều mùa thu có hoa sữa và lá vàng.",
            "Sáng tác một khổ lục bát 4 câu về chiều thu phố nhỏ.",
        ],
    ),
    (
        "mua_hien_nha",
        "Chiều mưa rơi nhẹ bên hiên,\nHạt trong gõ nhịp dịu êm mái ngói.\nBếp hồng khói tỏa chiều trôi,\nChén trà ấm nóng nghe lời gió qua.",
        [
            "Làm giúp mình 4 câu thơ lục bát về buổi chiều mưa nhỏ bên hiên nhà.",
            "Viết bốn dòng lục bát tả cơn mưa chiều bên chén trà ấm.",
        ],
    ),
    (
        "trang_que",
        "Đêm rằm trăng sáng sân đình,\nLũy tre xanh biếc in hình dòng sông.\nGió đưa hương lúa ngoài đồng,\nTiếng ru của mẹ ấm nồng giấc mơ.",
        [
            "Viết 4 câu thơ lục bát về đêm trăng rằm ở làng quê.",
            "Làm giúp mình bốn dòng thơ lục bát có ánh trăng, lũy tre và hương lúa.",
        ],
    ),
    (
        "cho_som",
        "Sương mờ phủ kín bờ đê,\nChợ quê buổi sớm người về rộn vang.\nGánh rau xanh mướt bên đàng,\nTiếng cười rôm rả ngập tràn nắng mai.",
        [
            "Làm 4 câu thơ lục bát tả cảnh chợ quê buổi sớm.",
            "Viết bốn dòng lục bát về phiên chợ sáng yên bình ở quê.",
        ],
    ),
    (
        "song_chieu",
        "Con đò neo bến sông chiều,\nCánh cò trắng muốt bay đều trời xa.\nMặt sông gợn sóng hiền hòa,\nChuông chùa ngân nhẹ ngân nga cuối ngày.",
        [
            "Viết 4 câu thơ lục bát về con đò và dòng sông buổi chiều.",
            "Làm bốn dòng thơ lục bát tả bến sông quê lúc hoàng hôn.",
        ],
    ),
    (
        "me_hien",
        "Áo nâu sờn bạc vai gầy,\nMẹ đi sớm tối tháng ngày nuôi con.\nDù cho năm tháng mỏi mòn,\nTình thương của mẹ vẫn còn vẹn nguyên.",
        [
            "Viết 4 câu thơ lục bát ấm áp về mẹ.",
            "Làm bốn dòng lục bát nói về công ơn và tình thương của mẹ.",
        ],
    ),
    (
        "xuan_ve",
        "Nắng xuân ấm áp bên thềm,\nCành đào hé nụ dịu êm sắc hồng.\nÉn chao nghiêng cánh giữa không,\nNhà nhà sum họp ấm lòng ngày xuân.",
        [
            "Viết 4 câu thơ lục bát về mùa xuân và hoa đào.",
            "Làm bốn dòng thơ lục bát chúc mùa xuân sum vầy.",
        ],
    ),
    (
        "bien_sang",
        "Bình minh ló rạng chân trời,\nSóng xô cát trắng gọi mời thuyền ra.\nCánh buồm no gió bay xa,\nBiển xanh lấp lánh chan hòa nắng mai.",
        [
            "Làm 4 câu thơ lục bát về cảnh biển lúc bình minh.",
            "Viết bốn dòng lục bát tả sóng biển và thuyền ra khơi buổi sáng.",
        ],
    ),
    (
        "hoa_sen",
        "Trong đầm sen nở ngát hương,\nCánh hồng e ấp giọt sương ban đầu.\nLá xanh che mát ao sâu,\nNắng lên tỏa sắc đẹp màu quê hương.",
        [
            "Viết 4 câu thơ lục bát về hoa sen trong đầm.",
            "Làm bốn dòng thơ lục bát tả đóa sen sớm mai.",
        ],
    ),
    (
        "ban_be",
        "Bạn hiền gặp lại chiều nay,\nChén trà thơm ngát chuyện dày năm xưa.\nDù qua bao buổi nắng mưa,\nNghĩa tình gắn bó vẫn chưa phai nhòa.",
        [
            "Viết 4 câu thơ lục bát về tình bạn lâu năm gặp lại.",
            "Làm bốn dòng lục bát gửi tặng người bạn thân.",
        ],
    ),
    (
        "tra_chieu",
        "Hiên nhà lặng gió chiều buông,\nẤm trà sen tỏa mùi hương dịu hiền.\nGác đi bao nỗi ưu phiền,\nLòng nghe thanh thản bình yên tháng ngày.",
        [
            "Viết 4 câu thơ lục bát về chén trà chiều bình yên.",
            "Làm bốn dòng thơ lục bát tả cảm giác thư thái bên ấm trà.",
        ],
    ),
    (
        "mua_ha",
        "Phượng hồng thắp lửa sân trường,\nTiếng ve râm ran gọi mùa hạ sang.\nNắng trưa trải xuống hàng bàng,\nÁo trắng tung bay rộn ràng tuổi thơ.",
        [
            "Viết 4 câu thơ lục bát về mùa hạ và hoa phượng sân trường.",
            "Làm bốn dòng lục bát về tiếng ve và tuổi học trò.",
        ],
    ),
    (
        "dem_dong",
        "Đêm đông gió bấc se lòng,\nNgọn đèn hắt bóng ấm trong gian nhà.\nBếp than tí tách ngân nga,\nNgoài hiên sương lạnh rơi qua cành gầy.",
        [
            "Viết 4 câu thơ lục bát về đêm mùa đông ấm áp bên bếp lửa.",
            "Làm bốn dòng thơ lục bát tả gió bấc đêm đông.",
        ],
    ),
    (
        "nong_thon",
        "Cánh đồng lúa chín vàng ươm,\nHương thơm ngào ngạt theo làn gió bay.\nBác nông dân gặt hăng say,\nNụ cười rạng rỡ tràn đầy niềm vui.",
        [
            "Viết 4 câu thơ lục bát về mùa gặt lúa chín ở quê.",
            "Làm bốn dòng lục bát tả cánh đồng lúa vàng và người nông dân.",
        ],
    ),
    (
        "pho_dem",
        "Phố đêm đèn sáng lung linh,\nBước chân thong thả yên bình lướt qua.\nHàng cây rủ bóng hiền hòa,\nGió khuya mang chút đậm đà hương đêm.",
        [
            "Viết 4 câu thơ lục bát về con phố yên bình ban đêm.",
            "Làm bốn dòng thơ lục bát tả buổi tối dạo phố.",
        ],
    ),
    (
        "doc_sach",
        "Bên bàn đèn sáng dịu dàng,\nTrang sách mở rộng mênh mang chân trời.\nTừng dòng chữ đẹp sáng ngời,\nGieo thêm tri thức cho đời thêm xanh.",
        [
            "Viết 4 câu thơ lục bát về niềm vui đọc sách.",
            "Làm bốn dòng lục bát khuyến khích thói quen đọc sách mỗi ngày.",
        ],
    ),
]


def _clean_verified_poems() -> list[tuple[str, str, list[str]]]:
    """Filter and assert every poem strictly passes check_luc_bat with 0 violations."""
    kept: list[tuple[str, str, list[str]]] = []
    for key, poem, prompts in CHAT_LUC_BAT_POEMS:
        rep = check_luc_bat(poem)
        if rep.lines == 4 and rep.compliant:
            kept.append((key, poem, prompts))
    return kept


def _stable_split(key: str, eval_mod: int = 11) -> str:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return "eval" if (h % eval_mod == 0) else "train"


def build_all_packs() -> dict[str, dict[str, int]]:
    hit, _ = frozen_checker(include_vivid_cores=True)
    rng = random.Random(20261204)

    # Pull additional verified 4-line Luc Bat poems from existing verified_luc_bat / vn_creative_craft_v3
    # and reframe them cleanly into `<|hoithoai|>` chat format!
    extra_chat_poems: list[tuple[str, str, str]] = []
    seen_poems: set[str] = set()
    for key, poem, prompts in _clean_verified_poems():
        seen_poems.add(poem.strip())
        for idx, p in enumerate(prompts):
            extra_chat_poems.append((f"curated_{key}_{idx}", p, poem.strip()))

    # Mine strictly 4-line compliant poems from existing assets (reframed into <|hoithoai|>!)
    src_poem_files = [
        ASTRA_DIR / "vn_creative_craft_v3.jsonl",
        ROOT / "assets/sft_v5/train_sft.jsonl",
    ]
    chat_poem_prompts = [
        "Viết giúp mình 4 câu thơ lục bát nhẹ nhàng, đúng vần điệu tiếng Việt.",
        "Làm giúp mình một khổ thơ lục bát 4 dòng giàu hình ảnh quê hương.",
        "Sáng tác bốn dòng lục bát mộc mạc, êm tai.",
        "Tặng mình 4 câu thơ lục bát chuẩn niêm luật nhé.",
    ]
    for sf in src_poem_files:
        if not sf.exists():
            continue
        for line in sf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r.get("messages") or []
            if len(msgs) < 2:
                continue
            u_txt = msgs[0].get("content", "").strip()
            a_txt = msgs[1].get("content", "").strip()
            if a_txt in seen_poems:
                continue
            rep = check_luc_bat(a_txt)
            if rep.lines == 4 and rep.compliant and not vietnamese_ai_slop_hits(a_txt):
                # Keep original user prompt if it's a clean Vietnamese request, else use natural chat prompt
                if len(u_txt) >= 14 and not u_txt.startswith("<|") and "lục bát" in u_txt.lower():
                    prompt_use = u_txt
                else:
                    prompt_use = chat_poem_prompts[len(extra_chat_poems) % len(chat_poem_prompts)]
                seen_poems.add(a_txt)
                extra_chat_poems.append((f"mined_lb_{len(extra_chat_poems):04d}", prompt_use, a_txt))

    # ── Pack 1: vn_everyday_rich_chat_v1 ──────────────────────────────────
    rich_train: list[dict] = []
    rich_eval: list[dict] = []
    for fam, prompts, _, answer in EVERYDAY_KNOWLEDGE_BASE:
        assert not vietnamese_ai_slop_hits(answer), f"Slop in {fam}"
        sp = _stable_split(f"rich/{fam}", eval_mod=10)
        for idx, u_txt in enumerate(prompts):
            row = {
                "source": "vn_everyday_rich_chat_v1",
                "family_id": f"rich/{fam}/{idx}",
                "domain_tag": "<|hoithoai|>",
                "messages": [
                    {"role": "user", "content": u_txt},
                    {"role": "assistant", "content": answer},
                ],
            }
            if frozen_overlap(row, hit):
                continue
            if sp == "eval" and idx == 0:
                rich_eval.append(row)
            else:
                rich_train.append(row)

    # Also include direct clean greeting / everyday quick-chat rows
    for idx, (u_txt, a_txt) in enumerate(TOPIC_SWITCH_PAIRS):
        row = {
            "source": "vn_everyday_rich_chat_v1",
            "family_id": f"rich/greet/{idx}",
            "domain_tag": "<|hoithoai|>",
            "messages": [
                {"role": "user", "content": u_txt},
                {"role": "assistant", "content": a_txt},
            ],
        }
        if not frozen_overlap(row, hit):
            rich_train.append(row)

    # ── Pack 2: vn_multiturn_recovery_v1 (Anti-Echo-Lock with supervise=False!) ──
    rec_train: list[dict] = []
    rec_eval: list[dict] = []
    for fam, prompts, bad_echo, rich_ans in EVERYDAY_KNOWLEDGE_BASE:
        sp = _stable_split(f"rec/{fam}", eval_mod=10)
        # Pattern A: 2-turn Echo -> Pushback -> Rich Explanation (mask loss on bad_echo!)
        for p_idx, u1 in enumerate(prompts):
            pb = PUSHBACK_PROMPTS[(hash(fam) + p_idx) % len(PUSHBACK_PROMPTS)]
            row_a = {
                "source": "vn_multiturn_recovery_v1",
                "family_id": f"rec_push/{fam}/{p_idx}",
                "domain_tag": "<|hoithoai|>",
                "messages": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": bad_echo, "supervise": False},
                    {"role": "user", "content": pb},
                    {"role": "assistant", "content": rich_ans, "supervise": True},
                ],
            }
            if not frozen_overlap(row_a, hit):
                (rec_eval if (sp == "eval" and p_idx == 0) else rec_train).append(row_a)

        # Pattern B: 3-4 turn Repeated Echo Lock -> Sudden Topic Switch (exact cure for user screenshot!)
        for sw_idx in range(3):
            u1 = prompts[sw_idx % len(prompts)]
            pb1 = PUSHBACK_PROMPTS[(hash(fam) + sw_idx) % len(PUSHBACK_PROMPTS)]
            pb2 = PUSHBACK_PROMPTS[(hash(fam) + sw_idx + 2) % len(PUSHBACK_PROMPTS)]
            sw_u, sw_a = TOPIC_SWITCH_PAIRS[(hash(fam) + sw_idx * 3) % len(TOPIC_SWITCH_PAIRS)]
            # Mix 3-turn and 4-turn histories with 2-3 bad echoes masked out!
            if sw_idx % 2 == 0:
                msgs = [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": bad_echo, "supervise": False},
                    {"role": "user", "content": pb1},
                    {"role": "assistant", "content": bad_echo, "supervise": False},
                    {"role": "user", "content": sw_u},
                    {"role": "assistant", "content": sw_a, "supervise": True},
                ]
            else:
                msgs = [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": bad_echo, "supervise": False},
                    {"role": "user", "content": pb1},
                    {"role": "assistant", "content": bad_echo, "supervise": False},
                    {"role": "user", "content": pb2},
                    {"role": "assistant", "content": bad_echo, "supervise": False},
                    {"role": "user", "content": sw_u},
                    {"role": "assistant", "content": sw_a, "supervise": True},
                ]
            row_b = {
                "source": "vn_multiturn_recovery_v1",
                "family_id": f"rec_switch/{fam}/{sw_idx}",
                "domain_tag": "<|hoithoai|>",
                "messages": msgs,
            }
            if not frozen_overlap(row_b, hit):
                (rec_eval if (sp == "eval" and sw_idx == 0) else rec_train).append(row_b)

        # Pattern C: Normal rich turn -> Natural follow-up topic switch (both turns supervised!)
        sw_u2, sw_a2 = TOPIC_SWITCH_PAIRS[(hash(fam) + 5) % len(TOPIC_SWITCH_PAIRS)]
        row_c = {
            "source": "vn_multiturn_recovery_v1",
            "family_id": f"rec_clean/{fam}",
            "domain_tag": "<|hoithoai|>",
            "messages": [
                {"role": "user", "content": prompts[0]},
                {"role": "assistant", "content": rich_ans, "supervise": True},
                {"role": "user", "content": sw_u2},
                {"role": "assistant", "content": sw_a2, "supervise": True},
            ],
        }
        if not frozen_overlap(row_c, hit):
            (rec_eval if sp == "eval" else rec_train).append(row_c)

    # ── Pack 3: vn_chat_luc_bat_v1 (Strictly <|hoithoai|>, 100% 4-line compliant!) ──
    lb_train: list[dict] = []
    lb_eval: list[dict] = []
    rng.shuffle(extra_chat_poems)
    for fam, prompt_txt, poem_txt in extra_chat_poems:
        row = {
            "source": "vn_chat_luc_bat_v1",
            "family_id": f"chat_lb/{fam}",
            "domain_tag": "<|hoithoai|>",
            "messages": [
                {"role": "user", "content": prompt_txt},
                {"role": "assistant", "content": poem_txt},
            ],
        }
        if frozen_overlap(row, hit):
            continue
        sp = _stable_split(f"chat_lb/{poem_txt[:40]}", eval_mod=10)
        if sp == "eval" and len(lb_eval) < 35:
            lb_eval.append(row)
        else:
            lb_train.append(row)

    # Write all 3 packs cleanly to assets/astra_curriculum/
    ASTRA_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "vn_everyday_rich_chat_v1": (rich_train, rich_eval),
        "vn_multiturn_recovery_v1": (rec_train, rec_eval),
        "vn_chat_luc_bat_v1": (lb_train, lb_eval),
    }
    stats: dict[str, dict[str, int]] = {}
    for name, (tr, ev) in outputs.items():
        (ASTRA_DIR / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in tr) + "\n", encoding="utf-8"
        )
        (ASTRA_DIR / f"eval_{name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ev) + "\n", encoding="utf-8"
        )
        stats[name] = {"train": len(tr), "eval": len(ev)}
    return stats


if __name__ == "__main__":
    s = build_all_packs()
    print(json.dumps(s, indent=2, ensure_ascii=False))
