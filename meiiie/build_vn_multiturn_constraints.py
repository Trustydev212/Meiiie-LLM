"""Build and audit the scenario-disjoint Vietnamese dialogue curriculum on CPU.

Run with py -m meiiie.build_vn_multiturn_constraints from the project root.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unicodedata

from tokenizers import Tokenizer

from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS, _norm_overlap_key, overlaps_eval
from meiiie.build_sft_v6 import ASSETS, FROZEN, MAX_LEN, TOKENIZER, read_rows
from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.semantic_eval import has_self_contradiction, is_prompt_echo
from meiiie.verifiers_vn import verify_format_constraints, verify_grounded_reading

SOURCE = "vn_multiturn_constraints_v1"
OUT = ASSETS / "astra_curriculum"
DOMAIN = "<|hoithoai|>"
NAMES = "Miên Diệp Yến Nhã Đan Sâm Thục Tùng Quyên Khiêm Duy Uyên Kiệt Hiền Khôi Nghi".split()


def upper_first(s):
    return s[:1].upper() + s[1:]


def row(family, turns, **evidence):
    return dict(source=SOURCE, domain_tag=DOMAIN, family_id=family,
                messages=[dict(role=role, content=value) for pair in turns
                          for role, value in zip(("user", "assistant"), pair)],
                verification=evidence)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# Each block describes a real change of plan. x is the field being edited;
# y is independent information supplied only in the first exchange.
# Layout: id | x options | y options | opening | response | edit | follow-up | final.
STATE = """
ban_doc|Miên,Diệp,Nhã,Đan,Uyên|Sa Đéc,Bảo Lộc,Sa Pa|Mình đăng ký đọc truyện qua đài với tên {x}, quê ở {y}.|Mình ghi cả tên lẫn quê để giới thiệu trước giờ đọc.|giới thiệu mình bằng tên {x} nhé|Đến lượt mình thì bạn giới thiệu tên và quê thế nào?|Xin mời bạn {x} đến từ {y}.
que_ngoai|Gò Công,Đồng Xoài,Cao Lãnh,Trà Vinh,Phan Rang|dì út,bà ngoại,cậu cả|Mình kể chuyện quê ngoại ở {x} qua lời của {y}.|Mình sẽ để người trong nhà kể chuyện quê mình.|quê ngoại mình ở {x} mới đúng|Nhắc mình địa danh với người kể để mình thu đoạn mở đầu.|Chuyện về {x} do {y} của bạn kể.
mon_tu|cháo sườn,cơm nắm,bánh giò,mì trộn,xôi đậu|nước vối,trà gạo,nước sả|Bữa khuya mình thích nhất là {x}, uống kèm {y}.|Mình nhớ cả món ăn lẫn đồ uống rồi.|món mình thích nhất phải là {x}|Nếu chuẩn bị đúng ý mình thì dọn những gì?|Một phần {x} với một cốc {y}.
ngay_thu|sáng thứ hai,chiều thứ tư,sáng thứ sáu,chiều thứ ba,sáng chủ nhật|phòng tiêu âm,buồng thu nhỏ,phòng nhạc|Mình hẹn người đọc lời dẫn vào {x} ở {y}.|Mình ghi lịch thu lời dẫn rồi.|dời buổi thu sang {x}|Đọc lại lịch cho người đọc lời dẫn giúp mình.|Buổi thu diễn ra vào {x} ở {y}.
gio_bot|năm giờ,sáu giờ rưỡi,bảy giờ,tám giờ rưỡi,chín giờ|bột gạo,bột kê,bột ngô|Đồng hồ báo {x} để mình dậy xay {y}.|Mình nhớ đây là giờ dậy xay bột.|để chuông lúc {x} thôi|Sáng ra chuông kêu lúc nào, để mình làm gì ấy nhỉ?|Chuông kêu lúc {x} để bạn dậy xay {y}.
tien_khung|tám chục nghìn,một trăm nghìn,bảy chục nghìn,chín chục nghìn,sáu chục nghìn|gỗ thông,gỗ xoan,tre ép|Mình dành {x} làm cái khung bằng {y}.|Mình ghi khoản dành cho cái khung rồi.|mình chỉ dành {x} cho cái khung thôi|Nhắc lại mức chi và vật liệu để mình hỏi thợ.|Bạn tính chi {x} cho khung bằng {y}.
so_tay|Mắt biếc,Dế Mèn phiêu lưu ký,Gió lạnh đầu mùa,Tuổi thơ dữ dội,Búp sen xanh|sổ gáy xoắn,sổ bìa nâu,sổ da|Mình định chép cảm nghĩ về cuốn “{x}” vào {y}.|Mình ghi lại cuốn bạn chọn cho buổi viết.|thay bằng cuốn “{x}” nhé|Lát viết thì lấy sổ nào, viết về cuốn nào?|Bạn lấy {y} để viết về “{x}”.
tho_an|cỏ voi,cỏ sả,cỏ mần trầu,cỏ lông tây,cỏ chỉ|thỏ tai cụp,thỏ xám,thỏ đốm|Mình đang ghi sổ xem con {y} nhà mình thích loại cỏ nào nhất. Hôm qua mình ghi là {x}.|Bạn đang theo dõi món khoái khẩu của nó.|nhìn mấy bữa nay thì nó mê {x} nhất|Ghi lại giúp mình cả con vật lẫn loại cỏ nó mê.|Con {y} nhà bạn mê {x} nhất.
duong_di|đường ven đầm,lối qua rừng tràm,đường qua xóm gốm,lối men bờ kênh,đường sau đê|xe đạp,xe máy,xe điện|Chuyến đi chụp cò lần này mình sẽ theo {x} bằng {y}.|Mình đã ghi lại lộ trình đi chụp cò.|chọn {x} cho chuyến này|Ghép lại thành một dòng cho người đi cùng xem với.|Bạn đi {y} theo {x}.
men_gom|xanh rêu,trắng ngà,nâu mật,vàng rơm,xám tro|miệng loe,đáy bằng,cổ cao|Mình đặt bình {y}, phủ men {x}.|Mình nhớ dáng bình và màu men bạn chọn.|phủ men {x} giúp mình|Đọc lại mẫu bình để mình duyệt trước khi nung.|Mẫu {y}, men {x}.
size_nhan|cỡ 10,cỡ 12,cỡ 14,cỡ 16,cỡ 18|mặt trơn,mặt khắc sóng,mặt hình lá|Chiếc nhẫn {y} mình đeo vừa {x}.|Mình ghi theo cỡ tay bạn vừa thử.|ngón này phải đeo {x}|Vậy nói với thợ làm chiếc nào thì vừa?|Làm nhẫn {y}, {x}.
lan_dieu|nhịp đôi,nhịp ba,nhịp bốn,nhịp sáu,nhịp tám|đoạn dạo,đoạn kết,khúc giữa|Trong bản tập mình đánh dấu {y} chơi theo {x}.|Mình đã chú ý chỗ đổi nhịp.|sửa thành {x} ở chỗ vừa đánh dấu|Nhóm cần tập đoạn nào theo nhịp nào?|Nhóm tập {y} theo {x}.
hat_giong|mồng tơi,tía tô,thì là,xà lách,kinh giới|khay dài,khay vuông,chậu đất|Mình tính gieo {x} trong {y} cho dễ chăm.|Mình nhớ chỗ bạn định gieo hạt.|gieo {x} mới đúng ý mình|Ghi nhãn để mình biết trong đó gieo gì nhé.|{Y} này gieo {x}.
vi_tri_moc|mép trái,mép phải,chính giữa,góc trên,góc dưới|tấm liếp,tấm phên,tấm mành|Mình đánh dấu {x} của {y} để gắn móc.|Mình đã nhớ dấu gắn móc.|đánh dấu lại ở {x}|Vậy móc nằm ở đâu trên tấm nào?|Gắn móc ở {x} của {y}.
kich_co|hai gang,một mét rưỡi,ba gang,bốn gang,nửa mét|dây đay,dây dù,dây gai|Đoạn {y} buộc diều ban đầu mình tính cắt dài {x}.|Mình ghi chiều dài đoạn dây buộc diều rồi.|cắt dài {x} nhé|Nhắc mình loại dây và độ dài trước khi cắt.|Bạn cắt một đoạn {y} dài {x}.
ma_mau|đỏ son,vàng nghệ,tím than,lam sẫm,hồng đào|hình thoi,hình tròn,hình sao|Trên bản đồ trò chơi, dấu {y} mình tô {x}.|Mình nhớ ký hiệu bạn dùng.|tô {x} mới dễ nhìn|Chú giải cần ghi hình gì và màu gì?|Dấu {y} màu {x}.
ca_truc|đầu ca,giữa ca,cuối ca,sau giờ nghỉ,trước giờ nghỉ|van nước,đồng hồ áp suất,ống lọc|Ca tới mình phải để mắt tới {y}. Mình tính kiểm tra lúc {x}.|Mình đã ghi việc cần kiểm tra trong ca.|chuyển sang {x}|Đi ca tới mình cần xem cái gì và vào lúc nào?|Đến {x}, bạn kiểm tra {y}.
me_sen|năm khay,bảy khay,bốn khay,sáu khay,tám khay|mứt sen,mứt gừng,mứt bí|Mẻ {y} đầu tay mình chia thành {x}.|Mình ghi theo số khay của mẻ đầu.|đếm kỹ thì được {x}|Bạn ghi vào sổ mẻ đầu ra sao?|Mẻ {y} đầu tiên được {x}.
nha_tro|mành tre,rèm vải,mành trúc,rèm cuốn,rèm sáo|cửa hậu,cửa sổ bếp,ô cửa gác|Mình muốn lắp {x} ở {y} cho đỡ chói.|Mình nhớ ô cửa cần che nắng.|lắp {x} thì hợp hơn|Đọc lại cho mình chỗ lắp và thứ cần mua.|Bạn mua {x} để lắp ở {y}.
tua_anh|Vệt nước,Lưng đồi,Bụi phấn,Vòm tre,Dưới chân cầu|ảnh ngang,ảnh vuông,ảnh dọc|Bức {y} mình đặt tựa “{x}”.|Mình ghi tựa bức ảnh vào danh mục rồi.|lấy tựa “{x}” cho bức đó|Danh mục giờ ghi tựa và khổ ảnh thế nào?|“{x}”, {y}.
moc_tap|bước chéo,bước ngang,bước lùi,bước dài,bước đôi|đội khăn đỏ,đội khăn chàm,đội khăn lục|Mình đang soạn bài múa cho {y}. Mình muốn cho các bạn ấy bắt đầu bằng {x}.|Mình đã nhớ động tác mở màn của đội.|để đội mở màn bằng {x}|Đến lượt mình nhắc đội nào làm động tác gì?|Bạn nhắc {y} mở màn bằng {x}.
chat_lieu|giấy dó,giấy kraft,giấy can,giấy nhún,giấy báo|mô hình thuyền,mô hình tháp,mô hình nhà|Nhóm mình sẽ bọc {y} bằng {x}.|Mình ghi phần vật liệu để nhóm đi mua.|lấy {x} để bọc nhé|Nhắc bạn phụ trách mua gì cho mô hình nào giúp mình.|Mua {x} để bọc {y}.
""".strip().splitlines()


# A second possible correction within the same scene targets the other slot.
# The short question is for turns where only the changed value is requested.
STATE_EDITS = dict(line.split("|", 1) for line in """
ban_doc|phần quê quán ghi {y} mới đúng
que_ngoai|chuyện này để {y} của mình kể
mon_tu|đồ uống đổi sang {y} nhé
ngay_thu|đưa người đọc sang {y} cho yên tĩnh
gio_bot|mình dậy để xay {y} mới phải
tien_khung|mình chọn {y} làm khung
so_tay|mình sẽ viết vào {y} cho tiện
tho_an|mình lẫn hai con rồi, đang nói con {y} cơ
duong_di|tụi mình sẽ đi {y} cho tiện
men_gom|mình muốn loại {y} cơ
size_nhan|chọn kiểu {y} cho chiếc nhẫn nhé
lan_dieu|chỗ đánh dấu phải nằm ở {y}
hat_giong|mình gieo vào {y} cho gọn
vi_tri_moc|gắn móc lên {y} nhé
kich_co|mình dùng {y} để buộc diều
ma_mau|đổi hình của ký hiệu thành {y}
ca_truc|thứ phải kiểm tra là {y} mới đúng
me_sen|mẻ đầu là {y} cơ
nha_tro|chỗ cần che là {y} mới đúng
tua_anh|mình đã cắt lại thành {y}
moc_tap|giao đoạn mở màn cho {y} nhé
chat_lieu|nhóm sẽ bọc {y} trước
""".strip().splitlines())


def state_rows(line):
    key, xs, ys, opening, ack, edit, question, final = line.split("|")
    xs, ys = xs.split(","), ys.split(",")
    for j, y in enumerate(ys):
        for i, old in enumerate(xs):
            new = xs[(i + j + 1) % len(xs)]
            turn = lambda template, x: template.format(x=x, y=y, Y=upper_first(y))
            # Vary both presentation and whether the edit and the recall share a turn.
            update_y = (i + 2*j) % 3 == 0
            revised_y = ys[(j + 1) % len(ys)] if update_y else y
            latest, kept, replaced = (revised_y, old, y) if update_y else (new, y, old)
            edited = STATE_EDITS[key].format(y=revised_y) if update_y else turn(edit, new)
            answer = final.format(x=old if update_y else new, y=revised_y, Y=upper_first(revised_y))
            ask = question
            ask_both = i != 3
            if not ask_both:
                ask = ("Chỗ mình vừa sửa, bạn ghi thế nào rồi?", "Đọc riêng phần vừa đổi giúp mình.",
                       "Nhắc lại đúng phần mới sửa cho mình nhé.")[j]
                answer = upper_first(latest) + "."
            change = ("À khoan, ", "Mình sửa một chỗ nhé, ", "À, mình nhầm, ", "À, ", "")[(i+j) % 5]
            correction = upper_first(change + edited) + "."
            opening_text = turn(opening, old)
            initial_ack = ack if i % 2 else turn(final, old)
            turns = [(opening_text, initial_ack)]
            if (i + j) % 2:
                turns.extend([(correction, ("Mình sửa lại rồi.", "Ừ, mình nhớ rồi.", "Mình ghi theo lời bạn vừa dặn.")[j]),
                              (ask, answer)])
            else:
                turns.append((correction + " " + ask, answer))
            yield row("A/" + key, turns, latest=latest, kept=kept, replaced=replaced, ask_both=ask_both)


# a/b/c are distinct actors. Two questions approach the story from different
# directions. Each answer key names an actor explicitly, independently of position.
# id | prop choices | scene | q1 | actor | q2 | actor
ROLE = """
quay_phim|buổi kéo lưới,cảnh thả diều,buổi tập xiếc|{a} đứng trước ống kính. {b} quay {v}, còn {c} chỉ thu tiếng.|Nếu tiếng bị rè thì mình hỏi ai về cái mic?|c|Thế người nhìn qua ống kính suốt buổi là ai?|b
kheo_tay|chiếc lược gỗ,con quay,quân cờ|{a} gọt {v} rồi nhờ {b} đánh bóng. {c} xin phần gỗ vụn về nhóm bếp.|Ai chỉ xin thứ còn thừa sau khi gọt?|c|Muốn hỏi cách làm nhẵn mặt gỗ thì gặp người nào?|b
trong_luong|chiếc ba lô,cái giỏ,cuộn dây|{a} cầm {v} rồi bước lên cân bàn. {b} đọc số, {c} chép vào sổ.|Người cầm đồ lúc cân là ai?|a|Còn nét chữ trong sổ là của ai?|c
phieu_mau|bản in thử,tờ bìa mẫu,tấm ảnh nháp|{a} tô một chấm mực lên {v} của {b}. Thấy chấm mực, {c} tưởng chủ tờ giấy làm lem.|Chủ tờ giấy là ai vậy?|b|Thế ai mới là người chấm mực?|a
nguoi_thay|khăn quàng,đôi tất,áo len|{a} lớn tuổi hơn {b}. {b} lại lớn hơn {c}. Cả ba tính tặng {v} cho người trẻ nhất.|Món quà sẽ về tay ai?|c|Còn người ở giữa xét theo tuổi là ai?|b
tam_voi|quả cầu giấy,chiếc chuông,túm len|{a} cao hơn {c} nhưng thấp hơn {b}. Cả ba đứng dưới {v} treo trên xà.|Ai cao nhất trong ba người nhỉ?|b|Nếu xếp từ thấp lên thì ai đứng đầu hàng?|c
to_mau|cánh buồm,vòm cửa,mái ngói|Trong tranh của {a}, phần {v} do {b} vẽ nét rồi {c} tô màu.|Ai quyết định đường viền của phần ấy?|b|Nếu màu bị tràn ra ngoài thì mình hỏi ai về phần tô màu?|c
gop_giong|đĩa hát,cuộn băng,bản thu|{a} hát bè cho {b} trong {v}. {c} nghe lại rồi đánh dấu chỗ hai giọng lệch nhau.|Ai ngồi nghe để bắt chỗ lệch?|c|Giọng hát chính trong đó là của ai?|b
dia_chi|ngõ gạch,xóm lò,ngách tre|{a} ở {v}. Nhà {b} sát vách nhà {a}, còn {c} từ xóm khác sang ngủ nhờ nhà {b}.|Người từ nơi khác tới là ai?|c|Đêm ấy khách ngủ nhờ nhà ai?|b
mua_hang|kính lúp,bộ compa,cặp ê ke|{a} tự trả tiền mua {v}. {b} đưa đi mua, còn {c} chỉ đường tới tiệm.|Người rút tiền trả là ai?|a|Ai dẫn người mua tới tận tiệm?|b
duyet_mau|mẫu gạch,mẫu vân gỗ,mẫu đá mài|{a} bày {v} để {c} chọn. {b} chỉ chụp lại mẫu được chọn.|Mẫu bày ra là để ai quyết định?|c|Ảnh chụp mẫu đã chọn do ai chụp?|b
nguoi_dich|lá thư,mẩu hồi ký,tờ chỉ dẫn|{a} đọc bản dịch {v} cho {c} nghe. Người dịch là {b}, lúc ấy đã về rồi.|Ai chỉ nghe bản dịch qua lời đọc?|c|Muốn hỏi tại sao dịch như vậy thì hỏi ai?|b
lam_con_dau|hình lá,hình sóng,hình hạt lúa|{c} vẽ {v} cho {a} khắc lên con dấu. {b} mượn dấu in thử lên giấy nháp.|Ai cầm dao khắc theo nét có sẵn?|a|Nét vẽ ban đầu do ai nghĩ ra?|c
ghe_treo|đèn lồng,chậu treo,chuông gió|{c} vịn thang cho {a} trèo lên treo {v}. {b} đứng xa ngắm xem đã cân chưa.|Người đứng dưới chân thang đỡ thang là ai?|c|Còn người phải leo lên cao là ai?|a
tiet_muc|múa rối,kể chuyện,độc tấu|Tiết mục {v} do {b} diễn. {a} đứng trong cánh gà nhắc bài cho bạn ấy, {c} ngồi xem với gia đình.|Nếu quên bài, người diễn sẽ nghe ai nhắc?|a|Vậy ai ngồi phía khán giả suốt tiết mục?|c
thi_anh|bóng cây,con ngõ,bờ rào|Trong cuộc thi chụp {v}, ảnh của {a} xếp sau ảnh của {b} và đứng ngay trên ảnh của {c}.|Trong ba tấm thì ảnh của ai được xếp cao nhất?|b|Tấm xếp ngay sau ảnh đó là của ai?|a
ban_thu|câu hò,tiếng ve,tiếng suối|{b} gửi bản thu {v} cho {c} nghe. Chính {a} là người cầm máy ghi âm, còn {b} chỉ chuyển hộ.|Bản thu đến tay người nghe qua ai?|b|Muốn biết chỗ đặt máy lúc thu, mình nên hỏi người nào?|a
choi_co|quân mã,quân xe,quân pháo|{a} chỉ cho {b} cách đi {v}. Đến lượt {b} đi thì {c} xin ngồi xem.|Ai được bạn bày nước đi?|b|Ai chỉ xem mà chưa hề tham gia ván cờ?|c
duong_kim|cái yếm,chiếc túi,bao kính|{b} đan {v} tặng {c}. Sợi dùng để đan là do {a} tự tay nhuộm.|Món đồ đan xong được dành cho ai?|c|Màu sợi là do người nào nhuộm?|a
bep_thu|đĩa rau xào,đĩa nộm,bát súp|{c} nấu {v} theo lời {a} chỉ. {b} nếm thử rồi bảo lần sau bớt muối.|Món ăn trước mặt do ai tự tay làm?|c|Ý kiến bớt muối là của ai?|b
dem_nhip|bài đồng dao,khúc mở màn,điệu nhảy|{b} vỗ tay giữ nhịp cho {a} tập {v}. {c} đứng ngoài đếm xem hai bạn phải tập lại mấy lần.|Lúc tập, ai giữ nhịp cho bạn?|b|Ai đứng ngoài đếm số lần tập lại?|c
trao_giai|huy hiệu,chiếc cúp,tấm bằng|{a} thay mặt {c} lên nhận {v} từ tay {b}. Người đoạt giải bận nên mới nhờ bạn lên hộ.|Ai được giải dù không bước lên bục?|c|Thế người trực tiếp trao giải trên bục là ai?|b
""".strip().splitlines()


# Two-person tellings stay in the same split as their three-person relatives.
PAIRS = dict(line.split("|", 1) for line in """
quay_phim|{a} cầm máy quay {b} trong {v}. Hai người thay nhau chọn cảnh nhưng không đổi máy.|Ai là người xuất hiện trong hình?|b|Người đứng sau máy quay là ai?|a
kheo_tay|{b} muốn tự đánh bóng {v} nên chỉ nhờ {a} gọt hộ phần thô.|Ai gọt phần thô giúp bạn?|a|Ai nhận làm nốt phần đánh bóng?|b
nguoi_thay|{b} là em ruột của {a}. Hôm nhận lương, người em mua {v} để tặng người lớn tuổi hơn.|Ai bỏ tiền ra mua quà?|b|Quà mua về để biếu ai?|a
tam_voi|{b} thấp hơn {a} một cái đầu. Hai người định treo {v} vừa tầm với của người thấp hơn.|Đo tầm với của ai thì đúng ý họ?|b|Trong hai người, ai cao hơn?|a
dia_chi|{b} có nhà ở {v}. {a} tới ở nhờ nhà bạn suốt đợt tập nghề.|Ai là người cho bạn ở nhờ?|b|Người đi tập nghề là ai?|a
mua_hang|{b} ứng tiền cho {a} mua {v}. Người mua hẹn có lương sẽ trả đủ.|Ai sẽ nhận lại tiền khi đến kỳ lương?|b|Ai đã hẹn trả tiền?|a
lam_con_dau|{a} khắc {v} theo nét vẽ của {b}. Khắc xong, chính người vẽ mang dấu về in.|Ai cầm con dấu về nhà?|b|Ai đã cầm dao khắc lên mặt dấu?|a
ban_thu|{b} tự thu {v} rồi gửi riêng cho {a}. Người nhận đeo tai nghe thử trước khi góp ý.|Bản thu được gửi cho ai nghe thử?|a|Thế bản gốc do ai thu?|b
phieu_mau|{b} đặt {v} lên bàn. {a} vô ý chạm ngòi bút vào giấy của bạn, để lại một vệt mực.|Người làm vấy mực là ai?|a|Tờ giấy có vệt mực vốn là của ai?|b
thi_anh|{b} gửi ảnh chụp {v} đi thi. {a} chụp cùng cảnh nhưng cất ảnh làm kỷ niệm.|Ai có ảnh để ban giám khảo chấm?|b|Ai chụp xong mà không gửi dự thi?|a
choi_co|{a} hỏi {b} cách đi {v} rồi tự đi thử một nước.|Lượt đi thử này là của ai?|a|Ai vừa được hỏi về nước đi?|b
bep_thu|{a} nấu {v} mời {b} ăn thử. Người nếm xin thêm chút tiêu nhưng người nấu muốn giữ vị cũ.|Ai muốn thêm tiêu?|b|Ai muốn giữ nguyên vị?|a
duong_kim|{a} tặng {b} một cuộn len. Người nhận len đan {v} tặng lại người cho.|Ai làm ra món đồ đan?|b|Món đồ đan cuối cùng về tay ai?|a
trao_giai|{b} được giải nhưng nhờ {a} nhận {v} hộ. Sau buổi lễ hai người mới gặp nhau.|Ai bước lên bục thay bạn?|a|Người đoạt giải thật sự là ai?|b
""".strip().splitlines())


# Predicate fragments in the same order as the questions on each card.
ROLE_ANSWERS = dict(line.split("|", 1) for line in """
quay_phim|là người lo phần tiếng|đứng sau máy quay
kheo_tay|xin phần gỗ vụn|đánh bóng {v}
trong_luong|cầm {v} lúc bước lên cân|là người ghi số cân
phieu_mau|là chủ tờ giấy|chấm mực lên giấy
nguoi_thay|là người trẻ nhất nên sẽ nhận quà|đứng giữa hai bạn kia về tuổi
tam_voi|cao hơn cả hai bạn kia|thấp nhất nên đứng đầu hàng
to_mau|vẽ đường viền|tô màu phần {v}
gop_giong|nghe lại để bắt chỗ lệch|là người hát chính
dia_chi|từ xóm khác đến|cho bạn ngủ nhờ
mua_hang|tự bỏ tiền mua {v}|đưa bạn đi mua
duyet_mau|là người chọn mẫu|chụp lại mẫu đã chọn
nguoi_dich|ngồi nghe bạn đọc|là người dịch bản gốc
lam_con_dau|khắc dấu theo nét vẽ|vẽ mẫu {v}
ghe_treo|đứng dưới vịn thang|trèo lên treo {v}
tiet_muc|đứng trong cánh gà nhắc bài|ngồi dưới xem
thi_anh|có ảnh xếp cao nhất|có ảnh xếp ngay sau
ban_thu|chuyển bản thu tới người nghe|cầm máy ghi âm
choi_co|được bạn chỉ cách đi {v}|chỉ ngồi xem
duong_kim|được tặng {v}|nhuộm sợi để đan
bep_thu|tự tay làm {v}|nếm rồi góp ý bớt muối
dem_nhip|vỗ tay giữ nhịp|đếm số lần tập lại
trao_giai|đoạt giải|trao giải trên bục
""".strip().splitlines())


def role_rows(line):
    key, props, scene, q1, who1, q2, who2 = line.split("|")
    rng = random.Random(key)
    for i in range(10):
        cast = rng.sample(NAMES, 3)
        local_scene, first, actor1, second, actor2 = scene, q1, who1, q2, who2
        pred1, pred2 = ROLE_ANSWERS[key].split("|")
        if key in PAIRS and i in {1, 2, 5, 8}:
            cast = cast[:2]
            pred1 = pred2 = None
            local_scene, first, actor1, second, actor2 = PAIRS[key].split("|")
        people = dict(zip("abc", cast))
        v = props.split(",")[i % 3]
        facts = local_scene.format(**people, v=v)
        pairs = [(first, people[actor1], pred1), (second, people[actor2], pred2)]
        if i % 4 >= 2:
            pairs.reverse()
        # "Thế"/"Còn" depend on turn order. Both questions also work independently.
        questions = [(upper_first(re.sub(r"^(?:Thế |Còn |Vậy )", "", q)), n, p) for q, n, p in pairs]
        if i % 2:
            speaker = rng.choice(cast)
            quote = upper_first(facts.replace(speaker, "mình"))
            quote = re.sub(r"([.!?] )mình\b", r"\1Mình", quote)
            prompt = f'{speaker} kể: “{quote}” Trong lời kể này, “mình” chỉ ai?'
            if i in (3, 7):
                prompt = (f'{speaker} kể: “{quote}” Viết lại câu đầu tiên có chữ “mình”, '
                          'thay chữ ấy bằng tên người kể nhé.')
                reply = next(s for s in re.split(r"(?<=\.) ", facts) if speaker in s)
            else:
                reply = f"Đó là {speaker}, người đang kể chuyện."
            turns = [(prompt, reply)]
        else:
            turns = []
        predicates = []
        for j, (question, name, predicate) in enumerate(questions):
            prompt = facts + " " + question if not turns else question
            answer = (f"{name}.", f"Là {name}.", f"Người đó là {name}.")[(i+j) % 3]
            predicate = predicate.format(v=v) if predicate and (i+j) % 3 != 0 else None
            if predicate:
                answer = f"{name} {predicate}."
            predicates.append(predicate)
            turns.append((prompt, answer))
        yield row("B/" + key, turns, actors=cast, bindings=[n for _, n, _ in questions], predicates=predicates)


# Workshop notes supply the content as well as the format targets. Actions are
# in working order; imperatives can stand alone or follow "nhớ".
# id | event | place | time | three actions
NOTES = """
ep_la|ép lá|hiên sau|chiều thứ ba|thấm khô mặt lá|kẹp lá giữa hai tờ giấy|đặt tấm ván lên trên
lam_ong|làm ống sáo|chòi tre|sáng thứ bảy|chọn đốt trúc thẳng|đánh dấu các lỗ bấm|mài nhẵn đầu ống
dong_so|đóng sổ|bàn dài|tối thứ năm|gấp đôi từng tờ giấy|xếp các tay sách vào nhau|khâu dọc theo nếp gấp
ngoanh_dat|nặn tượng|sân gạch|sáng chủ nhật|nhào đất cho dẻo|nặn phần thân trước|miết chỗ nối hai cánh tay
chup_bong|chụp bóng đổ|vách trắng|xế chiều|đặt đèn chếch sang trái|đưa bàn tay vào vùng sáng|chỉnh nét trên vách
dan_sot|đan sọt|nhà sàn|sáng thứ ba|ngâm nan cho mềm|gài các nan đáy vào nhau|bẻ nan lên thành sọt
lot_hop|lót hộp|phòng thủ công|đầu giờ chiều|đo lòng hộp cho sát|cắt miếng nỉ theo số đo|dán nỉ xuống đáy
u_tra|ướp trà|gian giữa|sáng tinh mơ|nhặt riêng cánh sen|rải một lượt trà mỏng|phủ cánh hoa lên trà
tap_roi|tập rối tay|phòng sinh hoạt|sau bữa trưa|luồn tay vào thân rối|thử gật đầu theo nhịp|xoay con rối về phía người xem
rua_co|rửa cọ|bồn nước|cuối buổi vẽ|gạt bớt màu khỏi cọ|xả nhẹ phần lông|đặt cọ nằm ngang cho ráo
dan_nhan|dán nhãn lọ mẫu|bàn thí nghiệm|đầu ca|lau khô vỏ lọ|viết mã bằng mực bền|miết nhãn cho bám đều
lam_dieu|làm đuôi diều|sân đất|chiều thứ tư|cắt giấy thành dải dài|nối các dải thành đuôi|buộc đuôi vào giữa khung
nhuom_soi|nhuộm sợi|gian bếp nhỏ|sớm thứ sáu|làm ướt bó sợi|nhúng sợi vào nồi màu|đảo nhẹ cho đều màu
go_khuon|gỡ khuôn thạch|quầy nguội|trước bữa xế|nhúng đáy khuôn vào nước ấm|áp đĩa lên miệng khuôn|lật úp rồi nhấc khuôn ra
gat_hat|gạn hạt lép|sân phơi|giữa buổi sáng|đổ hạt vào chậu nước|vớt lớp hạt nổi|trút phần còn lại qua rổ
son_hinh|in hình qua khuôn|phòng tranh|tối thứ ba|ghim khuôn sát mặt vải|chấm màu qua lỗ khuôn|nhấc khuôn thẳng lên
xep_khan|xếp khăn bàn|gian ăn|trước giờ đón khách|trải phẳng tấm khăn|gấp hai góc vào giữa|vuốt dọc đường gấp
luc_nhac|làm trứng lắc|góc đồ chơi|sáng thứ hai|đong gạo vào vỏ trứng nhựa|khép hai nửa vỏ lại|quấn băng dính quanh đường ráp
gieo_mam|làm giá đỗ|chái bếp|tối chủ nhật|nhặt bỏ hạt đỗ vỡ|ngâm đỗ trong nước sạch|ủ đỗ dưới khăn ẩm
dut_rut|luồn dây rút|bàn cắt|chiều thứ sáu|cài kim băng vào đầu dây|đẩy kim qua nẹp túi|gỡ kim rồi buộc nút
buoc_hoa|bó hoa khô|góc cửa hiệu|giữa trưa|xếp cành dài vào giữa|chèn cành ngắn quanh bó|buộc dây ở phần cuống
lam_tem|khắc dấu cao su|xưởng nhỏ|sáng thứ tư|vẽ ngược chữ lên cao su|khắc bỏ phần ngoài nét chữ|in thử dấu lên giấy nháp
dem_tam|chỉnh khung thêu|bàn thêu|chiều chủ nhật|đặt vải lên vòng trong|ấn vòng ngoài xuống|kéo mép vải cho căng
ra_ban|in độc bản|bàn in|cuối giờ chiều|lăn mực lên mặt kính|đặt giấy nhẹ lên trên|miết mặt sau tờ giấy
loc_bot|rây bột|quầy bánh|đầu buổi sáng|đặt rây lên miệng âu|xúc bột vào giữa rây|gõ nhẹ vào thành rây
mac_anh|treo tranh|hành lang|trưa thứ năm|đo khoảng cách giữa hai móc|đánh dấu lên tường|đặt khung vào đúng dấu
buoc_chum|phơi thảo mộc|mái hiên|sáng thứ năm|bỏ riêng những cành dập|bó lỏng tay từng nắm|treo ngược bó lá lên sào
""".strip().splitlines()


# Free-response cards complement the extraction tasks. No source list to copy.
# Each card has a practical list request and a separate one-sentence writing task.
# id | request | three items | writing task | required phrase | avoid | response
FREE_FORMAT = """
ep_la|Mình muốn ép chiếc lá vừa nhặt vào sổ. Cần chuẩn bị ba thứ gì ngoài chiếc lá?|Giấy thấm;Hai miếng bìa cứng;Một chồng sách nặng|Viết lời nhắn để người nhà đừng vứt chiếc lá đang ép.|giữa hai tờ giấy|rác|Chiếc lá giữa hai tờ giấy mình đang ép dở, cả nhà để lại giúp mình nhé.
lam_ong|Trước khi khoét lỗ sáo trên ống trúc, mình nên kiểm tra ba chỗ nào?|Vết nứt dọc thân;Độ dày thành ống;Vị trí từng lỗ bấm|Viết lời dặn bạn nhỏ khoan hãy thổi vào ống sáo vừa cắt còn dằm.|dằm|nguy hiểm|Đầu ống còn dằm, chờ mình mài nhẵn rồi hãy thổi nhé.
dong_so|Mình định tự khâu một cuốn sổ tay. Liệt kê ba món để xâu và khâu gáy.|Kim khâu gáy;Chỉ sáp;Dùi nhỏ để đục lỗ|Nhờ em chừa lề để chị khâu gáy sổ, nói sao cho em hiểu?|lề trái|bắt buộc|Em chừa cho chị một khoảng ở lề trái để chị còn khâu gáy nhé.
ngoanh_dat|Đất nặn còn thừa sau buổi học. Nhắc mình ba việc để mai còn dùng được.|Nhặt vụn bẩn ra;Gom đất thành khối;Bọc kín bằng túi|Em bé bóp méo tai tượng, hãy rủ bé sửa cùng mình.|nắn lại|hỏng|Đưa mình ít đất mềm, hai đứa cùng nắn lại cái tai nhé.
chup_bong|Muốn làm bóng con thỏ trên tường bằng tay, mình cần bố trí những gì?|Một ngọn đèn;Một mảng tường trống;Khoảng trống để đưa tay vào|Viết một câu đố cho bé đoán cái bóng của bàn tay.|trên tường|bóng|Cái gì ở trên tường cũng xòe năm ngón khi em xòe tay dưới đèn?
dan_sot|Mình mới tập đan, nhìn vào ba chỗ nào để biết chiếc sọt bị lệch?|Tâm đáy sọt;Hai bên thành sọt;Đường viền quanh miệng|Nhờ ông chỉ cách sửa cái miệng sọt đang méo, nói bằng lời của cháu.|miệng sọt|thất bại|Ông chỉ cháu cách nắn miệng sọt cho tròn với.
lot_hop|Định lót hộp đựng kính, mình nên chọn lớp lót có ba đặc điểm gì?|Mềm khi sờ;Ít rụng xơ;Vừa khít lòng hộp|Dặn em cất kính vào hộp mà tròng kính không bị cọ khóa kéo.|khóa kéo|trầy|Em đặt kính vào giữa hộp, để hai tròng cách xa khóa kéo nhé.
u_tra|Mời bạn qua uống trà sen mới ướp, bày lên khay ba thứ gì thì vừa gọn?|Ấm trà nhỏ;Hai chén sứ;Đĩa hạt sen|Viết lời mời bà ngửi mẻ trà sen đầu tay của cháu.|hương sen|tuyệt vời|Bà ngửi thử xem mẻ trà cháu ướp đã lên hương sen chưa ạ?
tap_roi|Con rối tay sắp chào khán giả nhí. Gợi ba cử chỉ tụi nhỏ nhìn thấy rõ.|Cúi đầu;Vẫy tay;Nghiêng đầu lắng nghe|Cho con rối quên lời nói một câu xin các bé nhắc hộ.|nhắc tớ|xin lỗi|Các bạn nhắc tớ xem chú ếch vừa trốn ở đâu với!
rua_co|Cọ màu nước vừa rửa xong, kiểm tra ba chỗ nào xem còn dính màu?|Ngọn cọ;Gốc chùm lông;Chỗ nối cán cọ|Bạn mình để cọ ngập trong lọ qua đêm, nhắn bạn vớt ra cho khỏi cong lông.|nằm ngang|sai|Bạn vớt cọ ra rồi đặt nằm ngang cho lông cọ khỏi cong nhé.
dan_nhan|Hai lọ mẫu trông hệt nhau. Ghi ba thông tin gì lên nhãn để lần sau phân biệt?|Tên mẫu;Ngày lấy;Nơi lấy|Mực trên nhãn chưa khô, nhắn người đến sau tránh cầm vào đó.|mép lọ|cấm|Bạn cầm ở mép lọ giúp mình, mực trên nhãn còn ướt.
lam_dieu|Diều giấy vừa hạ xuống bãi cỏ. Kể ba chỗ mình nên xem lại trước khi cuộn dây.|Nút buộc dây lèo;Hai đầu nan;Đuôi giấy|Viết lời em rủ anh nối lại cái đuôi diều vừa đứt.|đoạn giấy|hỏng|Anh giữ giúp em đoạn giấy này để em nối lại đuôi diều nhé.
nhuom_soi|Mình muốn lưu lại kết quả một mẻ nhuộm. Mẩu sợi mẫu nên kèm ba ghi chú gì?|Loại sợi;Thứ dùng lấy màu;Thời gian ngâm|Nhờ bạn để riêng cuộn sợi mới nhuộm kẻo lem ra vải sáng.|khay riêng|cấm|Bạn đặt cuộn sợi lên khay riêng giúp mình, màu còn ướt đấy.
go_khuon|Để úp thạch ra đĩa nguyên hình, cần chuẩn bị sẵn ba thứ gì?|Khuôn thạch đã đông;Đĩa phẳng;Tô nước ấm|Dặn em chờ thạch đông thêm vì nghiêng khuôn vẫn thấy thạch chảy.|ngăn mát|thất bại|Em để khuôn trong ngăn mát thêm một lúc, thạch còn chảy thế này chưa úp ra được.
gat_hat|Mình ngồi lựa hạt giống bằng mắt. Nêu ba dấu hiệu để tách hạt xấu ra.|Vỏ bị thủng;Hạt mốc;Hạt vỡ đôi|Nhắc em chừa lại một ít hạt để lần sau gieo.|để giống|đừng|Em gói riêng một nắm để giống cho vụ sau nhé.
son_hinh|In hình lên túi vải xong, mình phải dọn ba món nào dính màu trên bàn?|Khuôn in;Miếng mút chấm màu;Khay đựng màu|Nói với bạn vì sao mình chưa nhấc khuôn khi tay bạn còn đang chấm màu.|nhòe|lỗi|Bạn chấm xong rồi mình cùng nhấc khuôn cho nét khỏi nhòe nhé.
xep_khan|Bàn tiệc nhỏ quá, mỗi chỗ chỉ đủ ba món để ăn cơm. Đặt những gì?|Một cái bát;Một đôi đũa;Một chiếc thìa|Nhờ em vuốt chiếc khăn bàn đang nhăn ngay chỗ đặt lọ hoa.|nếp gấp|xấu|Em vuốt giúp chị nếp gấp dưới lọ hoa cho mặt bàn phẳng nhé.
luc_nhac|Trẻ sắp lắc thử quả trứng nhựa có gạo. Người lớn cần kiểm tra ba chỗ nào?|Mép vỏ có nứt không;Hai nửa vỏ đã khít chưa;Băng dính có bong không|Rủ bé thử lắc quả trứng cho nhịp chậm lại.|từng tiếng|ồn|Con lắc từng tiếng một cho mẹ nghe hạt gạo chạy bên trong nhé.
gieo_mam|Ủ giá đỗ tại nhà, mỗi lần mở rổ ra mình nên nhìn ba thứ gì?|Độ ẩm của khăn;Nước đọng dưới đáy;Màu của mầm|Nhờ người nhà để rổ giá chỗ tối vì mình vừa mới ủ.|khăn ẩm|cấm|Rổ giá dưới khăn ẩm mình mới ủ, cả nhà để trong góc tối giúp mình nhé.
dut_rut|Chuẩn bị luồn lại dây rút túi vải, mình cần đặt lên bàn ba món nào?|Chiếc túi;Sợi dây rút;Kim băng|Dặn em nắm đầu dây còn thò bên ngoài để dây khỏi tuột vào trong.|đầu dây|cẩn thận|Em nắm giúp chị đầu dây này, để chị luồn nốt phía bên kia.
buoc_hoa|Bó hoa khô để lâu hay rụng vụn. Gợi ba cách cầm và đặt cho đỡ gãy.|Cầm nhẹ phần cuống;Để xa lối đi;Tránh ép sát tường|Khách muốn treo hoa nơi gió lùa, gợi ý một chỗ kín gió hơn.|hốc tường|không được|Chị thử treo trong hốc tường bên này xem, cánh hoa đỡ bị gió quật.
lam_tem|Muốn biết con dấu khắc tay đã dùng được chưa, nhìn ba chi tiết nào trên bản in thử?|Chiều của chữ;Độ liền của nét;Vệt mực thừa|Bạn khắc chữ xuôi nên in ra lại ngược, nhắc nhẹ để bạn sửa mẫu.|soi gương|sai|Bạn thử soi gương mẫu chữ trước khi khắc để lúc in ra chữ đọc được nhé.
dem_tam|Lúc căng khung thêu, ba dấu hiệu nào cho thấy mình nên chỉnh lại vải?|Mặt vải nhăn;Thớ vải bị kéo xiên;Mép vải trượt khỏi vòng|Dặn em giữ cho họa tiết khỏi lệch lúc siết khung.|tâm vòng|cấm|Em giữ bông hoa ngay tâm vòng rồi chị siết vít nhé.
ra_ban|Bản in vừa bóc ra còn ướt. Sắp chỗ hong giấy thế nào cho khỏi lem, nêu ba việc.|Dọn một mặt bàn sạch;Đặt mặt in ngửa lên;Chừa khoảng trống giữa các tờ|Nhắn bạn chớ chồng hai bản in còn ướt lên nhau.|hong riêng|cấm|Bạn hong riêng từng tờ giúp mình để mực khỏi dính sang mặt giấy kia.
loc_bot|Mình mượn rây ở bếp chung để làm bánh. Kiểm tra rây ở ba điểm nào trước khi dùng?|Mắt lưới còn nguyên;Mặt rây sạch;Lưới đã khô|Giải thích cho bé vì sao mình gõ vào vành rây khi rắc bột.|lỗ nhỏ|phức tạp|Gõ nhẹ thế này thì bột rơi đều qua các lỗ nhỏ con ạ.
mac_anh|Treo hai bức ảnh cạnh nhau, cần so ba khoảng cách nào để nhìn cân mắt?|Từ mỗi khung xuống sàn;Khe giữa hai khung;Khoảng trống ở hai bên|Nhờ bạn đứng lùi lại nhìn xem khung bên trái bị nghiêng không.|lùi lại|lệch|Bạn lùi lại nhìn giúp mình xem mép khung bên trái đã ngang chưa?
buoc_chum|Muốn biết bó lá phơi đã ráo đều chưa, kiểm tra ba chỗ nào?|Mặt dưới lá;Chỗ dây buộc;Các cành ở giữa bó|Nhắn em buộc thưa tay để bên trong bó lá còn thoáng.|lọt gió|phải|Em buộc lỏng một chút cho lọt gió vào giữa bó lá nhé.
""".strip().splitlines()
FREE_FORMAT = {line.split("|")[0]: line.split("|")[1:] for line in FREE_FORMAT}


def note_rows(line):
    key, event, place, time, first, middle, last = line.split("|")
    actions = [upper_first(x) for x in (first, middle, last)]
    request, suggestions, writing, keyword, forbidden, written = FREE_FORMAT[key]
    schedule = f"{upper_first(time)}, nhóm mình hẹn {event} ở {place}."
    sequence = f"{upper_first(first)}, sau đó {middle}. Cuối cùng, {last}."
    when_where = f"{upper_first(time)}, mình gặp nhau ở {place} nhé."
    for i in range(10):
        note = f"{schedule} {sequence}"
        turns, specs, layouts = [], [], []

        def add(prompt, reply, spec, layout=None):
            turns.append((prompt, reply))
            specs.append(spec)
            layouts.append(layout)

        if i == 1:
            lines = ["- " + s for s in suggestions.split(";")]
            add(request + " Viết đúng ba dòng, mỗi dòng bắt đầu bằng dấu gạch ngang.",
                "\n".join(lines), {"exact_bullets": 3}, lines)
        elif i == 0:
            note = f"{schedule} Mình đã ghi các việc cần làm. {sequence}"
            lines = ["- " + item for item in actions[:2]]
            add(note + " Nhắc lại hai việc đầu bằng hai dòng bắt đầu bằng dấu gạch ngang.",
                "\n".join(lines), {"exact_bullets": 2}, lines)
        elif i in (2, 3):
            if i == 2:
                note = f"Nhóm mình sắp {event}. {upper_first(first)} xong thì {middle}, sau cùng {last}."
                items, part = actions, "ba bước"
            else:
                note = f"Mình cần chia việc cho nhóm {event}. {sequence}"
                items, part = actions[1:], "hai bước cuối"
            lines = [f"{n}. {item}" for n, item in enumerate(items, 1)]
            add(note + f" Chép {part} theo đúng thứ tự, đánh số từ 1, mỗi bước một dòng.",
                "\n".join(lines), {"required_keywords": [s.lower() for s in items]}, lines)
        elif i == 4:
            add(note + " Viết đúng hai câu để nhắc người mới giờ hẹn, chỗ hẹn và việc cần làm đầu tiên.",
                when_where + " Trước tiên, " + first + ".", {"exact_sentences": 2, "required_keywords": [time, place, first]})
        elif i == 5:
            n = len(when_where.split())
            low, high = n - 1, n + 1
            add(schedule + f" Viết lời hẹn có cả giờ lẫn chỗ trong một câu từ {low} đến {high} tiếng, đếm theo khoảng trắng.",
                when_where, {"exact_sentences": 1, "min_words": low, "max_words": high, "required_keywords": [time, place]})
        elif i == 6:
            add(writing + f' Gói trong một câu có “{keyword}”, tránh dùng “{forbidden}”.',
                written, {"exact_sentences": 1, "required_keywords": [keyword], "forbidden_words": [forbidden]})
        elif i == 7:
            lines = [f"Chỗ: {place}", f"Buổi: {time}"]
            add(schedule + " Điền hai dòng theo mẫu “Chỗ: …” rồi “Buổi: …”.",
                "\n".join(lines), {"required_keywords": [place, time]}, lines)
        elif i == 8:
            short = {"exact_sentences": 1, "max_words": 14}
            add(note + " Từ giờ, mỗi lần đáp chỉ dùng một câu, nhiều nhất 14 tiếng. Hẹn ở đâu nhỉ?",
                f"Mình gặp nhau ở {place} nhé.", {**short, "required_keywords": [place]})
            add("Đến nơi thì bắt tay vào việc gì trước?", "Bạn " + first + ".", {**short, "required_keywords": [first]})
        else:
            add(note + " Từ giờ trả lời theo mẫu một dòng “Việc: …”. Trước hết là việc gì?",
                "Việc: " + first, {"required_keywords": [first]}, ["Việc: " + first])
            add("Còn sau cùng?", "Việc: " + last, {"required_keywords": [last]}, ["Việc: " + last])
        yield row("C/" + key, turns, format_specs=specs, exact_lines=layouts)


# Each pair is authored separately. Blank lines delimit misconception families.
# Four-field entries include a second exchange that applies the correction.
REPAIRS = """
lich
Mình ghi hẹn ngày 30 tháng hai. Hôm đó là thứ mấy?|Tháng hai dài nhất cũng chỉ có 29 ngày. Bạn xem lại ngày hẹn nhé.
Tháng tư có ngày 31 chứ nhỉ, để mình ghi hạn chót?|Tháng tư kết thúc vào ngày 30. Hôm sau đã là mùng một tháng năm.
Năm nào tháng hai cũng đủ 29 ngày, đúng không?|Chỉ năm nhuận mới có ngày 29 tháng hai. Năm thường tháng hai có 28 ngày.
Ngày sau 30 tháng chín là 32 tháng chín phải không?|Sau ngày 30 tháng chín là ngày 1 tháng mười.
Sinh ngày 31 tháng sáu thì năm sau mừng sinh nhật hôm nào?|Tháng sáu chỉ có 30 ngày. Bạn cần xem lại ngày sinh trên giấy tờ.

dong_ho
Kim phút đi hết một vòng là trôi qua một phút à?|Một vòng của kim phút là một giờ. Kim giây mới đi hết vòng trong một phút.
Đồng hồ chỉ 0 giờ, còn một tiếng nữa mới sang ngày mới nhỉ?|Đúng 0 giờ là đã sang ngày mới rồi.
Từ 23 giờ đến 1 giờ sáng hôm sau là lùi mất 22 tiếng à?|Bạn đi qua nửa đêm nên thời gian trôi thêm hai tiếng.|Chia ra từng chặng cho mình dễ hiểu với.|Từ 23 giờ đến nửa đêm là một tiếng, từ nửa đêm đến 1 giờ sáng thêm một tiếng nữa.
Chuông hẹn lúc 14 giờ 70 phút thì mặt đồng hồ hiện đúng thế chứ?|Đồng hồ sẽ hiện 15 giờ 10 phút. Đủ 60 phút là sang giờ kế tiếp.
Có nửa giờ rảnh, vậy mình đọc được đúng 50 phút nhỉ?|Nửa giờ chỉ có 30 phút thôi. Muốn đọc 50 phút thì bạn cần thêm 20 phút nữa.

tam_giac
Vẽ giúp mình tam giác có bốn cạnh bằng nhau được không?|Tam giác chỉ có ba cạnh. Nếu muốn bốn cạnh bằng nhau, bạn có thể vẽ hình thoi.
Một tam giác phẳng có hai góc vuông thì góc còn lại vẽ thế nào?|Hai góc vuông đã đủ 180 độ. Không còn góc thứ ba để tạo thành một tam giác.
Cắt ba que dài 1, 2 và 5 phân thì ghép kín thành tam giác nhỉ?|Hai que ngắn cộng lại chỉ dài 3 phân, chưa bằng que dài 5 phân nên ghép không kín.
Nối ba điểm thẳng hàng là có một tam giác mỏng phải không?|Ba điểm thẳng hàng chỉ cho các đoạn thẳng chồng lên nhau. Muốn có tam giác, một điểm phải nằm lệch khỏi đường ấy.
Tam giác đều mà có một cạnh dài gấp đôi cạnh kia thì ghi cạnh nào làm chuẩn?|Tam giác đều có ba cạnh dài bằng nhau. Bạn xem lại số đo hoặc tên hình nhé.

can_nang
Một cân bông nhẹ hơn một cân sỏi thì cái cân lệch về bên nào?|Hai bên đều nặng một cân nên cân thăng bằng. Bông chỉ chiếm nhiều chỗ hơn.
Đổi một ký đường sang gam thì đường tự nhiên nặng hơn à?|Lượng đường vẫn vậy. Một ký và một nghìn gam là hai cách ghi cùng khối lượng.
Cân cả rổ được hai ký, vậy rau trong rổ nặng đúng hai ký nhé?|Hai ký tính cả cái rổ. Muốn biết riêng rau nặng bao nhiêu thì trừ khối lượng rổ rỗng.
Cân báo 500 gam cho cả hai quả lê. Mỗi quả chắc chắn nặng 250 gam chứ?|Chỉ biết trung bình mỗi quả nặng 250 gam. Muốn biết từng quả thì phải cân riêng.
Chia cục đất sét làm ba mà không rơi vụn thì tổng khối lượng giảm đi chứ?|Ba miếng cộng lại vẫn nặng bằng cục ban đầu.|Vậy cái gì vừa thay đổi?|Số miếng đất tăng từ một lên ba, còn tổng khối lượng vẫn vậy.

am_thanh
Phòng hết sáng rồi thì tiếng vỗ tay cũng biến mất à?|Trong tối bạn vẫn nghe được tiếng vỗ tay. Âm thanh truyền qua không khí.|Thế có cần mở đèn cho bạn ở đầu kia nghe rõ hơn không?|Mở đèn chỉ giúp bạn ấy nhìn thấy tay bạn. Muốn nghe rõ hơn, hai bạn có thể đứng gần nhau.
Bịt tai lại thì cái chuông ngoài sân cũng ngừng rung nhỉ?|Chuông vẫn rung. Bịt tai chỉ làm bạn nghe nhỏ đi.
Hai người mặc đồ du hành, đang lơ lửng ngoài tàu mà tắt bộ đàm thì cứ gọi to là nghe rõ nhau à?|Âm thanh cần môi trường để truyền. Ở ngoài tàu vũ trụ, hai người phải liên lạc qua bộ đàm.
Tiếng vọng đáp lại mình vì trong hang có người nhắc lại à?|Tiếng vọng có thể do tiếng bạn dội từ vách hang trở lại. Chỉ nghe tiếng vọng thì chưa thể nói trong hang có người.
Thấy chớp trước rồi mới nghe sấm, vậy sấm phải đợi chớp tắt mới phát ra hả?|Ánh sáng đến chỗ bạn nhanh hơn âm thanh nên bạn thấy chớp trước khi nghe sấm.

bong
Một bóng cây đổ về bên trái thì mặt trời cũng ở bên trái chứ?|Nếu mặt trời là nguồn sáng thì bóng cây đổ về phía đối diện. Trong trường hợp này mặt trời ở bên phải.
Mình thò tay vào bóng trên sân, sao không nhấc được cái bóng lên?|Bóng là vùng bị che sáng. Muốn dời nó, bạn phải đổi vị trí vật chắn hoặc nguồn sáng.
Chỉ có một người sao dưới hai ngọn đèn lại ra hai bóng, chắc còn ai trốn sau lưng?|Mỗi ngọn đèn có thể tạo một bóng của cùng người ấy.
Bóng trên tường to gấp đôi thì đồ vật cũng vừa lớn lên gấp đôi à?|Vật vẫn có thể giữ nguyên kích thước. Đưa vật lại gần đèn cũng làm bóng trên tường to ra.
Chiếu đèn vào tường trống đã đủ tạo bóng bàn tay rồi nhỉ?|Còn cần bàn tay chắn giữa đèn và tường. Khi ấy bạn mới thấy bóng tay.

hoa_tan
Thấy muối biến mất trong nước, vậy cốc nước chẳng còn muối nào à?|Muối đã tan và vẫn còn trong cốc. Khi nước bay hơi hết, bạn có thể thấy muối còn lại.
Đường tan nhanh khi khuấy vì thìa ăn mất đường phải không?|Khuấy giúp đường tiếp xúc với phần nước mới nên tan nhanh hơn. Đường vẫn ở trong cốc.
Bột đã lắng xuống đáy tức là tan hết rồi nhỉ?|Phần nằm dưới đáy vẫn là bột chưa tan. Chất đã tan không lắng thành lớp như thế.
Nước trong veo thì làm sao có đường được, đúng không?|Nước đường vẫn có thể trong veo. Nhìn màu nước thôi chưa biết trong đó có đường hay không.
Pha muối vào nước rồi lọc qua rây bếp là lấy lại được muối khô à?|Muối đã tan sẽ đi qua rây cùng nước. Bạn có thể để nước bay hơi để thu lại muối.

cay
Cây chỉ cần đất, để trong hộp tối kín mãi cũng tự tạo được thức ăn nhỉ?|Cây xanh cần ánh sáng để quang hợp. Chất dự trữ chỉ giúp cây cầm cự được một thời gian.
Thấy hạt chưa nhú mầm sau một đêm, chắc hạt chết rồi chứ?|Một đêm còn quá sớm để kết luận. Tùy loài và điều kiện ủ mà hạt cần nhiều ngày mới nảy mầm.
Cây xương rồng chẳng bao giờ cần nước, mình bỏ tưới luôn được không?|Xương rồng trữ nước nên chịu khô lâu, nhưng vẫn cần nước để sống.
Cứ cắt một chiếc lá bất kỳ rồi cắm xuống đất là có cây mới à?|Chỉ một số loài mọc được cây mới từ lá. Cách nhân giống còn tùy vào cây bạn đang trồng.
Rễ ở dưới đất nên lúc nào cũng hút được nước, kể cả khi đất khô rang nhỉ?|Rễ chỉ hút được lượng nước có sẵn trong đất. Đất khô quá thì cây vẫn héo.

dong_vat
Dơi có cánh thì chắc đẻ trứng như chim?|Dơi là thú. Dơi mẹ sinh con và nuôi con bằng sữa.
Cá voi sống ngoài biển thì nó thở bằng mang thôi nhỉ?|Cá voi thở bằng phổi nên phải ngoi lên mặt nước lấy không khí.
Nhện có sáu chân giống kiến, vậy hai chân phía trước chỉ để trang trí à?|Nhện có tám chân. Kiến là côn trùng nên mới có sáu chân.
Ốc sên lớn lên bằng cách bỏ vỏ cũ đi kiếm vỏ to hơn phải không?|Vỏ ốc sên lớn dần cùng cơ thể nó. Con hay mượn vỏ bỏ trống là ốc mượn hồn.
Chim nào có lông vũ cũng bay được chứ, kể cả đà điểu?|Đà điểu có lông vũ nhưng không bay được. Nó chạy bằng đôi chân khỏe.

anh_guong
Đồng hồ treo tường dừng vì mình thấy kim trong gương quay ngược à?|Trong gương, bạn thấy chiều quay bị đảo. Nếu kim vẫn nhích từng nhịp thì đồng hồ vẫn chạy.
Gương soi có cái giếng ở trong thì thả sỏi vào ảnh giếng sẽ nghe tõm chứ?|Đó chỉ là ảnh phản chiếu. Viên sỏi sẽ chạm mặt gương.
Mình bước xa gương phẳng một bước thì ảnh phải đứng nguyên ở chỗ cũ nhỉ?|Ảnh cũng lùi xa mặt gương một bước. Khoảng cách từ bạn đến ảnh tăng thêm hai bước.|Thế mình tiến sát gương thì sao?|Ảnh cũng tiến sát mặt gương từ phía bên kia.
Lấy khăn trùm kín gương thì cảnh ngoài cửa cũng tối theo phải không?|Khăn chỉ che mặt gương. Cảnh ngoài cửa vẫn sáng như cũ.
Vết mực trên má nằm trong ảnh, lau gương là hết à?|Bạn cần lau vết mực trên má mình. Lau mặt gương chỉ có tác dụng nếu mực dính trên kính.

giay_cat
Gấp đôi tờ giấy một lần là có ngay hai tờ rời để chia cho hai người chứ?|Bạn vẫn chỉ có một tờ với hai lớp giấy. Muốn chia ra thì phải cắt hoặc xé theo nếp.
Cắt tờ bìa hình tròn làm đôi thì mỗi nửa là một hình tròn nhỏ à?|Cắt theo đường kính sẽ được hai nửa hình tròn. Mỗi nửa có một cạnh thẳng ở chỗ cắt.
Mình gấp tờ giấy làm tư. Mở ra thì diện tích giấy tăng gấp bốn so với lúc chưa gấp hả?|Tờ giấy mở ra có diện tích như ban đầu. Khi gấp, các phần chỉ chồng lên nhau.
Xé mất góc tờ đơn rồi ghép hai mép còn lại là góc bị xé tự lành nhỉ?|Phần giấy đã mất vẫn thiếu. Muốn ghép đủ bạn cần tìm lại mảnh góc hoặc vá thêm giấy.|Nếu tìm được mảnh góc thì ghép thế nào?|Bạn đặt hai mép rách khớp nhau rồi dán băng dính ở mặt sau.
Một nhát cắt thẳng qua giữa tờ giấy chữ nhật, không gấp, cho mình ba mảnh nhé?|Một nhát cắt thẳng từ mép này sang mép kia của tờ giấy hình chữ nhật chỉ chia nó thành hai mảnh.

tap_hop
Trong túi có sáu nút, trong đó hai nút xanh. Vậy cả túi có tám nút à?|Hai nút xanh đã nằm trong sáu nút được đếm. Cả túi vẫn có sáu nút.
Ba người đều biết hát, một trong ba người biết đàn nữa. Vậy có bốn người biểu diễn à?|Vẫn là ba người. Người biết đàn cũng thuộc nhóm biết hát.
Một giỏ có toàn trứng vịt. Nếu nhắm mắt lấy một quả thì chắc vẫn có thể bốc trúng trứng gà chứ?|Trong giỏ chỉ có trứng vịt nên quả lấy ra cũng là trứng vịt.
Tổ có tám bạn, mỗi bạn giơ cả hai tay. Mười sáu bàn tay là mười sáu bạn phải không?|Mỗi bạn được tính hai bàn tay, nên mười sáu bàn tay ở đây là của tám bạn.
Đếm năm căn nhà từ ngoài vào rồi đếm lại từ trong ra là con ngõ có mười nhà à?|Bạn vừa đếm cùng năm căn hai lần. Đổi hướng đếm không làm ngõ có thêm nhà.

chia_phan
Một ổ bánh cắt làm năm phần bằng nhau, mỗi người lấy một phần. Sáu người lấy cùng lúc là vừa nhỉ?|Năm phần như thế chỉ đủ cho năm người. Muốn chia đều cả sáu người thì cần cắt lại theo phần sáu.
Chia bảy hòn sỏi nguyên cho hai người, ai cũng được bốn hòn mà không thêm sỏi, được chứ?|Hai phần bốn hòn cần tám hòn. Với bảy hòn, bạn có thể chia mỗi người ba hòn rồi để dư một.
Chia hết một lít nước vào bốn chai bằng nhau, mỗi chai được nửa lít phải không?|Mỗi chai được một phần tư lít, tức 250 ml.
Có chín chỗ ngồi, mình để trống hai chỗ mà vẫn mời đủ chín người ngồi mỗi người một chỗ nhé?|Bạn chỉ còn bảy chỗ để mời ngồi. Muốn chín người đều có chỗ thì phải dùng cả hai chỗ kia.
Bốn cái cốc xếp thành hai đôi. Bỏ đi một cốc thì vẫn còn nguyên hai đôi chứ?|Ba cái cốc chỉ ghép được một đôi và còn lẻ một cái.

thu_tu
Mình vượt người đang đứng thứ hai trong cuộc chạy, vậy mình về nhất luôn nhỉ?|Vừa vượt người thứ hai thì bạn lên thứ hai. Người dẫn đầu vẫn ở phía trước.
Xếp một hàng sáu người, mình đứng thứ hai từ đầu thì cũng thứ hai từ cuối à?|Phía sau bạn còn bốn người, nên tính từ cuối bạn đứng thứ năm.
Mình đến sau cả hai bạn trong nhóm ba người. Vậy mình là người thứ hai đến nơi đúng không?|Hai bạn kia đã đến trước nên bạn là người thứ ba.
Trên giá chỉ có ba lọ đứng thành hàng. Lọ ở giữa lại đứng ngoài cùng bên trái được chứ?|Khi ba lọ đứng ở ba chỗ khác nhau thì lọ giữa có một lọ ở mỗi bên. Nó không thể đồng thời ở ngoài cùng bên trái.
Hai đứa về đích cùng lúc mà nhìn riêng giờ về đích cũng biết ngay ai nhanh hơn nhỉ?|Nếu hai đứa xuất phát cùng lúc và chạy cùng quãng đường thì hai bạn có cùng tốc độ trung bình. Chỉ giờ về đích chưa đủ để phân thắng thua.

chan_le
Hai số chẵn cộng lại ra số lẻ, lấy số nào làm ví dụ được?|Tổng hai số chẵn luôn chẵn. Cả hai đều chia hết cho hai nên tổng cũng chia hết cho hai.
Số 0 đứng riêng nên chắc chẳng chẵn cũng chẳng lẻ?|Số 0 là số chẵn vì chia cho hai được 0 và không dư.
Mười một chiếc tất mà xếp đủ sáu đôi thì bắt đầu từ chiếc nào?|Sáu đôi cần mười hai chiếc. Với mười một chiếc, bạn chỉ ghép được năm đôi và còn lẻ một chiếc.
Đếm cách hai từ số 4 thì tới số 9 sau mấy bước?|Từ 4 mà cứ cộng 2 thì chỉ gặp số chẵn. Bạn sẽ đi qua 8 rồi tới 10.
Một số nguyên nhân đôi có thể bằng 15 không, miễn là số ban đầu đủ nhỏ?|Nhân đôi số nguyên luôn cho số chẵn. Muốn được 15 thì số ban đầu phải là 7,5.

don_vi
Dải ruy băng dài 100 phân, vậy bằng mười mét à?|Một trăm phân bằng một mét. Mười mét phải là một nghìn phân.|Thế nửa dải dài mấy phân?|Nửa dải dài 50 phân.
Chai ghi 750 ml là chứa được bảy lít rưỡi nhỉ?|750 ml là ba phần tư lít. Bảy lít rưỡi mới là bảy nghìn rưỡi mililít.
Mười đồng xu xếp thành hàng thì hàng dài đúng mười gam phải không?|Gam dùng để đo khối lượng. Muốn biết hàng xu dài bao nhiêu bạn cần đo chiều dài hoặc biết đường kính mỗi đồng.
Có một mét vuông vải là biết ngay chiều dài tấm vải một mét à?|Bạn còn phải biết chiều rộng và hình dạng của tấm vải. Một mét vuông chỉ cho biết diện tích.
Cốc có vạch hai trăm mililít tức là nó tự nặng đúng hai trăm gam chứ?|Vạch đó cho biết thể tích chất lỏng, còn khối lượng của chiếc cốc phải đem cân.
""".strip()


REPAIRS += "\n\n" + """

trung_binh
Hai chiếc hộp có trung bình ba viên bi, vậy mở hộp nào cũng thấy đúng ba viên chứ?|Hai hộp có tổng cộng sáu viên. Một hộp có thể có hai viên còn hộp kia có bốn.|Nếu hộp nhỏ chỉ có một viên thì sao?|Hộp kia có năm viên.
Ba lượt ném được trung bình bốn điểm, tổng cả ba lượt là bốn phải không?|Tổng điểm là mười hai. Bốn điểm là mức trung bình cho một lượt.|Nếu hai lượt đầu đều được ba điểm thì lượt cuối mấy điểm?|Lượt cuối được sáu điểm.
Hai cuộn chỉ dài trung bình năm mét. Vậy cuộn dài hơn buộc phải dài đúng sáu mét nhỉ?|Hai cuộn cộng lại dài mười mét. Chỉ biết trung bình thì chưa biết cuộn dài hơn dài bao nhiêu.
Nhóm mình trung bình đọc hai truyện mỗi người. Người đọc nhiều nhất chắc cũng chỉ đọc hai truyện?|Có người đọc ít thì người khác có thể đọc nhiều hơn hai. Trung bình không cho biết mức cao nhất.
Nhiệt độ trung bình trong ngày là 25 độ thì lúc nào trong ngày cũng đúng 25 độ à?|Nhiệt độ có thể lên xuống trong ngày. Con số trung bình không cho biết nhiệt độ từng lúc.

dong_xu
Đồng xu cân đối ra mặt ngửa ba lần liền. Lần sau nhất định sấp để bù lại chứ?|Nếu các lần tung độc lập thì lần tới vẫn có thể ra ngửa. Đồng xu không bù cho kết quả trước đó.
Một viên xúc xắc chuẩn sáu mặt, lắc đủ mạnh thì cũng ra được số bảy nhỉ?|Sáu mặt chỉ mang số từ một đến sáu. Lắc mạnh không tạo thêm mặt số bảy.|Có hai viên thì làm sao ra bảy?|Chẳng hạn một viên ra ba, viên kia ra bốn thì tổng là bảy.
Hộp đựng hai thẻ đỏ và một thẻ vàng. Bốc ngẫu nhiên một thẻ thì hai màu dễ trúng như nhau à?|Nếu mỗi thẻ đều có cơ hội như nhau, khả năng bốc trúng màu đỏ gấp đôi màu vàng.
Túi chỉ có một viên sỏi, mình bốc ra rồi không bỏ lại. Lần hai sẽ được viên màu gì?|Túi đã rỗng nên lần hai không bốc được viên nào.
Gieo xúc xắc sáu lần mà chưa thấy mặt sáu thì lần thứ bảy chắc chắn phải ra sáu?|Mỗi lần gieo vẫn có thể ra bất kỳ mặt nào. Sáu lần trước chưa ra không buộc lần sau phải ra.

tuong_quan
Hôm mình đi tất sọc thì đội thắng. Vậy cứ đi tất sọc là đội sẽ thắng hả?|Một trận thắng chưa cho thấy đôi tất ảnh hưởng đến kết quả.|Vậy kể lại thế nào cho đúng?|Bạn có thể nói hôm đó đội thắng và bạn tình cờ đi đôi tất sọc.
Cứ nghe tiếng rao là thấy trời sáng. Có phải tiếng rao làm mặt trời mọc?|Người bán thường đi rao vào buổi sáng. Mặt trời vẫn mọc cả hôm người đó nghỉ.
Hai chậu cây lớn khác nhau, chậu cao hơn có buộc dây vàng. Thế là dây vàng làm cây mau lớn nhỉ?|Còn có thể khác nhau về giống, nước tưới hoặc ánh sáng. Chỉ nhìn hai chậu ấy chưa đủ để quy cho sợi dây.
Mình đổi bút xong viết đẹp hơn một hôm. Vậy ai dùng cây bút ấy cũng sẽ viết đẹp à?|Một lần viết đẹp chưa đủ để kết luận cho mọi người. Cách cầm bút và tay viết cũng có ảnh hưởng.
Gà gáy trước lúc chuông reo. Nếu gà im thì đồng hồ sẽ quên reo chứ?|Chuông chạy theo giờ đã hẹn. Hai tiếng thường nối nhau không có nghĩa tiếng trước làm phát ra tiếng sau.

nhiet
Hai túi nước đều ấm 30 độ, đổ chung lại là nước nóng 60 độ à?|Nếu không đun thêm và bỏ qua trao đổi nhiệt với bên ngoài, nước trộn vẫn ở 30 độ.
Khăn quấn bình tự sinh nhiệt nên nước nguội trong bình sẽ sôi dần nhỉ?|Khăn chủ yếu làm chậm trao đổi nhiệt. Quấn khăn không đủ làm nước nguội sôi lên.
Mở tủ lấy thìa kim loại và thìa gỗ đã để lâu cạnh nhau, thìa kim loại sờ lạnh hơn nên chắc nhiệt độ thấp hơn?|Hai thìa có thể cùng nhiệt độ. Kim loại dẫn nhiệt khỏi tay nhanh hơn nên bạn thấy lạnh hơn.
Nước vừa đông lại thì phần nước đá biến mất khỏi cân chứ?|Nước đá vẫn có khối lượng. Nếu không thất thoát nước thì khối lượng trước và sau khi đông bằng nhau.
Cốc nước còn nguyên mà nguội đi, thế là có nước rò ra ngoài đúng không?|Nước có thể nguội chỉ vì truyền nhiệt ra xung quanh. Chưa thể dựa vào nhiệt độ để kết luận cốc bị rò.

bay_hoi
Quần áo phơi trong râm không gặp nắng thì chẳng thể khô được à?|Nước vẫn bay hơi trong bóng râm. Chỗ thoáng gió giúp áo mau khô hơn.|Mình nên treo áo sát nhau cho gọn không?|Bạn chừa một khoảng giữa các áo để gió lùa qua.
Nước phải sôi mới bay hơi, vậy vũng nước dưới sân chắc bị ai múc mất nhỉ?|Nước bay hơi cả khi chưa sôi. Một vũng nhỏ có thể cạn dần dù không ai múc.
Phơi hai chiếc khăn giống nhau, cứ cuộn chặt lại là cả hai mau khô hơn chứ?|Trải khăn ra thì phần vải tiếp xúc với không khí rộng hơn. Cuộn chặt thường làm lớp trong lâu khô.
Giọt nước ngoài thành cốc lạnh là nước chui xuyên qua kính à?|Hơi nước trong không khí gặp mặt cốc lạnh rồi ngưng tụ thành giọt.
Gương mờ sau khi tắm, chắc gương tự tiết ra nước phải không?|Hơi nước gặp mặt gương mát và đọng thành những giọt nhỏ. Chính lớp giọt ấy làm gương mờ.

nam_cham
Thìa bằng nhôm là kim loại, vậy nam châm tủ lạnh chắc hút chặt nhỉ?|Không phải kim loại nào cũng bị nam châm hút mạnh. Loại gắn trên tủ lạnh thường không giữ được thìa nhôm.
Hai cực bắc của hai thanh nam châm quay vào nhau thì hút chứ?|Hai cực cùng tên đẩy nhau. Quay một cực bắc về phía một cực nam thì chúng mới hút nhau.|Nếu mình quay cả hai thanh cùng lúc, để hai cực nam đối nhau thì sao?|Hai cực nam cũng đẩy nhau.
Bẻ đôi thanh nam châm là có một nửa toàn cực bắc và một nửa toàn cực nam à?|Mỗi mảnh lại có cả cực bắc lẫn cực nam.
Kẹp tờ giấy mỏng giữa nam châm và cánh tủ thép thì lực hút tắt ngay phải không?|Lực hút vẫn có thể xuyên qua tờ giấy mỏng. Giấy có thể được giữ lại giữa nam châm và cánh tủ.
Nắp hộp nhựa không bị nam châm hút thì nam châm hỏng rồi nhỉ?|Nhựa thường không bị nam châm hút. Bạn có thể thử bằng một chiếc kẹp giấy thép.

noi_chim
Cứ vật nặng là chìm nên chiếc thuyền thép chẳng thể nổi được đúng không?|Thân thuyền rỗng chiếm chỗ của nhiều nước. Lực đẩy của nước có thể đủ để giữ cả thuyền nổi.
Viên sỏi bé hơn khúc gỗ, vậy sỏi nhất định phải nổi hơn gỗ chứ?|Kích thước riêng lẻ chưa quyết định nổi hay chìm. Một viên sỏi nhỏ vẫn có thể chìm trong khi khúc gỗ lớn nổi.
Quả bóng nổi trên mặt nước vì không có trọng lượng à?|Quả bóng vẫn có trọng lượng. Khi nó nổi yên, lực đẩy của nước cân bằng với trọng lượng ấy.
Ấn quả bóng kín khí xuống nước rồi buông tay, nó nổi lên vì nước ở dưới rút đi à?|Nước đẩy quả bóng lên. Khi lực đẩy lớn hơn trọng lượng của bóng, bóng trồi lên mặt nước.
Một khối gỗ đang nổi mà có một phần chìm dưới nước thì phải tính là đã chìm hẳn chứ?|Vật nổi thường vẫn ngập một phần. Chìm hẳn nghĩa là toàn bộ vật đã ở dưới mặt nước.

khong_khi
Chai trông rỗng, bên trong chắc chẳng có gì kể cả không khí?|Một chai mở nắp ở trong phòng vẫn chứa không khí. Ta chỉ không thấy nó bằng mắt.
Bơm thêm không khí vào bóng kín mà bóng căng lên thì bên trong vẫn trống y như cũ à?|Bóng chứa thêm không khí. Khí bên trong đẩy thành bóng ra làm bóng căng hơn.
Úp thẳng cái cốc vào chậu nước, nước phải lập tức đầy tới đáy cốc đúng không?|Không khí mắc trong cốc chiếm chỗ nên nước không thể lấp đầy ngay. Nghiêng cốc cho khí thoát ra thì nước mới vào thêm.
Không nhìn thấy gió thì gió chỉ là cảm giác trên da thôi nhỉ?|Gió là không khí chuyển động. Bạn có thể thấy tác động của nó khi dải vải bay hoặc lá cây rung.
Bóp một ống tiêm bịt đầu mà pít tông nhích vào được, chắc không khí trong đó biến mất à?|Không khí bị nén nên chiếm ít chỗ hơn. Nếu đầu ống kín thì khí vẫn ở bên trong.

nhan_dien
Hai người trùng ngày sinh thì nhất thiết là anh em sinh đôi phải không?|Người không cùng cha mẹ vẫn có thể sinh cùng ngày. Ngày sinh trùng nhau chưa đủ để gọi là sinh đôi.|Vậy trên thiệp mình gọi hai bạn ấy thế nào?|Bạn có thể viết “Chúc mừng sinh nhật hai bạn”.
Hai người ký cùng một tên thì chắc cùng một người chứ?|Nhiều người có thể trùng tên. Muốn xác định người ký, bạn cần thêm thông tin.
Hai chiếc cúc cùng màu thì chắc chắn vừa cùng một khuy áo nhỉ?|Còn phải so kích thước cúc với khuy. Màu giống nhau chưa cho biết chúng có vừa không.
Hai căn phòng có cửa sơn giống hệt nhau. Nhìn riêng màu cửa là biết phòng của mình à?|Cả hai cửa đều cùng màu nên dấu hiệu ấy chưa đủ. Bạn cần nhìn số phòng hoặc một đặc điểm khác.
Hai bài hát mở đầu bằng một nốt giống nhau thì chắc cả giai điệu cũng giống nhau?|Một nốt chỉ là chỗ bắt đầu. Các nốt và nhịp phía sau có thể hoàn toàn khác nhau.

dieu_kien
Ai lấy đất nặn cũng mang tạp dề. Thấy một bạn mang tạp dề là biết bạn ấy đang nặn đất nhỉ?|Bạn ấy cũng có thể mang tạp dề để vẽ. Lời dặn chỉ cho biết người nặn đất phải mặc gì.
Có mưa thì mái ngói ướt. Giờ ngói ướt, vậy đích thị vừa mưa hả?|Ngói còn có thể ướt do người ta xịt nước. Mái ướt chưa đủ chứng minh vừa có mưa.
Hễ kéo dây là chuông reo. Nghe chuông reo thì chắc mình vừa kéo dây chứ?|Có thể người khác kéo dây. Tiếng chuông chưa cho biết ai kéo.
Ai tập đủ năm buổi đều nhận khăn. Bạn mình có khăn thì chắc đã tập đủ năm buổi à?|Bạn ấy có thể nhận khăn bằng cách khác. Cần biết thêm chiếc khăn đến từ đâu.
Nếu đèn báo đỏ thì máy ngừng. Máy vừa ngừng, mình ghi chắc chắn đèn đỏ nhé?|Máy cũng có thể ngừng vì người vận hành tắt nó. Muốn ghi màu đèn, bạn cần nhìn đèn hoặc có người xác nhận.

mat_tin
Mẩu giấy chỉ ghi “đã giao hàng”. Mình điền đại giờ giao là tám giờ cho đủ sổ nhé?|Mẩu giấy chưa cho biết giờ giao. Bạn để trống mục giờ hoặc hỏi lại người giao.|Thế ghi được gì ngay bây giờ?|Bạn có thể ghi là hàng đã được giao.
Ảnh bị cắt mất nửa biển số, bạn đọc chính xác phần khuất giúp mình nhé?|Phần bị cắt không còn trong ảnh này. Muốn đọc đủ biển số cần ảnh gốc hoặc một góc chụp khác.
Hộp không có nhãn, lắc nghe lạo xạo. Chắc chắn là đỗ xanh chứ?|Tiếng lạo xạo chưa phân biệt được đỗ xanh với các hạt khác. Phải nhìn bên trong mới biết.
Mình nhặt được mảnh giấy ghi “gặp ở cửa sau”, vậy người viết tên gì?|Mảnh giấy chỉ nói chỗ gặp. Chưa có chi tiết nào để xác định tên người viết.
Bản thu không có tiếng trong mười giây đầu. Có thể ghi chắc là chẳng ai có mặt không?|Khoảng im lặng chỉ cho thấy máy không ghi được tiếng lúc đó. Người ta vẫn có thể có mặt mà không nói.

ty_le
Hai muỗng siro pha với bốn muỗng nước. Nếu tăng gấp đôi cả hai thì vị ngọt tăng gấp đôi chứ?|Tỉ lệ siro với nước vẫn như cũ nên độ ngọt gần như giữ nguyên. Bạn chỉ có nhiều nước pha hơn.
Cắt bản đồ in làm đôi thì khoảng cách ngoài đường giữa hai làng cũng ngắn đi à?|Cắt tờ bản đồ không làm hai làng dịch chuyển. Khoảng cách ngoài đường vẫn như cũ.
Bản vẽ phóng to gấp đôi theo cả dài và rộng. Vậy diện tích trên giấy chỉ gấp đôi thôi?|Chiều dài và chiều rộng cùng gấp đôi nên diện tích gấp bốn.
Công thức cho bốn người cần hai bát gạo. Nấu cho hai người thì phải gấp đôi gạo nhỉ?|Giữ nguyên khẩu phần thì hai người chỉ cần một bát gạo.
Hôm qua quầy có một khách, hôm nay hai khách. Tăng một trăm phần trăm tức là thêm một trăm người phải không?|Tăng một trăm phần trăm ở đây là tăng bằng số khách hôm qua, tức thêm một người.

phan_so
Một phần tám cái bánh lớn hơn một phần tư cùng cái bánh vì tám lớn hơn bốn nhỉ?|Cùng một cái bánh, chia thành tám phần đều nhau thì mỗi phần nhỏ hơn khi chia thành bốn.
Hai nửa quả khác cỡ chụm lại chắc nặng bằng một quả bất kỳ đúng không?|Hai nửa thuộc hai quả khác cỡ nên không thể biết tổng khối lượng nếu chưa cân.
Mình ăn một nửa cái bánh, rồi ăn một nửa phần còn lại. Thế là hết bánh luôn nhỉ?|Bạn mới ăn ba phần tư cái bánh. Vẫn còn lại một phần tư.
Một phần ba và hai phần sáu ghi khác nhau nên lượng vải chắc khác nhau?|Nếu lấy trên cùng một tấm vải thì hai phần đó bằng nhau. Rút gọn hai phần sáu được một phần ba.
Một nửa của nửa lít là cả lít vì có hai chữ nửa phải không?|Lấy một nửa của nửa lít là chia tiếp cho hai, còn một phần tư lít.

loi_hen
Mình hẹn có mặt ở hai phòng cách xa nhau đúng cùng một phút, ở phòng nào trước để vẫn có mặt cả hai?|Bạn không thể có mặt trực tiếp ở cả hai phòng cùng lúc. Cần đổi một giờ hẹn hoặc nhờ người thay.
Hạn nộp là trước trưa, mình nộp lúc một giờ chiều vẫn sớm hơn trưa chứ?|Một giờ chiều là sau trưa. Muốn kịp hạn này, bạn phải nộp trước 12 giờ.
Buổi tập dài 40 phút bắt đầu lúc chín giờ. Chín giờ rưỡi mình ra về là đã tập đủ nhỉ?|Chín giờ rưỡi mới được 30 phút. Tập đủ thì đến chín giờ bốn mươi mới xong.
Xe chạy mất hai tiếng, mình lên xe lúc mười giờ và xuống đúng mười giờ rưỡi cùng buổi thì đủ chuyến chứ?|Từ mười giờ đến mười giờ rưỡi chỉ có nửa tiếng. Nếu đi đủ hai tiếng thì đến nơi lúc mười hai giờ.
Mình chỉ rảnh sau bốn giờ, bạn kia chỉ rảnh trước ba giờ cùng ngày. Chọn giờ nào nằm trong cả hai khoảng?|Hai người không rảnh cùng lúc. Muốn gặp hôm đó thì một người phải đổi lịch.|Nếu bạn kia rảnh thêm từ năm đến sáu giờ chiều thì sao?|Hai bạn có thể gặp lúc năm giờ chiều.

lenh_trai
Viết cho mình đúng hai dòng, trong đó dòng thứ ba phải có chữ cuối nhé.|Văn bản đúng hai dòng sẽ không có dòng thứ ba. Bạn muốn đặt chữ ấy ở dòng hai hay muốn thêm một dòng?
Mình cần một chuỗi toàn chữ số nhưng phải có chữ cái K. Viết sao cho đủ cả hai?|Nếu có chữ K thì chuỗi không còn toàn chữ số. Bạn cần bỏ một trong hai điều kiện.
Danh sách phải rỗng nhưng mục đầu tiên ghi cái kéo. Bạn điền giúp mình nhé.|Danh sách rỗng không có mục đầu tiên. Nếu điền cái kéo thì danh sách sẽ có một mục.
Tìm một số nguyên vừa nhỏ hơn ba vừa lớn hơn năm cho mình đi.|Không có số nguyên nào thỏa cả hai điều kiện ấy. Số lớn hơn năm cũng đã lớn hơn ba.
Hãy viết một câu không có chữ nào, nhưng giữ nguyên cụm “cánh đồng” trong câu.|Giữ cụm “cánh đồng” thì câu đã có chữ. Bạn muốn để trống hay giữ cụm ấy?

doc_ky_hieu
Mũi tên trên hộp chỉ lên trời, vậy cứ lật ngược hộp thì trời cũng đổi hướng à?|Mũi tên chỉ cách đặt hộp. Lật hộp chỉ làm ký hiệu quay theo.
Nhìn thấy chữ “mẫu” trên tấm vải thì có nghĩa mình đã đặt mua rồi nhỉ?|Chữ ấy cho biết đây là vải mẫu. Nó chưa nói bạn đã đặt hàng.
Dấu cộng giữa hai số có nghĩa là phải nhân chúng lên chứ?|Dấu cộng yêu cầu làm phép cộng. Dấu nhân mới dùng khi nhân hai số.
Số phòng 12 chắc chắn là phòng có mười hai giường phải không?|Số phòng dùng để nhận ra phòng nào. Muốn biết số giường, bạn cần xem thông tin của phòng.
Thước bị mất đoạn đầu, mình đặt vật từ vạch 3 đến vạch 11 thì vật dài 11 phân chứ?|Bạn lấy số cuối trừ số đầu, được 8 phân. Chỉ khi bắt đầu ở vạch 0 mới đọc thẳng số cuối.
""".strip()


def repair_rows(block):
    key, *entries = block.splitlines()
    for entry in entries:
        fields = entry.split("|")
        if len(fields) not in (2, 4):
            raise ValueError(entry)
        yield row("D/" + key, list(zip(fields[::2], fields[1::2])))


# The unit of assignment is the entire authored scenario, before expansion.
# Sort by versioned digest within each task to obtain the exact held-out quotas.
GROUPS = {
    "A": (STATE, state_rows, 15, 30),
    "B": (ROLE, role_rows, 10, 20),
    "C": (NOTES, note_rows, 10, 20),
    "D": (REPAIRS.split("\n\n"), repair_rows, 5, 10),
}
EXPECTED = {"train": {"A": 300, "B": 200, "C": 250, "D": 150},
            "eval": {"A": 30, "B": 20, "C": 20, "D": 10}}


def generate():
    batches = {"train": [], "eval": []}
    for category, (scenarios, expand, width, quota) in GROUPS.items():
        def family(block):
            return category + "/" + re.split(r"[|\n]", block, maxsplit=1)[0]

        ordered = sorted(scenarios, key=lambda block: digest("scenario/" + SOURCE + "/" + family(block)))
        if len(set(map(family, ordered))) != len(ordered) or quota % width:
            raise ValueError(f"Invalid scenario partition for {category}")
        for rank, block in enumerate(ordered):
            split = "eval" if rank < quota // width else "train"
            rows = list(expand(block))
            if len(rows) != width or any(r["family_id"] != family(block) for r in rows):
                raise ValueError(family(block))
            batches[split].extend(dict(r, split=split) for r in rows)
    for rows in batches.values():
        rows.sort(key=lambda r: digest(json.dumps(r["messages"], ensure_ascii=False)))
    return batches


def norm(text):
    return _norm_overlap_key(unicodedata.normalize("NFC", text))


def contains(text, term):
    return " " + norm(term) + " " in " " + norm(text) + " "


# Scenario-specific proper nouns (including names in answer/forbid fields).
# Word boundaries matter: the common word "mình" is not the name "Minh".
PROTECTED = """
Trang|Trâm|Lan|Hùng|Minh|Nam|Bơ|Đà Lạt|Nha Trang|Hải Phòng|Hà Nội|Sài Gòn|Hội An|Bình|ông Tư|
Kim Lân|Nam Cao|Tô Hoài|Nguyễn Du|Tắt đèn|chị Dậu|Chí Phèo|Xuân tóc đỏ|sông Hương|Huế|Cần Thơ|
Đà Nẵng|Lý Thái Tổ|Thăng Long|Qua Đèo Ngang|Bà Huyện Thanh Quan|Hồ Xuân Hương|Xuân Quỳnh|
Trường Sa|Hoàng Sa|Biển Đông|Trung Quốc|Số đỏ|Vũ Trọng Phụng|Fansipan|Cà Mau|Lào Cai|
Hoàng Liên Sơn|sông Hồng|Hồ Chí Minh|World Cup|Mùa gió tím|X99
""".replace("\n", "").split("|")
# Some names double as common Vietnamese nouns (bình, nam, bơ). Block their
# proper-name spelling; match unambiguous phrases irrespective of capitalization.
PROPER_CASE = {"Bình", "Bơ", "Nam", "Trang", "Minh", "Lan"}


def protected_names(text):
    tokens = " " + norm(text) + " "
    return [name for name in PROTECTED if
            (re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text) if name in PROPER_CASE
             else " " + name.casefold() + " " in tokens)]


def frozen_index():
    suites = {"IDENTITY_EVAL_PROMPTS": list(IDENTITY_EVAL_PROMPTS)}
    choices, fragments = {}, {}
    for path, count in {**FROZEN, "benchmarks/vivid_idioms_eval_v1.jsonl": 200}.items():
        name = Path(path).name
        prompts, alternatives, reference_phrases = [], [], []
        for record in read_rows(ASSETS / path):
            prompts.extend(record.get("turns") or [record.get("question") or record["prompt"]])
            reference_phrases.extend(record.get("must_any", []) + record.get("forbid_any", []))
            if name == "vivid_idioms_eval_v1.jsonl":
                alternatives.append(record["question"].removeprefix("Câu nào có nghĩa sau đây? "))
            alternatives.extend(re.sub(r"^[A-Z][.)]\s*", "", x) for x in record.get("choices", []))
        if len(prompts) != count:
            raise ValueError(f"{name} has {len(prompts)} prompts, expected {count}")
        suites[name] = prompts
        choices[name] = alternatives
        fragments[name] = reference_phrases
    if len(suites["IDENTITY_EVAL_PROMPTS"]) != 8:
        raise ValueError("Incomplete identity suite")
    searchable = {k: sorted({unicodedata.normalize("NFC", p) for p in prompts + choices.get(k, [])})
                  for k, prompts in suites.items()}
    keys = {k: set(map(norm, prompts)) for k, prompts in suites.items()}

    def shingles(key):
        words = key.split()
        return {tuple(words[i:i+8]) for i in range(len(words) - 7)}

    eight = {k: {gram for p in [*prompts, *fragments.get(k, [])] for gram in shingles(norm(p))}
             for k, prompts in searchable.items()}

    @lru_cache(maxsize=16384)
    def hits(text):
        key = norm(text)
        grams = shingles(key)
        return tuple(k for k, prompts in searchable.items()
                     if key in keys[k] or not grams.isdisjoint(eight[k]) or overlaps_eval(text, prompts))

    return hits, {k: len(ps) for k, ps in suites.items()}


def require(ok, row, reason):
    if not ok:
        raise ValueError(f"{row['family_id']} {reason}: {row['messages']}")


def verify_content(r):
    family = r["family_id"][0]
    messages, evidence = r["messages"], r["verification"]
    texts = [m["content"] for m in messages]
    users, answers = texts[::2], texts[1::2]
    require(len(answers) in ((2, 3) if family in "AB" else (1, 2)), r, "turn count")
    if family == "A":
        new, keep, old = (evidence[k] for k in ("latest", "kept", "replaced"))
        require(len({new, keep, old}) == 3 and contains(users[0], old) and contains(users[0], keep)
                and contains(users[1], new) and contains(answers[-1], new)
                and (not evidence["ask_both"] or contains(answers[-1], keep)) and not contains(answers[-1], old), r, "state update")
    elif family == "B":
        actors, bindings = evidence["actors"], evidence["bindings"]
        require(2 <= len(set(actors)) == len(actors) <= 3 and len(set(bindings)) == 2 and set(bindings) <= set(actors)
                and all(contains(users[0], actor) for actor in actors), r, "cast")
        for prompt, answer, expected, predicate in zip(users[-2:], answers[-2:], bindings, evidence["predicates"], strict=True):
            subject = re.sub(r"^(?:Người đó là |Là )", "", answer).removesuffix(".")
            if predicate:
                require(subject.endswith(" " + predicate), r, "role predicate")
                subject = subject.removesuffix(" " + predicate)
            require(verify_grounded_reading(users[0], prompt, subject, [expected]) == 1, r, "role binding")
    elif family == "C":
        for prompt, answer, spec, lines in zip(users, answers, evidence["format_specs"], evidence["exact_lines"], strict=True):
            require(verify_format_constraints(answer, spec, prompt=prompt) == 1, r, f"format {spec}")
            if lines is not None:
                require(answer == "\n".join(lines), r, "line order, syntax or value")
    else:
        for prompt, answer in zip(users, answers):
            require(any(verify_format_constraints(answer, {"exact_sentences": n}, prompt=prompt) == 1
                        for n in (1, 2)), r, "repair length or quality")
    return len(answers) if family == "C" else 0


def conversation(r):
    return tuple(norm(m["content"]) for m in r["messages"])


def audit(batch, split, tok, hits, suites):
    counts, turns, lengths = Counter(), Counter(), []
    families, conversations = set(), set()
    supervised = format_replies = 0
    leak_counts = dict.fromkeys(suites, 0)
    slop = echo = contradict = dropped = names = 0
    for r in batch:
        family, msgs = r["family_id"], r["messages"]
        category = family.split("/")[0]
        require(r["source"] == SOURCE and r["domain_tag"] == DOMAIN and r["split"] == split, r, "schema")
        require([m["role"] for m in msgs] == ["user", "assistant"] * (len(msgs)//2), r, "roles")
        texts = [m["content"] for m in msgs]
        require(all(t.strip() == t and t and "<|" not in t for t in texts), r, "empty or invalid message")
        whole = " ".join(texts)
        require("meiiie" not in whole.casefold(), r, "identity injection")
        slop += sum(vietnamese_ai_slop_hits(t) for t in texts)
        for u, a in zip(texts[::2], texts[1::2]):
            echo += is_prompt_echo(u, a)
            contradict += has_self_contradiction(a)
        found = protected_names(whole)
        names += len(found)
        require(not found, r, f"probe names {found}")
        for suite in {s for t in [*texts, whole, " ".join(texts[::2])] for s in hits(t)}:
            leak_counts[suite] += 1
            raise ValueError(f"{family} overlaps {suite}: {texts}")
        format_replies += verify_content(r)
        encoded = encode_multiturn_sft(tok, msgs, max_len=MAX_LEN, domain_tag=DOMAIN, require_complete_end=True)
        if encoded is None:
            dropped += 1
        else:
            ids, mask = encoded
            lengths.append(len(ids))
            supervised += sum(mask)
        counts[category] += 1
        turns[len(msgs)//2] += 1
        families.add(family)
        key = conversation(r)
        require(key not in conversations, r, "duplicate conversation")
        conversations.add(key)
    if counts != EXPECTED[split] or any((slop, echo, contradict, dropped)):
        raise ValueError((split, counts, dict(slop=slop, echo=echo, contradict=contradict, dropped=dropped)))
    return dict(rows=len(batch), categories=dict(sorted(counts.items())), families=len(families),
                turns=dict(sorted(turns.items())), encoded_tokens=sum(lengths), supervised_tokens=supervised,
                min_tokens=min(lengths), mean_tokens=round(sum(lengths)/len(lengths), 2), max_tokens=max(lengths),
                exact_format_rows_passed=counts["C"], exact_format_replies_passed=format_replies,
                ai_slop_hits=slop, prompt_echoes=echo, self_contradictions=contradict, dropped_rows=dropped,
                probe_name_hits=names, frozen_overlap_rows=leak_counts)


def build(target=OUT):
    rows = generate()
    hits, suites = frozen_index()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as temp:
        stage = Path(temp)
        hashes, stats, families, conversations = {}, {}, {}, {}
        for split, batch in rows.items():
            path = stage / (("eval_" if split == "eval" else "") + SOURCE + ".jsonl")
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in batch), encoding="utf-8", newline="\n")
            serialized = read_rows(path)
            stats[split] = audit(serialized, split, tokenizer, hits, suites)
            families[split] = {r["family_id"] for r in serialized}
            conversations[split] = {conversation(r) for r in serialized}
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        isolation = dict(family_overlap=len(families["train"] & families["eval"]),
                         normalized_conversation_overlap=len(conversations["train"] & conversations["eval"]))
        if any(isolation.values()):
            raise ValueError(isolation)
        manifest = dict(version=SOURCE, tokenizer=TOKENIZER.relative_to(ASSETS).as_posix(),
                        tokenizer_sha256=hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
                        max_len=MAX_LEN, require_complete_end=True, frozen_prompt_counts=suites,
                        isolation=isolation, **stats, sha256=hashes)
        name = f"manifest_{SOURCE}.json"
        (stage / name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        for filename in (*hashes, name):
            (stage / filename).replace(target / filename)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))

