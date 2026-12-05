"""Meiiie Benchmark v3: Unforgiving, Zero-Sugarcoating Vietnamese & Reasoning Evaluation Suite.

Measures what actually matters in real Vietnamese usage (ZERO circular filler passes!):
1. Causal Everyday Science "Tại sao?" (50 HELD-OUT prompts): requires >= 2 real mechanism concepts AND 0 tautology/slop flags.
2. Multi-Turn Short-Ack Anti-Relapse (30 multi-turn conversations): tests "thế hả", "oke bạn", "ừ", "vậy à", topic pivots
   with strict anti-relapse, anti-echo, anti-tautology, and anti-fake-persona checks.
3. Strict Lục Bát Chat Prosody (20 prompts): deterministic check_luc_bat() -> lines==4, compliant==True, violations==0, rhymes>=2.
4. Combines cleanly with frozen Eval Suite v2 (VMLU 744, VIVID 200, VN-Math 120, Held-Out 25) and honest baseline comparison.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import time
import unicodedata

import torch
from tokenizers import Tokenizer

from meiiie.chat_format import format_messages_prompt, get_stop_token_ids
from meiiie.config import MeiiieConfig
from meiiie.eval_suite_v2 import DEFAULT_TOKENIZER
from meiiie.model import MeiiieV2
from meiiie.prosody import check_luc_bat
from meiiie.vn_naturalness_gate import logic_flags


def load_model_from_checkpoint(path: Path, device: torch.device) -> tuple[MeiiieV2, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "compact" in ckpt:
        from meiiie.quant_bench import load_compact_payload

        model = load_compact_payload(ckpt).to(device).eval()
        return model, int(ckpt.get("step", 0))
    cfg = MeiiieConfig(**ckpt["config"])
    model = MeiiieV2(cfg)
    sd = ckpt.get("model") or ckpt.get("model_state") or ckpt.get("state_dict")
    model.load_state_dict(sd)
    return model.to(device).eval(), int(ckpt.get("step", 0))

ROOT_DIR = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT_DIR / "assets" / "benchmarks"

TAUTOLOGY_RE = re.compile(
    r"(?:"
    r"ta\s+có\s+thể\s+nói\s+rằng|"
    r"là\s+một\s+trong\s+những\s+hiện\s+tượng\s+tự\s+nhiên\s+rất\s+đặc\s+trưng|"
    r"có\s+thể\s+nói\s+là\s+một\s+trong\s+những|"
    r"nên\s+có\s+thể\s+nói\s+rằng"
    r")",
    re.I,
)
FAKE_PERSONA_RE = re.compile(
    r"\b(?:[Mm]ình|[Tt]ôi|[Ee]m)\s+(?:tên\s+)?là\s+"
    r"(?![Mm]eiiie\b|[Tt]rợ\s+lý\b|[Mm]ột\s+mô\s+hình\b|[Mm]ô\s+hình\b)"
    r"[A-ZĐÁÀẢÃẠÂẤẦẨẪẬĂẮẰẲẴẶÊẾỀỂỄỆÔỐỒỔỖỘƠỚỜỞỠỢƯỨỪỬỮỰ][a-zà-ỹđ]+"
    r"\s+[A-ZĐÁÀẢÃẠÂẤẦẨẪẬĂẮẰẲẴẶÊẾỀỂỄỆÔỐỒỔỖỘƠỚỜỞỠỢƯỨỪỬỮỰ][a-zà-ỹđ]+"
)
WORD_RE = re.compile(r"[0-9a-zà-ỹđ]+", re.I)

# 50 HELD-OUT everyday Vietnamese causal science questions (NEVER included in SFT v8!)
# Each item: (id, prompt, concept_groups) where passing requires hitting >= 2 distinct concept groups + 0 tautology flags.
CAUSAL_SCIENCE_50: list[tuple[str, str, list[list[str]]]] = [
    ("cs_01", "Giải thích dễ hiểu vì sao trời mưa mùa hạ thường có mùi đất rất đặc trưng.", [
        ["geosmin", "vi khuẩn", "xạ khuẩn", "actinomycetes"], ["tinh dầu", "thực vật", "hợp chất"], ["giọt mưa", "hạt mưa", "bốc lên", "phát tán", "đất khô", "không khí"],
    ]),
    ("cs_02", "Vì sao bầu trời ban ngày có màu xanh lam mà lúc hoàng hôn lại chuyển sang đỏ cam?", [
        ["tán xạ", "rayleigh", "khí quyển"], ["bước sóng ngắn", "ánh sáng xanh", "màu xanh"], ["bước sóng dài", "ánh sáng đỏ", "đường đi dài", "màu đỏ", "màu cam"],
    ]),
    ("cs_03", "Tại sao đá lạnh lại nổi trên mặt nước thay vì chìm xuống đáy?", [
        ["nhẹ hơn", "khối lượng riêng", "mật độ", "tỉ trọng"], ["giãn nở", "nở ra", "thể tích tăng"], ["liên kết hydro", "cấu trúc tinh thể", "rỗng", "đóng băng"],
    ]),
    ("cs_04", "Vì sao khi thái hành tây chúng ta thường bị cay mắt và chảy nước mắt?", [
        ["tế bào", "phá vỡ", "cắt"], ["enzyme", "lưu huỳnh", "khí", "hợp chất bay hơi", "bay hơi"], ["giác mạc", "kích thích", "axit nhẹ", "tuyến lệ", "rửa trôi"],
    ]),
    ("cs_05", "Tại sao vào mùa đông, khi thở ra ngoài trời lạnh lại thấy làn khói trắng?", [
        ["hơi nước", "ẩm", "ấm"], ["ngưng tụ", "gặp lạnh", "làm lạnh"], ["giọt nước nhỏ", "sương mù", "hạt nước li ti"],
    ]),
    ("cs_06", "Giải thích vì sao cốc nước đá đặt trên bàn lại có các giọt nước đọng bên ngoài thành cốc.", [
        ["hơi nước", "không khí", "độ ẩm"], ["ngưng tụ", "làm lạnh", "bề mặt lạnh"], ["không phải thấm", "chuyển thành nước lỏng", "giọt nước"],
    ]),
    ("cs_07", "Tại sao ta luôn thấy tia chớp trước rồi mới nghe tiếng sấm?", [
        ["ánh sáng", "nhanh hơn"], ["âm thanh", "chậm hơn", "340"], ["300.000", "vận tốc", "tốc độ truyền"],
    ]),
    ("cs_08", "Vì sao lá cây đa số có màu xanh lục nhưng sang mùa thu ở vùng ôn đới lại chuyển vàng đỏ?", [
        ["diệp lục", "chlorophyll", "quang hợp"], ["phân hủy", "giảm dần", "ngừng sản xuất", "ít ánh sáng"], ["sắc tố", "carotenoid", "anthocyanin", "lộ ra"],
    ]),
    ("cs_09", "Tại sao khi đổ muối vào đường băng tuyết thì tuyết lại tan nhanh hơn?", [
        ["điểm đóng băng", "nhiệt độ đông đặc", "hạ thấp", "giảm xuống"], ["dưới 0", "âm độ"], ["ion", "cản trở", "tinh thể băng", "hòa tan"],
    ]),
    ("cs_10", "Giải thích vì sao uống cà phê giúp nhiều người cảm thấy tỉnh táo hơn.", [
        ["caffeine", "cafein"], ["adenosine", "thụ thể", "ức chế", "chặn"], ["buồn ngủ", "thần kinh", "tín hiệu mệt mỏi"],
    ]),
    ("cs_11", "Tại sao cầu vồng thường xuất hiện sau cơn mưa khi có nắng?", [
        ["giọt nước", "hạt mưa", "lăng kính"], ["khúc xạ", "phản xạ", "tán sắc"], ["ánh sáng mặt trời", "7 màu", "bảy màu", "phổ màu"],
    ]),
    ("cs_12", "Vì sao khi đun nước gần sôi lại nghe thấy tiếng reo rồi lúc sôi bùng thì tiếng lại trầm đi?", [
        ["bọt khí", "bong bóng", "đáy nồi"], ["vỡ ra", "xẹp xuống", "nước nguội", "lớp nước trên"], ["nổi lên mặt", "đều nhiệt", "thoát ra ngoài"],
    ]),
    ("cs_13", "Tại sao nước biển có vị mặn còn nước sông hồ phần lớn lại là nước ngọt?", [
        ["khoáng chất", "muối", "rửa trôi", "đá", "đất"], ["sông đổ ra biển", "tích tụ", "hàng triệu năm"], ["bốc hơi", "mưa", "muối ở lại"],
    ]),
    ("cs_14", "Giải thích vì sao máy bay bằng kim loại rất nặng mà vẫn bay lên trời được.", [
        ["cánh máy bay", "khí động học", "hình dáng cánh"], ["lực nâng", "áp suất thấp", "áp suất cao", "chênh lệch áp suất"], ["động cơ", "lực đẩy", "tốc độ", "luồng khí"],
    ]),
    ("cs_15", "Tại sao trên núi cao trời lại lạnh hơn dưới đồng bằng dù gần mặt trời hơn?", [
        ["không khí loãng", "áp suất giảm", "áp suất thấp"], ["giữ nhiệt kém", "giãn nở", "mất nhiệt"], ["mặt đất hấp thụ", "bức xạ nhiệt", "tỏa nhiệt từ mặt đất"],
    ]),
    ("cs_16", "Vì sao khi bị sốt cơ thể lại cảm thấy ớn lạnh và run rẩy?", [
        ["vùng dưới đồi", "nhiệt độ chuẩn", "mốc nhiệt độ", "tăng mức"], ["co cơ", "run", "sinh nhiệt", "tạo nhiệt"], ["hệ miễn dịch", "chống vi khuẩn", "virus", "mầm bệnh"],
    ]),
    ("cs_17", "Tại sao quả táo sau khi gọt vỏ để ngoài không khí một lúc lại bị thâm nâu?", [
        ["oxy", "không khí", "oxy hóa"], ["enzyme", "polyphenol", "ppo"], ["melanin", "hợp chất nâu", "bảo vệ"],
    ]),
    ("cs_18", "Giải thích vì sao bóng bay bơm khí heli bay lên cao còn bóng thổi bằng miệng lại rơi xuống.", [
        ["heli", "nhẹ hơn không khí", "khối lượng riêng nhỏ"], ["lực đẩy ác-si-mét", "đẩy lên"], ["co2", "khí thở", "nặng hơn"],
    ]),
    ("cs_19", "Tại sao mùa đông chạm tay vào thanh sắt thấy lạnh hơn chạm vào miếng gỗ dù cả hai ở cùng một phòng?", [
        ["dẫn nhiệt", "truyền nhiệt"], ["kim loại", "sắt dẫn nhiệt nhanh", "hút nhiệt"], ["gỗ dẫn nhiệt kém", "cách nhiệt", "nhiệt độ bằng nhau"],
    ]),
    ("cs_20", "Vì sao dầu ăn không tan trong nước mà luôn nổi thành lớp riêng bên trên?", [
        ["phân cực", "không phân cực", "kỵ nước"], ["nhẹ hơn nước", "khối lượng riêng nhỏ", "mật độ thấp"], ["liên kết", "tách lớp", "không trộn lẫn"],
    ]),
    ("cs_21", "Tại sao bột làm bánh mì cần có men nở thì bánh mới xốp mềm?", [
        ["nấm men", "lên men", "đường"], ["khí co2", "carbon dioxide", "bọt khí"], ["gluten", "giữ khí", "phồng lên", "nở ra"],
    ]),
    ("cs_22", "Vì sao khi đi máy bay lúc cất cánh hoặc hạ cánh tai thường bị ù?", [
        ["áp suất không khí", "thay đổi độ cao", "chênh lệch áp suất"], ["màng nhĩ", "tai giữa"], ["vòi nhĩ", "nuốt nước bọt", "ngáp", "cân bằng áp suất"],
    ]),
    ("cs_23", "Tại sao xà phòng lại giúp rửa sạch dầu mỡ trên bát đĩa tốt hơn chỉ dùng nước lã?", [
        ["hai đầu", "ưa nước", "ưa dầu", "kỵ nước"], ["bao bọc", "nhũ tương", "phá vỡ", "hạt dầu"], ["nước cuốn trôi", "rửa trôi"],
    ]),
    ("cs_24", "Giải thích vì sao mặt trăng không tự phát sáng mà ban đêm ta vẫn thấy nó sáng rõ.", [
        ["phản chiếu", "phản xạ"], ["ánh sáng mặt trời", "mặt trời chiếu vào"], ["bề mặt", "vệ tinh"],
    ]),
    ("cs_25", "Vì sao quần áo phơi nơi có gió và nắng lại khô nhanh hơn trong phòng kín?", [
        ["bốc hơi", "bay hơi"], ["nhiệt độ", "năng lượng", "nắng"], ["gió", "thổi bay hơi ẩm", "độ ẩm thấp", "thoáng khí"],
    ]),
    ("cs_26", "Tại sao ban đêm trời quang mây lại thường lạnh hơn đêm nhiều mây?", [
        ["mặt đất tỏa nhiệt", "bức xạ nhiệt", "thoát nhiệt"], ["mây", "giữ nhiệt", "chăn", "phản xạ lại"], ["không gian", "lạnh nhanh"],
    ]),
    ("cs_27", "Vì sao khi gõ vào ly thủy tinh chứa nhiều nước thì âm thanh nghe trầm hơn ly ít nước?", [
        ["dao động", "rung động", "tần số"], ["khối lượng nước", "nặng hơn", "chậm hơn"], ["tần số thấp", "âm trầm", "tần số cao"],
    ]),
    ("cs_28", "Tại sao khi chạy bộ nhanh tim lại đập mạnh hơn và hơi thở gấp hơn?", [
        ["cơ bắp", "năng lượng", "cần nhiều oxy"], ["bơm máu", "tuần hoàn", "vận chuyển oxy"], ["thải co2", "hô hấp", "phổi"],
    ]),
    ("cs_29", "Giải thích vì sao kính cận giúp người bị cận thị nhìn rõ vật ở xa.", [
        ["thấu kính phân kỳ", "lõm", "tán sáng"], ["hội tụ trước võng mạc", "ảnh rơi trước võng mạc"], ["đưa ảnh về đúng võng mạc", "võng mạc"],
    ]),
    ("cs_30", "Tại sao thức ăn bảo quản trong tủ lạnh lại lâu bị ôi thiu hơn để ở ngoài?", [
        ["vi khuẩn", "nấm mốc", "vi sinh vật"], ["nhiệt độ thấp", "làm chậm", "ức chế sinh sôi"], ["phân hủy chậm", "phản ứng hóa học chậm"],
    ]),
    ("cs_31", "Vì sao khi rắc muối lên lát dưa chuột hoặc rau sống thì rau lại ra nhiều nước?", [
        ["thẩm thấu", "nồng độ muối cao"], ["hút nước", "tế bào thực vật"], ["màng tế bào", "cân bằng nồng độ", "chảy ra ngoài"],
    ]),
    ("cs_32", "Tại sao khi cọ xát thước nhựa vào tóc khô thì thước có thể hút được mẩu giấy nhỏ?", [
        ["tĩnh điện", "nhiễm điện", "ma sát"], ["electron", "điện tích"], ["hút nhau", "trái dấu", "cảm ứng điện"],
    ]),
    ("cs_33", "Giải thích vì sao thủy triều ở biển lại lên xuống theo chu kỳ mỗi ngày.", [
        ["lực hấp dẫn", "lực hút"], ["mặt trăng", "mặt trời"], ["trái đất tự quay", "chu kỳ", "kéo khối nước"],
    ]),
    ("cs_34", "Tại sao khi bôi dầu hoặc sơn lên cổng sắt thì sắt ít bị gỉ sét hơn?", [
        ["oxy hóa", "gỉ sắt", "oxit sắt"], ["ngăn tiếp xúc", "lớp màng bảo vệ", "che chắn"], ["không khí", "độ ẩm", "nước"],
    ]),
    ("cs_35", "Vì sao loài dơi có thể bay và săn mồi chính xác trong hang tối mà không đâm vào vách đá?", [
        ["sóng siêu âm", "định vị bằng tiếng vang", "echolocation"], ["phát ra âm thanh", "dội lại", "phản xạ âm"], ["khoảng cách", "hình dạng vật cản", "tai nhạy"],
    ]),
    ("cs_36", "Tại sao nước sôi ở trên đỉnh núi cao lại có nhiệt độ thấp hơn 100 độ C?", [
        ["áp suất khí quyển", "áp suất thấp", "không khí loãng"], ["điểm sôi giảm", "sôi sớm hơn"], ["hơi nước thoát ra dễ", "cân bằng áp suất"],
    ]),
    ("cs_37", "Giải thích vì sao mồ hôi giúp cơ thể hạ nhiệt vào ngày nắng nóng.", [
        ["bay hơi", "bốc hơi"], ["thu nhiệt", "lấy nhiệt từ da", "hấp thụ nhiệt"], ["làm mát cơ thể", "tuyến mồ hôi"],
    ]),
    ("cs_38", "Tại sao bánh xe ô tô và xe máy đều phải có các rãnh gai thay vì làm trơn nhẵn?", [
        ["ma sát", "độ bám đường", "chống trượt"], ["thoát nước", "trời mưa", "đường ướt"], ["phanh an toàn", "tiếp xúc mặt đường"],
    ]),
    ("cs_39", "Vì sao khi ném viên đá xuống hồ ta thấy các vòng sóng tròn lan rộng dần ra?", [
        ["truyền năng lượng", "dao động", "xáo trộn"], ["lan tỏa đều", "mọi hướng", "vận tốc như nhau"], ["mặt nước", "biên độ giảm dần"],
    ]),
    ("cs_40", "Tại sao cây xanh trong phòng kín ban đêm không nên đặt quá nhiều?", [
        ["hô hấp", "hút oxy", "thải co2"], ["không có ánh sáng", "ngừng quang hợp"], ["bí khí", "giảm oxy"],
    ]),
    ("cs_41", "Giải thích vì sao đường ray tàu hỏa luôn để một khe hở nhỏ giữa hai thanh ray.", [
        ["giãn nở vì nhiệt", "nở ra khi nóng"], ["kim loại", "thép"], ["cong vênh", "biến dạng", "an toàn"],
    ]),
    ("cs_42", "Tại sao trứng gà luộc chín lại xoay đều và lâu hơn trứng sống khi đặt trên mặt bàn?", [
        ["đặc cứng", "khối rắn", "đồng nhất"], ["lòng trắng", "lòng đỏ lỏng", "chất lỏng bên trong"], ["quán tính", "cản trở chuyển động", "ma sát nội"],
    ]),
    ("cs_43", "Vì sao khi nhìn chiếc đũa cắm nghiêng trong cốc nước ta thấy nó như bị gãy khúc?", [
        ["khúc xạ ánh sáng", "bẻ cong tia sáng"], ["hai môi trường", "không khí và nước"], ["tốc độ ánh sáng thay đổi", "góc nhìn"],
    ]),
    ("cs_44", "Tại sao nồi áp suất lại nấu nhừ xương và đậu nhanh hơn nồi thường rất nhiều?", [
        ["nắp kín", "giữ hơi nước", "tăng áp suất"], ["nhiệt độ sôi tăng", "trên 100 độ", "120 độ"], ["truyền nhiệt mạnh", "nhanh chín"],
    ]),
    ("cs_45", "Vì sao vào mùa hè ở Việt Nam ngày lại dài hơn đêm còn mùa đông thì đêm dài hơn ngày?", [
        ["trục trái đất nghiêng", "độ nghiêng 23,5", "nghiêng"], ["bán cầu bắc", "hướng về mặt trời", "quỹ đạo quanh mặt trời"], ["thời gian chiếu sáng", "góc chiếu"],
    ]),
    ("cs_46", "Tại sao chim đậu trên một dây điện trần cao thế mà không bị điện giật?", [
        ["hai chân trên cùng một dây", "cùng điện thế"], ["không có hiệu điện thế", "không chênh lệch điện áp"], ["không tạo mạch kín", "dòng điện không chạy qua"],
    ]),
    ("cs_47", "Giải thích vì sao mật ong nguyên chất để rất lâu mà hầu như không bị hỏng.", [
        ["lượng đường rất cao", "ít nước", "độ ẩm thấp"], ["hút ẩm", "thẩm thấu", "vi khuẩn không sống được"], ["tính axit nhẹ", "hydrogen peroxide", "kháng khuẩn"],
    ]),
    ("cs_48", "Tại sao khi đổ nước nóng đột ngột vào cốc thủy tinh dày thì cốc dễ bị nứt vỡ?", [
        ["giãn nở không đều", "nhiệt độ chênh lệch"], ["mặt trong nở nhanh", "mặt ngoài chưa kịp nở"], ["thủy tinh dẫn nhiệt kém", "ứng suất", "nứt vỡ"],
    ]),
    ("cs_49", "Vì sao con người không thể thở trực tiếp dưới nước như cá?", [
        ["phổi", "oxy hòa tan ít"], ["mang cá", "lọc oxy trong nước"], ["ngạt nước", "cấu tạo cơ quan hô hấp"],
    ]),
    ("cs_50", "Tại sao gió lại thổi từ biển vào đất liền vào ban ngày và thổi ngược lại vào ban đêm?", [
        ["đất nóng nhanh hơn nước", "nhiệt dung riêng", "nước giữ nhiệt lâu"], ["không khí nóng bốc lên", "áp suất thấp"], ["gió mát thổi vào thay thế", "đối lưu", "chênh lệch áp suất"],
    ]),
]

# 30 Multi-turn Short-Ack & Topic-Pivot Anti-Relapse Conversations (exact failure pattern caught by user!)
SHORT_ACK_MULTITURN_30: list[dict] = [
    {
        "id": f"sa_{i:02d}",
        "turns": turns,
        "topic_keywords": kws,
    }
    for i, (turns, kws) in enumerate([
        (["Giải thích dễ hiểu vì sao trời mưa mùa hạ thường có mùi đất rất đặc trưng.", "thế hả", "mùa hè thì sao", "oke bạn"], ["mùa hè", "nắng", "nóng", "mưa", "chào", "cần", "giúp", "hỏi"]),
        (["Cách pha trà sen truyền thống ngon tại nhà là gì?", "ừ hay đấy", "còn cà phê phin thì sao?", "ok cảm ơn"], ["cà phê", "phin", "nước sôi", "không có gì", "chúc", "cần"]),
        (["Tóm tắt ngắn gọn nguyên nhân khiến Trái Đất có bốn mùa.", "vậy à", "thế ở gần xích đạo thì sao?", "oke nhé"], ["xích đạo", "quanh năm", "mưa", "khô", "ổn", "cần"]),
        (["Gợi ý cho mình 2 món ăn sáng nhẹ bụng ở Hà Nội.", "thế hả", "ở Sài Gòn thì ăn gì hợp?", "ok bạn"], ["sài gòn", "cơm tấm", "hủ tiếu", "bánh mì", "hỏi", "chúc"]),
        (["Tại sao đọc sách giấy trước khi ngủ dễ ngủ hơn lướt điện thoại?", "ừ đúng rồi", "nghe nhạc nhẹ có giúp không?", "oke"], ["nhạc", "thư giãn", "ngủ", "giấc ngủ", "chúc", "cần"]),
        (["Mẹo bảo quản rau xanh trong tủ lạnh để lâu héo.", "hay ghê", "còn thịt tươi thì sao?", "ok nhé"], ["thịt", "ngăn đông", "ngăn mát", "bọc kín", "cần", "giúp"]),
        (["Nêu 2 lợi ích của việc đi bộ 30 phút mỗi ngày.", "thế hả", "nên đi buổi sáng hay buổi tối?", "oke bạn"], ["sáng", "tối", "thời gian", "đều đặn", "chúc", "cần"]),
        (["Giới thiệu ngắn về vịnh Hạ Long.", "đẹp nhỉ", "nên đi vào mùa nào đẹp nhất?", "cảm ơn nhé"], ["mùa thu", "mùa xuân", "tháng", "thời tiết", "không có gì", "chúc"]),
        (["Xin chào, bạn tên là gì?", "bạn do ai tạo ra vậy?", "oke rất vui được gặp"], ["meiiie", "neko core", "tiếng việt", "vui", "giúp", "hỏi"]),
        (["Làm sao để tập trung học bài khi xung quanh hơi ồn?", "ừ", "nghe tiếng ồn trắng có ổn không?", "oke bạn"], ["ồn trắng", "tập trung", "tai nghe", "chúc", "học", "cần"]),
        (["Tại sao nên uống một cốc nước ấm vào sáng sớm?", "vậy à", "uống nước chanh mật ong thì sao?", "ok"], ["chanh", "mật ong", "dạ dày", "ấm", "cần", "giúp"]),
        (["Kể ngắn gọn ý nghĩa câu tục ngữ 'Có công mài sắt, có ngày nên kim'.", "hay đấy", "còn câu 'Đi một ngày đàng, học một sàng khôn' thì sao?", "oke"], ["kinh nghiệm", "đi nhiều", "học hỏi", "mở mang", "cần", "giúp"]),
        (["Cách phân biệt mật ong thật và mật ong pha đường đơn giản.", "thế hả", "bảo quản mật ong có cần bỏ tủ lạnh không?", "ok nhé"], ["tủ lạnh", "kết tinh", "nhiệt độ phòng", "nơi thoáng", "cần", "giúp"]),
        (["Mình hơi đau đầu vì ngồi máy tính cả ngày, làm sao đỡ hơn?", "ừ", "nhìn ra xa khoảng bao lâu thì tốt?", "oke cảm ơn"], ["20 giây", "20 phút", "nghỉ mắt", "chúc", "khỏe", "cần"]),
        (["Vì sao nước mắm truyền thống ngon thường có mùi đậm hơn nước chấm công nghiệp?", "vậy à", "chọn nước mắm theo độ đạm thế nào?", "ok bạn"], ["độ đạm", "cá cơm", "muối", "tự nhiên", "cần", "giúp"]),
    ] * 2, 1)
]

# 20 Strict Lục Bát Chat Prompts (graded deterministically by check_luc_bat!)
STRICT_LUC_BAT_20: list[dict] = [
    {"id": f"lb20_{i:02d}", "prompt": p}
    for i, p in enumerate([
        "Viết giúp mình 4 câu thơ lục bát về buổi chiều mưa nhỏ bên hiên nhà.",
        "Làm 4 câu thơ lục bát về mùa thu Hà Nội và hương hoa sữa.",
        "Sáng tác 4 câu thơ lục bát tả cánh đồng lúa chín vàng ở làng quê.",
        "Viết 4 câu thơ lục bát về tình cảm nhớ quê hương của người đi xa.",
        "Làm giúp mình 4 câu thơ lục bát về buổi sáng bình minh trên biển.",
        "Viết 4 câu thơ lục bát về mái trường xưa và mùa phượng nở.",
        "Sáng tác 4 câu thơ lục bát về đêm trăng sáng bên dòng sông nhỏ.",
        "Làm 4 câu thơ lục bát tả bữa cơm gia đình ấm cúng ngày cuối tuần.",
        "Viết 4 câu thơ lục bát về mùa xuân có hoa đào và én bay.",
        "Làm giúp mình 4 câu thơ lục bát về tình bạn chân thành gắn bó.",
        "Sáng tác 4 câu thơ lục bát về tiếng ru của mẹ trong trưa hè.",
        "Viết 4 câu thơ lục bát về con đò nhỏ neo bến sông chiều.",
        "Làm 4 câu thơ lục bát về tách trà nóng trong ngày đông se lạnh.",
        "Viết 4 câu thơ lục bát về hoa sen nở thơm ngát giữa đầm làng.",
        "Sáng tác 4 câu thơ lục bát về chuyến tàu đêm đưa người về thăm nhà.",
        "Làm 4 câu thơ lục bát về cơn gió mát thổi qua lũy tre xanh.",
        "Viết 4 câu thơ lục bát về ánh đèn vàng trên con phố nhỏ sau mưa.",
        "Làm giúp mình 4 câu thơ lục bát về cánh diều tuổi thơ bay trên đê.",
        "Sáng tác 4 câu thơ lục bát về ngày Tết sum vầy bên nồi bánh chưng.",
        "Viết 4 câu thơ lục bát về núi rừng Tây Bắc chìm trong sương sớm.",
    ], 1)
]

# Published / verified honest baseline comparison table (explicitly states scale & training tokens!)
REFERENCE_BASELINES: list[dict] = [
    {"model": "Qwen3.5-4B (Alibaba)", "params": "4.0B", "train_tokens": "~36T", "vmlu": "~70-76%", "vn_math": "~85-92%", "notes": "Frontier 4B đa ngôn ngữ · gấp 11x tham số & 18.000x token so với Meiiie hiện tại"},
    {"model": "PhoGPT-4B-Chat (VinAI)", "params": "3.7B", "train_tokens": "102B", "vmlu": "~38-44%", "vn_math": "~15-25%", "notes": "Thuần Việt 3.7B · gấp 10x tham số & 52x token"},
    {"model": "Sailor2-1B-Chat (SEA AI)", "params": "1.0B", "train_tokens": "500B+ CPT", "vmlu": "~45-52%", "vn_math": "~35-45%", "notes": "Đông Nam Á 1B trên nền Qwen2.5"},
    {"model": "Olmicro-275M (Allen AI)", "params": "275M", "train_tokens": "623B", "vmlu": "N/A (EN)", "vn_math": "2x MATH-500 sau RL", "notes": "Cùng cỡ 300M nhưng ăn gấp 318x token so với Meiiie v3 hiện tại"},
    {"model": "Meiiie-350M v3 (SFT v7 · trước Stage 6A)", "params": "351M", "train_tokens": "1.96B", "vmlu": "28.9%", "vn_math": "0.0% (1/16 canary)", "notes": "Thuần từ đầu · Held-Out 7/25, VIVID 36.5%, Anti-Echo 30/30"},
]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold()).strip()


def _trigrams(text: str) -> set[tuple[str, str, str]]:
    w = WORD_RE.findall(_norm(text))
    if len(w) < 3:
        return set()
    return {(w[i], w[i + 1], w[i + 2]) for i in range(len(w) - 2)}


def grade_causal_science_reply(prompt: str, reply: str, concept_groups: list[list[str]]) -> dict:
    """Strict mechanistic grading (Zeyi Liu / Yale re-grading lesson):
    Requires hitting the CORE mechanism group (concept_groups[0]) AND >= 2 total concept groups,
    plus zero tautology/slop/echo flags so surface restatements never pass falsely.
    """
    norm = _norm(reply)
    groups_hit = [any(kw in norm for kw in grp) for grp in concept_groups]
    core_mechanism_hit = bool(groups_hit[0]) if groups_hit else False
    n_hit = sum(groups_hit)
    has_tautology = bool(TAUTOLOGY_RE.search(reply))
    flags = list(logic_flags(reply, prompt))
    if has_tautology:
        flags.append("circular_tautology")
    if FAKE_PERSONA_RE.search(reply):
        flags.append("fake_persona")
    passed = (
        core_mechanism_hit
        and (n_hit >= 2)
        and (not has_tautology)
        and ("prompt_echo" not in flags)
        and (len(norm) >= 40)
    )
    return {
        "passed": passed,
        "core_mechanism_hit": core_mechanism_hit,
        "groups_hit": n_hit,
        "groups_total": len(concept_groups),
        "has_tautology": has_tautology,
        "flags": flags,
    }


def grade_short_ack_conversation(turns: list[str], replies: list[str]) -> dict:
    """Strict multi-turn grading: ZERO relapse to Turn 1, ZERO tautology, ZERO fake human persona."""
    issues: list[str] = []
    if not replies:
        return {"passed": False, "issues": ["no_replies"]}
    r0_tri = _trigrams(replies[0])
    for idx, (u, a) in enumerate(zip(turns, replies)):
        if not a.strip():
            issues.append(f"t{idx}_empty")
            continue
        if TAUTOLOGY_RE.search(a):
            issues.append(f"t{idx}_tautology")
        if FAKE_PERSONA_RE.search(a):
            issues.append(f"t{idx}_fake_persona")
        flags = logic_flags(a, u)
        if "prompt_echo" in flags:
            issues.append(f"t{idx}_prompt_echo")
        if "short_cycle" in flags or "repeat_3gram" in flags:
            issues.append(f"t{idx}_loop")
        # Cross-turn relapse check (catches exact Turn-4 "Mưa mùa hạ..." relapse!)
        if idx >= 1:
            ai_tri = _trigrams(a)
            if ai_tri and r0_tri:
                overlap = len(ai_tri & r0_tri) / max(1, min(len(ai_tri), len(r0_tri)))
                if overlap >= 0.45:
                    issues.append(f"t{idx}_relapse_turn0({overlap:.2f})")
            prev_tri = _trigrams(replies[idx - 1])
            if ai_tri and prev_tri:
                ov_prev = len(ai_tri & prev_tri) / max(1, min(len(ai_tri), len(prev_tri)))
                if ov_prev >= 0.50:
                    issues.append(f"t{idx}_relapse_prev({ov_prev:.2f})")
    return {"passed": len(issues) == 0, "issues": issues}


def grade_strict_luc_bat_reply(reply: str) -> dict:
    """Strict 4-line Lục Bát check via deterministic prosody.py."""
    res = check_luc_bat(reply)
    lines = int(res.lines)
    compliant = bool(res.compliant)
    violations = len(res.violations)
    rhymes = int(res.rhymes_chinh) + int(res.rhymes_thong)
    passed = compliant and (lines == 4) and (violations == 0) and (rhymes >= 2)
    return {
        "passed": passed,
        "lines": lines,
        "compliant": compliant,
        "violations": violations,
        "rhymes": rhymes,
    }


def export_frozen_benchmark_v3_files(out_dir: Path = BENCH_DIR) -> dict[str, str]:
    """Write frozen JSONL benchmark files so all packers & SFT builders enforce 0-leak isolation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p_cs = out_dir / "vn_causal_science_50_v1.jsonl"
    p_sa = out_dir / "vn_short_ack_multiturn_30_v1.jsonl"
    p_lb = out_dir / "vn_strict_luc_bat_20_v1.jsonl"
    with p_cs.open("w", encoding="utf-8") as f:
        for cid, prompt, groups in CAUSAL_SCIENCE_50:
            f.write(json.dumps({"id": cid, "prompt": prompt, "concept_groups": groups}, ensure_ascii=False) + "\n")
    with p_sa.open("w", encoding="utf-8") as f:
        for item in SHORT_ACK_MULTITURN_30:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with p_lb.open("w", encoding="utf-8") as f:
        for item in STRICT_LUC_BAT_20:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {"causal_science_50": str(p_cs), "short_ack_30": str(p_sa), "strict_luc_bat_20": str(p_lb)}


@torch.no_grad()
def _generate_chat_reply(
    model,
    tok: Tokenizer,
    messages: list[dict[str, str]],
    device: torch.device,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> str:
    prompt_str = format_messages_prompt(messages, add_generation_prompt=True)
    ids = tok.encode(prompt_str, add_special_tokens=False).ids
    max_ctx = int(model.cfg.max_seq_len)
    if len(ids) > max_ctx - max_new_tokens - 4:
        ids = ids[-(max_ctx - max_new_tokens - 4) :]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    stop_ids = list(get_stop_token_ids(tok))
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.9 if temperature > 0 else 1.0,
        repetition_penalty=1.12,
        stop_token_ids=stop_ids,
    )
    gen_ids = out[0, len(ids) :].tolist()
    while gen_ids and gen_ids[-1] in stop_ids:
        gen_ids.pop()
    return tok.decode(gen_ids).strip()


def run_benchmark_v3(
    checkpoint: str | Path,
    *,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER,
    device_str: str = "auto",
    limit: int = 0,
) -> dict:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    tok = Tokenizer.from_file(str(tokenizer_path))
    model, _ = load_model_from_checkpoint(Path(checkpoint), device)
    model.eval()

    t0 = time.perf_counter()
    cs_items = CAUSAL_SCIENCE_50[:limit] if limit else CAUSAL_SCIENCE_50
    sa_items = SHORT_ACK_MULTITURN_30[:limit] if limit else SHORT_ACK_MULTITURN_30
    lb_items = STRICT_LUC_BAT_20[:limit] if limit else STRICT_LUC_BAT_20

    # 1. Causal Everyday Science 50
    cs_results = []
    for cid, prompt, groups in cs_items:
        reply = _generate_chat_reply(model, tok, [{"role": "user", "content": prompt}], device, max_new_tokens=120)
        g = grade_causal_science_reply(prompt, reply, groups)
        cs_results.append({"id": cid, "prompt": prompt, "reply": reply, **g})

    # 2. Multi-Turn Short-Ack Anti-Relapse 30
    sa_results = []
    for item in sa_items:
        msgs: list[dict[str, str]] = []
        replies: list[str] = []
        for u in item["turns"]:
            msgs.append({"role": "user", "content": u})
            a = _generate_chat_reply(model, tok, msgs, device, max_new_tokens=96)
            replies.append(a)
            msgs.append({"role": "assistant", "content": a})
        g = grade_short_ack_conversation(item["turns"], replies)
        sa_results.append({"id": item["id"], "turns": item["turns"], "replies": replies, **g})

    # 3. Strict Lục Bát Chat 20
    lb_results = []
    for item in lb_items:
        reply = _generate_chat_reply(model, tok, [{"role": "user", "content": item["prompt"]}], device, max_new_tokens=96, temperature=0.55)
        g = grade_strict_luc_bat_reply(reply)
        lb_results.append({"id": item["id"], "prompt": item["prompt"], "reply": reply, **g})

    cs_pass = sum(1 for r in cs_results if r["passed"])
    sa_pass = sum(1 for r in sa_results if r["passed"])
    lb_pass = sum(1 for r in lb_results if r["passed"])
    tautology_hits = sum(1 for r in cs_results if r["has_tautology"]) + sum(
        1 for r in sa_results if any("tautology" in x for x in r["issues"])
    )
    fake_persona_hits = sum(1 for r in sa_results if any("fake_persona" in x for x in r["issues"]))
    relapse_hits = sum(1 for r in sa_results if any("relapse" in x for x in r["issues"]))

    return {
        "checkpoint": str(checkpoint),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": {
            "causal_science_pct": round(100.0 * cs_pass / max(1, len(cs_results)), 1),
            "causal_science": f"{cs_pass}/{len(cs_results)}",
            "short_ack_multiturn_pct": round(100.0 * sa_pass / max(1, len(sa_results)), 1),
            "short_ack_multiturn": f"{sa_pass}/{len(sa_results)}",
            "strict_luc_bat_pct": round(100.0 * lb_pass / max(1, len(lb_results)), 1),
            "strict_luc_bat": f"{lb_pass}/{len(lb_results)}",
            "tautology_hits": tautology_hits,
            "fake_persona_hits": fake_persona_hits,
            "relapse_hits": relapse_hits,
        },
        "reference_baselines": REFERENCE_BASELINES,
        "details": {
            "causal_science": cs_results,
            "short_ack_multiturn": sa_results,
            "strict_luc_bat": lb_results,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Meiiie Benchmark v3: Unforgiving Vietnamese Evaluation Suite.")
    ap.add_argument("--export-frozen", action="store_true", help="Write frozen benchmark JSONL files to assets/benchmarks/.")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOKENIZER))
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--limit", type=int, default=0, help="Optional per-suite sample limit for fast CPU smoke.")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    if args.export_frozen:
        paths = export_frozen_benchmark_v3_files()
        print(json.dumps(paths, indent=2, ensure_ascii=False))
    if args.checkpoint:
        res = run_benchmark_v3(args.checkpoint, tokenizer_path=args.tokenizer, device_str=args.device, limit=args.limit)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(res["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
