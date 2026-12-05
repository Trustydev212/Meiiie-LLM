"""Build and verify the Vietnamese math/logic SFT curriculum on CPU.

Run from the project root with: py -u -m meiiie.build_math_logic_vn
Each named scene is one family, including all its numbers, names and follow-ups.
"""

from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
from unicodedata import normalize

from tokenizers import Tokenizer

from meiiie.build_sft_v6 import MAX_LEN, TOKENIZER
from meiiie.build_vn_multiturn_constraints import frozen_index
from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.verifiers_vn import verify_math_numeric


VERSION = "math_logic_vn_v1"
OUT = Path(__file__).resolve().parents[1] / "assets" / "astra_curriculum"
NAMES = "An Bình Chi Dung Giang Hà Hạnh Hiếu Hoa Khánh Lan Linh Mai Minh Ngân Phúc Sơn Tâm Thảo Trang Tú Vân Yến".split()

# The arithmetic scenes introduce the operands in reading order. The remaining
# scenes carry physical units, item names or comparison phrases as appropriate.
SCENES = {
    "add": [
        ("xe_buyt", "Trên xe buýt có {a} hành khách. Tới bến chợ, {b} người lên, không ai xuống. Lúc xe rời bến có bao nhiêu hành khách?", "Trên xe có {} hành khách."),
        ("ke_sach", "{name} đếm được {a} quyển sách ở ngăn trên và {b} quyển ở ngăn dưới. Cả hai ngăn có bao nhiêu quyển?", "Hai ngăn có {} quyển sách."),
        ("trung_ga", "Sáng nay nhà {name} nhặt được {a} quả trứng gà, chiều nhặt thêm {b} quả. Cả ngày nhà bạn nhặt được mấy quả?", "Cả ngày nhà {name} nhặt được {} quả trứng."),
    ],
    "sub": [
        ("banh_gio", "Quán của {name} hấp {a} chiếc bánh giò. Khách đã mua {b} chiếc. Trong nồi còn mấy chiếc?", "Trong nồi còn {} chiếc bánh giò."),
        ("but_muc", "Hộp bút của lớp có {a} chiếc bút mực. {name} lấy ra {b} chiếc để phát cho các bạn. Trong hộp còn mấy chiếc?", "Trong hộp còn {} chiếc bút mực."),
        ("chuyen_ma", "Bác {name} mang {a} bó mạ ra ruộng, cấy hết {b} bó trước giờ nghỉ. Bác còn bao nhiêu bó để cấy tiếp?", "Bác còn {} bó mạ."),
    ],
    "mul": [
        ("khay_che", "Quán đã xếp {a} khay chè, mỗi khay có {b} cốc. Có tất cả bao nhiêu cốc chè?", "Có tất cả {} cốc chè."),
        ("bao_ngo", "Nhà {name} chở về {a} bao ngô, mỗi bao nặng {b} kg. Chuyến này chở về bao nhiêu ki-lô-gam ngô?", "Chuyến này chở về {} kg ngô."),
        ("dan_nhan", "{name} có {a} tờ nhãn vở. Mỗi tờ bóc được {b} chiếc nhãn. Bạn bóc hết thì được bao nhiêu chiếc?", "{name} bóc được {} chiếc nhãn."),
    ],
    "div": [
        ("chia_cam", "{name} chia đều {a} quả cam vào {b} giỏ để đem biếu. Mỗi giỏ có mấy quả cam?", "Mỗi giỏ có {} quả cam."),
        ("chia_phan", "Trường chia đều {a} viên phấn cho {b} lớp. Mỗi lớp nhận bao nhiêu viên?", "Mỗi lớp nhận {} viên phấn."),
        ("ban_tiec", "Quán cần bày {a} chiếc bát lên {b} bàn, bàn nào cũng có số bát bằng nhau. Mỗi bàn cần mấy chiếc?", "Mỗi bàn cần {} chiếc bát."),
    ],
    "rem": [
        ("buoc_hoa", "{name} có {a} cành cúc, cứ {b} cành thì bó thành một bó. Bạn bó được nhiều nhất mấy bó và còn lẻ mấy cành?", "{name} bó được {} bó, còn lẻ {} cành."),
        ("xep_trung", "Có {a} quả trứng vịt, mỗi vỉ đựng vừa {b} quả. Xếp được mấy vỉ đầy và còn lại mấy quả?", "Xếp được {} vỉ đầy, còn lại {} quả."),
        ("goi_banh", "Mẻ bánh có {a} chiếc. Mỗi túi phải đủ {b} chiếc mới đem bán. Đóng được nhiều nhất bao nhiêu túi và dư mấy chiếc?", "Đóng được {} túi, dư {} chiếc bánh."),
    ],
    # Opening, single-step question, follow-up; the same facts also support
    # a one-turn question that requires both operations.
    "change": [
        ("xoi", "{name} mua {n} gói xôi, mỗi gói {p} nghìn đồng.", "{name} mua xôi hết bao nhiêu tiền?", "Nếu đưa cô bán xôi {cash} nghìn đồng thì {name} nhận lại bao nhiêu?"),
        ("ve_do", "Vé đò giá {p} nghìn đồng một vé. {name} mua {n} vé cho cả nhóm.", "Cả nhóm phải trả bao nhiêu tiền vé?", "{name} đưa bác lái đò {cash} nghìn đồng. Bác trả lại bao nhiêu?"),
        ("rau_thom", "Ở chợ, {name} chọn {n} bó rau thơm cùng giá {p} nghìn đồng một bó.", "{name} mua hết bao nhiêu tiền rau?", "Trả bằng {cash} nghìn đồng thì {name} còn được thối lại bao nhiêu?"),
        ("buu_thiep", "{name} chọn {n} tấm bưu thiếp, giá mỗi tấm là {p} nghìn đồng.", "Chỗ bưu thiếp ấy giá bao nhiêu?", "Nếu trả {cash} nghìn đồng cho chỗ bưu thiếp ấy thì tiền thừa là bao nhiêu?"),
    ],
    "share": [
        ("ro_man", "Nhà {name} hái được {total} kg mận, đã bán {sold} kg.", "Nhà bạn còn bao nhiêu ki-lô-gam mận?", "Số mận còn lại chia đều vào {groups} rổ thì mỗi rổ được bao nhiêu ki-lô-gam?", "kg mận", "rổ"),
        ("tui_banh", "Quầy của {name} có {total} chiếc bánh gai, khách vừa mua {sold} chiếc.", "Trên quầy còn mấy chiếc?", "Chia đều số bánh còn lại vào {groups} túi thì mỗi túi có mấy chiếc?", "chiếc bánh gai", "túi"),
        ("hom_giong", "Vườn ươm có {total} hom sắn. Bác {name} bán đi {sold} hom.", "Vườn còn mấy hom sắn?", "Bác chia đều chỗ hom còn lại cho {groups} hộ. Mỗi hộ nhận mấy hom?", "hom sắn", "hộ"),
        ("khay_oi", "{name} bày {total} quả ổi ra sạp, đến trưa đã bán được {sold} quả.", "Sạp còn mấy quả ổi?", "Nếu xếp đều chỗ ổi còn lại lên {groups} khay thì mỗi khay có mấy quả?", "quả ổi", "khay"),
    ],
    "square": [
        ("khan", "Chiếc khăn tay của {name} hình vuông, cạnh dài {a} cm.", "chiếc khăn", "cm", 16, 42),
        ("san", "Sân phơi nhà {name} là một hình vuông có cạnh {a} m.", "sân phơi", "m", 3, 25),
        ("giay", "{name} cắt một tờ giấy hình vuông có cạnh {a} cm.", "tờ giấy", "cm", 4, 48),
    ],
    "rect": [
        ("tham", "Tấm thảm hình chữ nhật nhà {name} dài {a} cm, rộng {b} cm.", "tấm thảm", "cm", 60, 200),
        ("luong", "Luống rau hình chữ nhật của {name} dài {a} m, rộng {b} m.", "luống rau", "m", 2, 18),
        ("bia", "Miếng bìa hình chữ nhật {name} đang cầm dài {a} cm và rộng {b} cm.", "miếng bìa", "cm", 5, 45),
    ],
    "triangle": [
        ("co", "{name} may một lá cờ hình tam giác", "lá cờ", "cm", 8, 48),
        ("ao", "Nhà {name} có một cái ao hình tam giác", "cái ao", "m", 4, 35),
        ("dat", "{name} đo một mảnh đất hình tam giác", "mảnh đất", "m", 8, 60),
    ],
    "schedule": [
        ("doc_sach", "Thư viện mở cửa lúc {start} và đóng cửa lúc {end}.", "Thư viện", "mở cửa", "đóng cửa"),
        ("xuong_moc", "Ca làm ở xưởng mộc bắt đầu lúc {start}, kết thúc lúc {end}.", "Ca làm", "bắt đầu", "kết thúc"),
        ("phien_cho", "Phiên chợ quê họp từ {start} đến {end}.", "Phiên chợ", "bắt đầu", "kết thúc"),
    ],
    "clock": [
        ("dong_ho_bep", "Đồng hồ treo trong bếp", "nấu cơm"),
        ("dong_ho_tay", "Đồng hồ đeo tay của {name}", "ra khỏi nhà"),
        ("dong_ho_ban", "Chiếc đồng hồ để bàn", "ngồi vào bàn học"),
    ],
    "discount": [
        ("cap", "chiếc cặp", "cửa hàng đồ dùng học tập"),
        ("ao_mua", "chiếc áo mưa", "sạp quần áo"),
        ("am_nuoc", "chiếc ấm", "cửa hàng đồ gia dụng"),
    ],
    "increase": [
        ("nam_rom", "Sáng qua trại nhà {name} thu được {base} kg nấm rơm.", "Sáng nay", "sáng qua", "thu được", "kg nấm rơm"),
        ("long_den", "Hôm qua xưởng của {name} làm được {base} chiếc đèn lồng.", "Hôm nay", "hôm qua", "làm được", "chiếc đèn lồng"),
        ("sua", "Hôm qua trại bò giao cho hợp tác xã {base} lít sữa.", "Hôm nay", "hôm qua", "giao được", "lít sữa"),
    ],
    "road": [
        ("de", "Đoạn đê từ nhà {name} đến bến đò dài {amount}.", "Đoạn đê dài"),
        ("duong_chay", "Đường chạy quanh hồ mà {name} vừa đo dài {amount}.", "Đường chạy dài"),
        ("duong_rung", "Lối mòn từ bìa rừng đến trạm gác dài {amount}.", "Lối mòn dài"),
    ],
    "length": [
        ("ruy_bang", "{name} mua một dải ruy băng dài {amount}.", "Dải ruy băng dài"),
        ("day_thung", "Cuộn dây thừng trên thuyền dài {amount}.", "Cuộn dây dài"),
        ("vai", "{name} đo được cây vải dài {amount}.", "Cây vải dài"),
    ],
    "mass": [
        ("gao", "Phần gạo {name} đem xay nặng {amount}.", "Phần gạo nặng"),
        ("dau", "Số đậu xanh đã đãi vỏ cân được {amount}.", "Chỗ đậu nặng"),
        ("khoai", "{name} cân chỗ khoai vừa dỡ được {amount}.", "Chỗ khoai nặng"),
    ],
    "duration": [
        ("u_bot", "Mẻ bột cần ủ trong {amount}.", "Mẻ bột cần ủ"),
        ("di_tau", "{name} ngồi tàu hết {amount}.", "Thời gian đi tàu là"),
        ("hong_kho", "Mẻ chuối được hong trong {amount}.", "Thời gian hong là"),
    ],
    "volume": [
        ("nuoc_che", "Ấm lớn ở quán có {amount} nước chè.", "Lượng nước chè trong ấm là"),
        ("nuoc_dua", "{name} rót được {amount} nước dừa vào bình.", "Lượng nước dừa trong bình là"),
        ("sua_dau", "Mẻ sữa đậu mới nấu được {amount}.", "Mẻ sữa đậu được"),
    ],
    "yes_no": [
        ("ghe", "Có {a} chiếc ghế cho {b} bạn, mỗi bạn ngồi riêng một ghế. Có đủ ghế cho cả nhóm không?"),
        ("phieu", "{name} cầm {a} phiếu ăn cho cả đoàn. Đoàn có {b} người, mỗi người cần một phiếu. Vậy có đủ phiếu không?"),
        ("vo_boc", "{name} có {a} tờ bìa bọc vở. Mỗi quyển cần một tờ. Bạn có bọc đủ {b} quyển không?"),
    ],
    "digits": [
        ("gach", "Một hàng lát hết {a} viên gạch. Lát {b} hàng như thế cần mấy viên?", "mul"),
        ("tui_bi", "{name} chia đều {a} viên bi vào {b} túi. Mỗi túi được mấy viên?", "div"),
        ("to_lich", "Mỗi tờ lịch tranh in {a} bức vẽ. Với {b} tờ như vậy, có bao nhiêu bức vẽ?", "mul"),
        ("ve_xem", "Rạp còn {a} vé. {name} lấy {b} vé cho cả nhà. Rạp còn mấy vé?", "sub"),
        ("dem_thia", "Ngăn kéo có {a} chiếc thìa. {name} vừa rửa xong {b} chiếc nữa và cất vào ngăn đó. Trong ngăn có mấy chiếc thìa?", "add"),
    ],
    "list": [
        ("ro_qua", "Trên sạp, các loại quả xếp theo thứ tự sau", "loại quả", "fruit"),
        ("mon_trua", "Thực đơn trưa nay ghi lần lượt các món sau", "món", "food"),
        ("dia_qua", "Trên mâm, {name} bày các loại quả theo thứ tự sau", "loại quả", "fruit"),
        ("mon_chay", "Quán chay ghi các món theo thứ tự sau", "món", "vegetarian"),
    ],
    # Stronger/weaker phrases let the two clauses use either direction.
    "height": [
        ("do_chieu_cao", "Ba bạn vừa đo chiều cao.", "cao hơn", "thấp hơn", "cao nhất", "thấp nhất", "thấp", "cao"),
        ("cay_oi", "Mỗi bạn trồng một cây ổi.", "cao hơn cây của", "thấp hơn cây của", "cao nhất", "thấp nhất", "thấp", "cao"),
        ("chong_vo", "Mỗi bạn xếp vở thành một chồng.", "cao hơn chồng vở của", "thấp hơn chồng vở của", "cao nhất", "thấp nhất", "thấp", "cao"),
    ],
    "quantity": [
        ("nhat_hat", "Ba bạn nhặt hạt dẻ.", "nhặt được nhiều hạt hơn", "nhặt được ít hạt hơn", "nhặt được nhiều hạt nhất", "nhặt được ít hạt nhất", "người nhặt ít hạt nhất", "người nhặt nhiều hạt nhất"),
        ("gap_hac", "Ba bạn cùng gấp hạc giấy.", "gấp được nhiều hạc hơn", "gấp được ít hạc hơn", "gấp được nhiều hạc nhất", "gấp được ít hạc nhất", "người gấp ít hạc nhất", "người gấp nhiều hạc nhất"),
        ("hai_sim", "Ba bạn lên đồi hái sim.", "hái được nhiều sim hơn", "hái được ít sim hơn", "hái được nhiều sim nhất", "hái được ít sim nhất", "người hái ít sim nhất", "người hái nhiều sim nhất"),
    ],
    "arrival": [
        ("san_bong", "Ba bạn hẹn nhau ở sân bóng.", "tới sân sớm hơn", "tới sân muộn hơn", "tới sân sớm nhất", "tới sân muộn nhất", "người tới sân muộn nhất", "người tới sân sớm nhất"),
        ("nop_bai", "Ba bạn nộp bài vẽ trong cùng một buổi.", "nộp bài sớm hơn", "nộp bài muộn hơn", "nộp bài sớm nhất", "nộp bài muộn nhất", "người nộp muộn nhất", "người nộp sớm nhất"),
        ("qua_cau", "Ba bạn lần lượt qua cầu.", "qua cầu trước", "qua cầu sau", "qua cầu sớm nhất", "qua cầu muộn nhất", "người qua cầu sau cùng", "người qua cầu đầu tiên"),
    ],
}


def numbers(text):
    # ASCII digits only: the exponent in cm² is part of the unit.
    return tuple(map(int, re.findall(r"[0-9]+", text)))


def numeric(question, answer, *expected, working=""):
    """Check the concluding quantities separately from the calculation."""
    assert numbers(answer) == expected, (question, answer, expected)
    return question, f"{working} {answer}" if working else answer


def arithmetic_case(kind, rng):
    a, b = rng.randint(12, 32), rng.randint(2, 11)
    if kind == "add":
        value = a + b
        assert value - b == a
    elif kind == "sub":
        value = a - b
        assert value + b == a
    elif kind == "mul":
        a = rng.randint(2, 14)
        value = a * b
        assert divmod(value, b) == (a, 0)
    elif kind in ("div", "rem"):
        quotient = rng.randint(2, 18)
        remainder = rng.randrange(1, b) if kind == "rem" else 0
        a = b * quotient + remainder
        value, leftover = divmod(a, b)
        assert (value, leftover) == (quotient, remainder)
        if kind == "rem":
            return a, b, (value, leftover)
    else:
        raise ValueError(kind)
    return a, b, (value,)


def product_work(a, b):
    """Expand a multi-digit factor by place value before adding the partial products."""
    digits = str(b)
    parts = [int(d) * 10 ** (len(digits) - i - 1) for i, d in enumerate(digits) if d != "0"]
    expr = f"{a} × {b}"
    if len(parts) > 1:
        terms = [str(a) if part == 1 else f"{a} × {part}" for part in parts]
        expr += " = " + " + ".join(terms) + " = " + " + ".join(str(a * part) for part in parts)
    return f"{expr} = {a * b}"


def arithmetic(kind, scene, rng, index):
    key, opening, reply = scene
    name = rng.choice(NAMES)
    a, b, values = arithmetic_case(kind, rng)
    question = opening.format(a=a, b=b, name=name)
    assert numbers(question) == (a, b)
    answer = reply.format(*values, name=name)
    lead = {
        "xe_buyt": "Tính cả những người vừa lên xe", "ke_sach": "Gộp sách ở hai ngăn",
        "trung_ga": "Cộng số trứng nhặt được hai buổi", "banh_gio": "Trừ số bánh khách đã mua",
        "but_muc": "Trừ số bút đã lấy ra", "chuyen_ma": "Trừ số bó mạ đã cấy",
        "khay_che": "Lấy số khay nhân với số cốc mỗi khay",
        "bao_ngo": "Lấy số bao nhân với số ki-lô-gam mỗi bao",
        "dan_nhan": "Lấy số tờ nhân với số nhãn trên mỗi tờ",
        "chia_cam": f"Chia đều số cam cho {b} giỏ", "chia_phan": f"Chia đều số phấn cho {b} lớp",
        "ban_tiec": f"Chia đều số bát cho {b} bàn",
    }
    if kind == "rem":
        q, r = values
        group, unit = {"buoc_hoa": ("bó hoa", "cành"), "xep_trung": ("vỉ đầy", "quả"),
                       "goi_banh": ("túi đầy", "chiếc bánh")}[key]
        working = f"{q} {group} cần {q} × {b} = {q * b} {unit}, còn {a} − {q * b} = {r} {unit}."
    else:
        symbol = {"add": "+", "sub": "−", "mul": "×", "div": "/"}[kind]
        expr = product_work(a, b) if kind == "mul" else f"{a} {symbol} {b} = {values[0]}"
        working = f"{lead[key]}: {expr}."
    return [numeric(question, answer, *values, working=working)]


def multistep(kind, scene, rng, index):
    name = rng.choice(NAMES)
    if kind == "change":
        _, setup, first, second = scene
        n, p = rng.randint(2, 9), rng.randint(3, 18)
        subtotal = n * p
        cash = rng.choice([bill for bill in (20, 50, 100, 200, 500) if bill > subtotal])
        result = cash - subtotal
        assert divmod(cash - result, n) == (p, 0)
        opening = setup.format(n=n, p=p, name=name)
        follow = second.format(cash=cash, name=name)
        assert sorted(numbers(opening)) == sorted((n, p)) and numbers(follow) == (cash,)
        reply = f"{name} được trả lại {result} nghìn đồng."
        item = {"xoi": "gói xôi", "ve_do": "vé", "rau_thom": "bó rau", "buu_thiep": "tấm bưu thiếp"}[scene[0]]
        calc = f"Tiền mua {n} {item} là {n} × {p} = {subtotal} nghìn đồng."
        intermediate = f"Tổng tiền là {subtotal} nghìn đồng."
        next_calc = f"Lấy số tiền đã đưa trừ tiền mua: {cash} − {subtotal} = {result} nghìn đồng."
    else:
        _, setup, first, second, unit, container = scene
        groups, portion, sold = rng.randint(2, 12), rng.randint(2, 15), rng.randint(3, 47)
        total = sold + groups * portion
        subtotal = total - sold
        result, remainder = divmod(subtotal, groups)
        assert remainder == 0 and result == portion
        opening = setup.format(total=total, sold=sold, name=name)
        follow = second.format(groups=groups)
        assert numbers(opening) == (total, sold) and numbers(follow) == (groups,)
        reply = f"Mỗi {container} được {result} {unit}."
        calc = f"Trừ số đã bán: {total} − {sold} = {subtotal}."
        intermediate = f"Còn lại {subtotal} {unit}."
        next_calc = f"Chia đều cho {groups} {container}: {subtotal} / {groups} = {result}."
    if index % 3 == 0:
        return [numeric(f"{opening} {first.format(name=name)}", intermediate, subtotal, working=calc),
                numeric(follow, reply, result, working=next_calc)]
    return [numeric(f"{opening} {follow}", reply, result, working=f"{calc} {next_calc}")]


def geometry(kind, scene, rng, index):
    _, setup, obj, unit, low, high = scene
    lengths = [n for n in range(low, high + 1) if not (kind == "square" and unit == "cm" and n == 7)]
    a = rng.choice(lengths)
    b = a if kind == "square" else rng.randint(low - 1, a - 1)
    opening = setup.format(name=rng.choice(NAMES), a=a, b=b)
    if kind == "triangle":
        if index % 2:
            c = rng.randint(a - b + 1, a + b - 1)
            opening += f" có ba cạnh dài {a} {unit}, {b} {unit} và {c} {unit}."
            result = a + b + c
            metric = "Chu vi"
            working = f"Cộng độ dài ba cạnh: {a} + {b} + {c} = {a + b} + {c} = {result} {unit}."
            assert numbers(opening) == (a, b, c) and a + b > c > a - b
            assert result - c == a + b
        else:
            a = 2 * rng.randint((low + 1) // 2, high // 2)
            opening += f" có đáy dài {a} {unit}, chiều cao ứng với đáy đó là {b} {unit}."
            result = a * b // 2
            metric = "Diện tích"
            assert numbers(opening) == (a, b) and 2 * result == a * b
            unit += "²"
            working = f"Lấy đáy nhân với chiều cao rồi chia đôi: {a} × {b} / 2 = {a * b} / 2 = {result} {unit}."
        question = f"{opening} {metric} {obj} là bao nhiêu?"
        return [numeric(question, f"{metric} {obj} là {result} {unit}.", result, working=working)]
    assert numbers(opening) == ((a,) if kind == "square" else (a, b))
    perimeter, area = 2 * (a + b), a * b
    assert perimeter == sum((a, b, a, b)) and divmod(area, a) == (b, 0)
    tasks = [("Chu vi", perimeter, unit), ("Diện tích", area, unit + "²")]
    if index % 2:
        tasks.reverse()
    turns = []
    for i, (metric, value, target) in enumerate(tasks):
        if i == 0:
            question = f"{opening} {metric} {obj} bằng bao nhiêu?"
        else:
            question = f"Còn {metric.lower()} {obj} thì bằng bao nhiêu?"
        if metric == "Chu vi":
            if kind == "square":
                working = f"Bốn cạnh bằng nhau nên chu vi là {a} × 4 = {value} {target}."
            else:
                working = f"Nửa chu vi là {a} + {b} = {a + b} {unit}, gấp đôi lên được 2 × {a + b} = {value} {target}."
        else:
            lead = "Lấy cạnh nhân với chính nó" if kind == "square" else "Lấy chiều dài nhân với chiều rộng"
            working = f"{lead}: {product_work(a, b)} {target}."
        turns.append(numeric(question, f"{metric} {obj} bằng {value} {target}.", value, working=working))
    return turns if index % 3 == 0 else turns[:1]


def clock_text(minutes):
    assert 0 <= minutes < 24 * 60
    hour, minute = divmod(minutes, 60)
    return f"{hour} giờ {minute:02} phút" if minute else f"{hour} giờ"


def shift_clock(origin, delta):
    hours, minutes = divmod(abs(delta), 60)
    sign, verb = (1, "tiến") if delta > 0 else (-1, "lùi")
    target = clock_text(origin + delta)
    if hours:
        middle = clock_text(origin + sign * hours * 60)
        line = f"Từ {clock_text(origin)} {verb} {hours} giờ là {middle}"
        if minutes:
            line += f", {verb} thêm {minutes} phút là {target}"
        return line + "."
    boundary = (-sign * origin) % 60
    if 0 < boundary < minutes:
        middle = clock_text(origin + sign * boundary)
        return (f"Từ {clock_text(origin)} {verb} {boundary} phút là {middle}, "
                f"{verb} thêm {minutes - boundary} phút là {target}.")
    return f"Từ {clock_text(origin)} {verb} {minutes} phút là {target}."


def time_task(kind, scene, rng, index):
    start = 60 * rng.randint(6, 16) + rng.randint(0, 59)
    if kind == "schedule":
        start -= start % 5
    stamp = datetime(2000, 1, 1) + timedelta(minutes=start)
    if kind == "schedule":
        _, setup, subject, opens, closes = scene
        duration = 5 * rng.randint(7, 46)
        end = start + duration
        later = stamp + timedelta(minutes=duration)
        assert (later.hour, later.minute) == divmod(end, 60)
        hour, minute = divmod(duration, 60)
        span = (f"{hour} giờ " if hour else "") + (f"{minute} phút" if minute else "")
        span = span.strip()
        if index % 3 == 0:
            facts = setup.format(start=clock_text(start), end=clock_text(end))
            question = f"{facts} Từ lúc {opens} đến lúc {closes} là bao nhiêu phút?"
            if hour:
                middle = clock_text(start + 60 * hour)
                calc = f"Từ {clock_text(start)} đến {middle} là {hour} giờ, tức {hour * 60} phút"
                if minute:
                    calc += f", rồi thêm {minute} phút nữa đến {clock_text(end)}"
            elif start // 60 == end // 60:
                calc = f"Hai mốc cùng giờ nên chỉ cần lấy {end % 60} − {start % 60} = {duration} phút"
            else:
                gap = 60 - start % 60
                calc = f"Từ {clock_text(start)} đến {clock_text(start + gap)} là {gap} phút"
                if end % 60:
                    calc += f", rồi thêm {end % 60} phút nữa đến {clock_text(end)}"
            return [numeric(question, f"Tổng cộng {duration} phút.", int((later - stamp).total_seconds()) // 60,
                            working=calc + ".")]
        if index % 3 == 1:
            question = f"{subject} {opens} lúc {clock_text(start)} và {closes} sau đó {span}. Vậy mấy giờ thì {closes}?"
            expected = later
            value = end
            verb = closes
            working = shift_clock(start, duration)
        else:
            question = f"{subject} {closes} lúc {clock_text(end)}, đúng {span} sau lúc {opens}. Vậy mấy giờ thì {opens}?"
            expected = later - timedelta(hours=hour, minutes=minute)
            value = start
            verb = opens
            working = shift_clock(end, -duration)
        reply = f"{subject} {verb} lúc {clock_text(value)}."
    else:
        _, label, event = scene
        name = rng.choice(NAMES)
        offset = rng.randint(2, 24)
        fast = index % 2 == 0
        shown = start + offset if fast else start - offset
        direction = "nhanh" if fast else "chậm"
        question = f"{label.format(name=name)} đang chỉ {clock_text(shown)}, {direction} hơn giờ đúng {offset} phút. Bây giờ là mấy giờ?"
        expected = datetime(2000, 1, 1) + timedelta(minutes=shown)
        expected += timedelta(minutes=-offset if fast else offset)
        value = start
        reply = f"Bây giờ là {clock_text(value)}."
        working = shift_clock(shown, value - shown)
    expected_digits = (expected.hour, expected.minute) if expected.minute else (expected.hour,)
    turns = [numeric(question, reply, *expected_digits, working=working)]
    if kind == "clock" and index % 3 == 0:
        extra = rng.randint(8, 55)
        when = expected + timedelta(minutes=extra)
        digits = (when.hour, when.minute) if when.minute else (when.hour,)
        turns.append(numeric(f"{extra} phút nữa {name} mới {event}. Khi ấy là mấy giờ?",
                             f"Khi ấy là {clock_text(value + extra)}.", *digits,
                             working=shift_clock(value, extra)))
    return turns


def percentage(kind, scene, rng, index):
    rate = (10, 20, 25, 50)[index % 4]
    base = 20 * rng.randint(3, 25)
    delta = base * rate // 100
    assert 100 * delta == base * rate
    if kind == "discount":
        _, item, shop = scene
        opening = f"Ở {shop}, {item} có giá {base} nghìn đồng và đang được giảm {rate}%."
        first = f"Mua {item} này thì được bớt bao nhiêu tiền?"
        last = f"Sau khi giảm giá, {item} còn bao nhiêu tiền?"
        result = base - delta
        unit = "nghìn đồng"
        short = f"Được bớt {delta} {unit}."
        answer = f"Giá sau khi giảm là {result} {unit}."
        assert result * 100 == base * (100 - rate)
    else:
        _, setup, now, before, action, unit = scene
        opening = setup.format(name=rng.choice(NAMES), base=base)
        opening += f" {now} {action} nhiều hơn {before} {rate}%."
        first = f"Phần tăng thêm so với {before} là bao nhiêu?"
        last = f"Vậy {now.lower()} {action} bao nhiêu {unit}?"
        result = base + delta
        short = f"Tăng thêm {delta} {unit}."
        answer = f"{now} {action} {result} {unit}."
        assert result * 100 == base * (100 + rate)
    assert numbers(opening) == (base, rate)
    change = "Tiền được giảm" if kind == "discount" else "Phần tăng thêm"
    calc = f"{change} bằng {rate}% của {base} {unit}, tức {base} × {rate} / 100 = {delta} {unit}."
    if kind == "discount":
        next_calc = f"Trừ tiền được giảm khỏi giá ban đầu: {base} − {delta} = {result} {unit}."
    else:
        next_calc = f"Cộng thêm vào số {before} {action}: {base} + {delta} = {result} {unit}."
    if index % 3 == 0:
        return [numeric(f"{opening} {first}", short, delta, working=calc),
                numeric(last, answer, result, working=next_calc)]
    if index % 3 == 1:
        return [numeric(f"{opening} {first}", short, delta, working=calc)]
    return [numeric(f"{opening} {last}", answer, result, working=f"{calc} {next_calc}")]


UNITS = {
    "road": ("km", "m", 1000, 18),
    "length": ("m", "cm", 100, 20),
    "mass": ("kg", "g", 1000, 15),
    "duration": ("giờ", "phút", 60, 6),
    "volume": ("lít", "ml", 1000, 5),
}
UNIT_NAMES = {"km": "ki-lô-mét", "m": "mét", "cm": "xăng-ti-mét", "kg": "ki-lô-gam",
              "g": "gam", "lít": "lít", "ml": "mi-li-lít", "giờ": "giờ", "phút": "phút"}


def conversion(kind, scene, rng, index):
    _, setup, reply = scene
    big, small, factor, maximum = UNITS[kind]
    whole = rng.randint(1, maximum)
    tail = 0 if index % 4 < 2 else rng.randrange(1, factor)
    compound = f"{whole} {big}" + (f" {tail} {small}" if tail else "")
    total = whole * factor + tail
    direct = index % 2 == 0
    given = compound if direct else f"{total} {small}"
    opening = setup.format(amount=given, name=rng.choice(NAMES))
    quotient, remainder = divmod(total, factor)
    assert numbers(opening) == numbers(given) and (quotient, remainder) == (whole, tail)
    if direct:
        question = f"{opening} Đổi ra {UNIT_NAMES[small]} thì được bao nhiêu?"
        expr = f"{whole} × {factor}"
        if tail:
            expr += f" + {tail}"
        working = f"Một {UNIT_NAMES[big]} bằng {factor} {small}, nên {expr} = {total} {small}."
        return [numeric(question, f"{reply} {total} {small}.", total, working=working)]
    if tail:
        target = f"mấy {UNIT_NAMES[big]} và lẻ bao nhiêu {UNIT_NAMES[small]}"
        expected = (quotient, remainder)
        calc = f"{total} chia cho {factor} được {quotient}, dư {remainder}"
    else:
        target = f"bao nhiêu {UNIT_NAMES[big]}"
        expected = (quotient,)
        calc = f"{total} / {factor} = {quotient}"
    working = f"Cứ {factor} {small} được một {UNIT_NAMES[big]}, nên {calc}."
    return [numeric(f"{opening} Như vậy là {target}?", f"{reply} {compound}.", *expected, working=working)]


ITEMS = {
    "fruit": "bưởi,cam,chuối,dừa,dứa,đào,lê,mận,mít,na,nhãn,ổi,quýt,vải,xoài".split(","),
    "food": "bánh cuốn,bún bò,bún riêu,cá kho,canh bí,cơm gà,cơm tấm,gà luộc,gỏi cuốn,mì Quảng,thịt kho,xôi đậu".split(","),
    "vegetarian": "canh nấm,đậu kho,đậu rán,gỏi ngó sen,khổ qua xào,mướp luộc,nấm hấp,rau muống xào,súp bí,xôi gấc".split(","),
}


def strict_format(kind, scene, rng, index):
    name = rng.choice(NAMES)
    if kind == "yes_no":
        _, setup = scene
        b = rng.randint(5, 40)
        diff = rng.randint(1, 4)
        a = b - diff if index % 2 else b + (0 if index % 4 == 0 else diff)
        opening = setup.format(name=name, a=a, b=b)
        available, needed = numbers(opening)
        answer = "Có" if a >= b else "Không"
        assert answer.split() == [answer] and answer == ("Không" if needed > available else "Có")
        return [(opening + " Chọn đúng 1 từ để trả lời: Có hoặc Không.", answer)]
    if kind == "digits":
        _, setup, operation = scene
        a, b, (value,) = arithmetic_case(operation, rng)
        opening = setup.format(name=name, a=a, b=b)
        answer = str(value)
        assert numbers(opening) == (a, b) and re.fullmatch(r"[0-9]+", answer)
        return [numeric(opening + " Chỉ viết đúng 1 số.", answer, value)]
    _, setup, unit, pool = scene
    count = rng.randint(2, 5)
    options = rng.sample(ITEMS[pool], count + rng.randint(1, 3))
    first = index % 2 == 0
    end = "đầu tiên" if first else "cuối cùng"
    question = f"{setup.format(name=name)}: {', '.join(options)}. Liệt kê đúng {count} {unit} {end} theo thứ tự trên, ngăn cách bằng dấu phẩy."
    answer = ", ".join(options[:count] if first else options[-count:])
    listed = question.split(": ")[1].split(".")[0].split(", ")
    parts = answer.split(", ")
    assert numbers(question) == (count,) and len(parts) == len(set(parts)) == count
    expected_items = listed[:count] if first else listed[len(listed) - count:]
    assert parts == expected_items and answer.count(",") == count - 1
    expected_words = [word for item in expected_items for word in item.split()]
    assert re.findall(r"[^\W\d_]+", answer) == expected_words
    return [(question, answer)]


def ordering(kind, scene, rng, index):
    key, setup, more, less, most, least, low_label, high_label = scene
    owner = {"cay_oi": "Cây của ", "chong_vo": "Chồng vở của "}.get(key, "")
    low, mid, high = rng.sample(NAMES, 3)
    facts = []
    for weaker, stronger in ((low, mid), (mid, high)):
        if rng.randrange(2):
            facts.append(f"{owner}{stronger} {more} {weaker}.")
        else:
            facts.append(f"{owner}{weaker} {less} {stronger}.")
    rng.shuffle(facts)
    # Recover both directed edges from the printed clauses, including reversed
    # comparatives. The middle name occurs on both sides of a directed edge.
    names = re.compile(r"\b(?:" + "|".join((low, mid, high)) + r")\b")
    edges = []
    for fact in facts:
        left, right = names.findall(fact)
        edges.append((right, left) if f" {more} " in fact else (left, right))
    weaker_names, stronger_names = map(set, zip(*edges))
    assert weaker_names - stronger_names == {low} and stronger_names - weaker_names == {high}
    assert weaker_names & stronger_names == {mid}
    facts = " ".join([setup, *facts])
    who = f"{owner}bạn nào" if owner else "Bạn nào"
    ask_high = index % 2 == 0
    extreme, word = (high, most) if ask_high else (low, least)
    query = f"{who} {word}?"
    answer = f"{owner}{extreme} {word}."
    assert names.findall(answer) == [extreme]
    metric = {"cay_oi": "theo chiều cao của cây", "chong_vo": "theo chiều cao của chồng vở"}.get(key)
    descending = bool(rng.randrange(2))
    direction = f"từ {high_label} đến {low_label}" if descending else f"từ {low_label} đến {high_label}"
    order_q = f"Xếp tên ba bạn {metric}, {direction}." if metric else f"Xếp tên ba bạn {direction}."
    ranking = (high, mid, low) if descending else (low, mid, high)
    ordered = ", ".join(ranking) + "."
    printed = names.findall(ordered)
    if descending:
        printed.reverse()
    assert set(zip(printed, printed[1:])) == set(edges)
    if ask_high:
        deduction = f"{owner}{high} {more} {mid}, mà {owner.lower()}{mid} lại {more} {low}."
    else:
        deduction = f"{owner}{low} {less} {mid}, mà {owner.lower()}{mid} lại {less} {high}."
    answer = f"{deduction} {answer}"
    ordered = f"{owner}{mid} {more} {low} nhưng {less} {high}, nên đứng giữa. {ordered}"
    if index % 3 == 0:
        return [(f"{facts} {query}", answer), (order_q, ordered)]
    return [(f"{facts} {order_q}", ordered)] if index % 3 == 1 else [(f"{facts} {query}", answer)]


CATEGORIES = {
    "so_hoc": (arithmetic, ("add", "sub", "mul", "div", "rem")),
    "hai_phep_tinh": (multistep, ("change", "share")),
    "hinh_hoc": (geometry, ("square", "rect", "triangle")),
    "thoi_gian": (time_task, ("schedule", "clock")),
    "phan_tram": (percentage, ("discount", "increase")),
    "doi_don_vi": (conversion, tuple(UNITS)),
    "dung_dinh_dang": (strict_format, ("yes_no", "digits", "list")),
    "suy_luan": (ordering, ("height", "quantity", "arrival")),
}
PER_CATEGORY = {"train": 200, "eval": 15}
FILES = {"train": f"{VERSION}.jsonl", "eval": f"eval_{VERSION}.jsonl"}


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def prompt_key(text):
    return " ".join(normalize("NFC", text).casefold().split())


def generate(hit=None):
    if hit is None:
        hit, _ = frozen_index()
    rows = {split: [] for split in FILES}
    seen = {split: set() for split in FILES}
    for category, (make, kinds) in CATEGORIES.items():
        for k, kind in enumerate(kinds):
            prefix = f"{VERSION}/{category}/{kind}"
            # Hold out a whole story for each skill before instantiating any
            # numbers. Taking the lowest SHA-256 is independent of table order.
            families = sorted(SCENES[kind], key=lambda s: digest(f"{prefix}/{s[0]}"))
            for split, scenes in (("eval", families[:1]), ("train", families[1:])):
                each, extra = divmod(PER_CATEGORY[split], len(kinds))
                for slot in range(each + (k < extra)):
                    scene = scenes[slot % len(scenes)]
                    index = slot // len(scenes)
                    family = f"{prefix}/{scene[0]}"
                    rng = random.Random(f"{family}/{index}")
                    for _ in range(1000):
                        turns = make(kind, scene, rng, index)
                        key = prompt_key(turns[0][0])
                        texts = [text for turn in turns for text in turn]
                        if key not in seen[split] and not any(hit(t) for t in [*texts, " ".join(texts)]):
                            break
                    else:
                        raise ValueError(f"Exhausted unique openings in {family} at {index}")
                    seen[split].add(key)
                    messages = []
                    for question, answer in turns:
                        messages.extend(({"role": "user", "content": question},
                                         {"role": "assistant", "content": answer}))
                    rows[split].append({"domain_tag": "<|hoithoai|>", "family_id": family,
                                        "source": f"{VERSION}/{category}", "messages": messages})
    for split, batch in rows.items():
        random.Random(f"{VERSION}/{split}").shuffle(batch)
    return rows


def verify(rows, hit, frozen_counts):
    """Audit the final row representation, including all turns in both splits."""
    assert len(frozen_counts) == 7 and frozen_counts["IDENTITY_EVAL_PROMPTS"] == 8
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    families = {}
    prompts = {}
    stats = {}
    slop = leaks = 0
    for split, batch in rows.items():
        families[split] = {r["family_id"] for r in batch}
        prompts[split] = set()
        categories = Counter()
        turns = Counter()
        openings = set()
        max_tokens = 0
        dropped = 0
        for row in batch:
            messages = row["messages"]
            assert row["domain_tag"] == "<|hoithoai|>"
            assert [m["role"] for m in messages] in (["user", "assistant"], ["user", "assistant"] * 2)
            assert row["family_id"].startswith(row["source"] + "/")
            categories[row["source"].split("/")[-1]] += 1
            turns[len(messages) // 2] += 1
            openings.add(prompt_key(messages[0]["content"]))
            texts = [m["content"] for m in messages]
            encoded = encode_multiturn_sft(tokenizer, messages, max_len=MAX_LEN, domain_tag=row["domain_tag"],
                                           require_complete_end=True)
            if encoded is None:
                dropped += 1
            else:
                max_tokens = max(max_tokens, len(encoded[0]))
            for question, answer in zip(texts[::2], texts[1::2]):
                concise = answer.rsplit(". ", 1)[-1]
                assert verify_math_numeric(question, concise, answer, row["family_id"]), (question, answer)
                assert verify_math_numeric(question, answer, concise, row["family_id"]), (question, answer)
            for message in messages:
                content = message["content"]
                assert content and content == content.strip() and normalize("NFC", content) == content
                assert not re.search(r"[#\x24\x60\\\n*_<>]", content), content
                if message["role"] == "user":
                    prompts[split].add(prompt_key(content))
                else:
                    slop += vietnamese_ai_slop_hits(content)
            for text in [*texts, " ".join(texts)]:
                leaks += bool(hit(text))
        assert dropped == 0, (split, dropped)
        assert categories == {category: PER_CATEGORY[split] for category in CATEGORIES}
        assert len(openings) == len(batch) and turns[1] and turns[2]
        stats[split] = {"rows": len(batch), "families": len(families[split]),
                        "single_turn": turns[1], "two_turn": turns[2],
                        "verified_answers": turns[1] + 2 * turns[2],
                        "dropped_at_max_len": dropped, "longest_row_tokens": max_tokens,
                        "by_category": dict(sorted(categories.items()))}
    common_families = families["train"] & families["eval"]
    common_prompts = prompts["train"] & prompts["eval"]
    assert not common_families and not common_prompts, (common_families, common_prompts)
    assert leaks == slop == 0, (leaks, slop)
    return {"version": VERSION, **stats, "max_len": MAX_LEN, "frozen_benchmarks": frozen_counts,
            "frozen_prompts_checked": sum(frozen_counts.values()),
            "frozen_prompt_overlaps": leaks, "assistant_ai_slop_hits": slop,
            "train_eval_shared_families": len(common_families),
            "train_eval_shared_user_turns": len(common_prompts)}


def build():
    if not __debug__:
        raise RuntimeError("Run without -O so every curriculum verifier is enabled.")
    hit, frozen_counts = frozen_index()
    rows = generate(hit)
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as staging:
        stage = Path(staging)
        stored = {}
        hashes = {}
        for split, filename in FILES.items():
            path = stage / filename
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows[split]:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stored[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert stored[split] == rows[split]
            hashes[filename] = sha256(path.read_bytes()).hexdigest()
        manifest = verify(stored, hit, frozen_counts)
        manifest["sha256"] = hashes
        report = json.dumps(manifest, ensure_ascii=False, indent=2)
        (stage / "manifest.json").write_bytes((report + "\n").encode("utf-8"))
        for filename in (*FILES.values(), "manifest.json"):
            (stage / filename).replace(OUT / filename)
    return manifest, stored


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    manifest, rows = build()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    rng = random.Random("GD1")
    pools = [[row for row in rows["train"] if row["source"] == f"{VERSION}/{category}"]
             for category in CATEGORIES if category != "dung_dinh_dang"]
    pools.append([row for row in rows["train"] if "/rect/" in row["family_id"] and len(row["messages"]) == 4])
    samples = []
    for pool in pools:
        sample = rng.choice([row for row in pool if row not in samples])
        samples.append(sample)
        print(json.dumps(sample, ensure_ascii=False))


if __name__ == "__main__":
    main()
