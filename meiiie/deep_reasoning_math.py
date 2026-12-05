"""Authored scenes and exact arithmetic for the deep-reasoning pack."""
from fractions import Fraction
from math import lcm
import random

# Each scene has its own question, physical units and conclusion. Operands
# occur in reading order so the audit can reconstruct them from the question.
SCENES = {
    "motion": [
        ("meet", "Hai thuyền cách nhau {d} km trên hồ. Chúng cùng rời bến, đi thẳng về phía nhau với tốc độ {u} km/h và {v} km/h. Sau mấy giờ hai thuyền gặp nhau?", "giờ"),
        ("chase", "Xe thư đang cách xe hàng {d} km về phía sau. Cả hai cùng chạy về kho, xe hàng đi {u} km/h, xe thư đi {v} km/h. Tính thời gian xe thư cần để bắt kịp.", "giờ"),
        ("round", "Quãng đường từ nhà lên nương dài {d} km. Lượt đi bác đạp xe với tốc độ {u} km/h, lượt về theo đường cũ đạt {v} km/h. Bỏ qua lúc nghỉ, cả chuyến trung bình mấy km/h?", "km/h"),
        ("meet", "Trên tuyến đường dài {d} km, xe khách và xe tải xuất phát cùng lúc từ hai đầu. Xe khách chạy {u} km/h, xe tải chạy {v} km/h. Sau mấy giờ hai xe đi ngang nhau?", "giờ"),
        ("chase", "Lúc hai người bắt đầu bấm giờ, Hạ đã ở phía trước Lộc {d} km. Hạ đạp đều {u} km/h, Lộc bám theo cùng đường với tốc độ {v} km/h. Lộc đuổi kịp sau mấy giờ?", "giờ"),
        ("round", "Một chuyến giao hàng phải đi {d} km đến điểm nhận rồi quay lại đúng đường ấy. Vận tốc khi chở hàng là {u} km/h, khi về là {v} km/h. Tính tốc độ trung bình trong thời gian xe chạy.", "km/h"),
        ("meet", "Hai đội khảo sát đi bộ dọc con kênh, lúc đầu cách nhau {d} km. Một đội đi {u} km/h, đội kia đi {v} km/h theo chiều ngược lại để gặp đội bạn. Họ cần đi mấy giờ?", "giờ"),
        ("round", "Ca nô chạy {d} km ngược dòng với tốc độ so với bờ {u} km/h rồi xuôi dòng về bến với tốc độ so với bờ {v} km/h. Tính tốc độ trung bình của ca nô trên cả quãng đường đi và về.", "km/h"),
        ("chase", "Chiếc phà chở vật liệu đi trước xuồng máy {d} km. Phà xuôi sông với vận tốc {u} km/h, xuồng cùng chiều đạt {v} km/h. Sau mấy giờ khoảng cách khép lại?", "giờ"),
        ("round", "Đoạn đường thử dài {d} km. Xe chạy hết đoạn ấy với vận tốc {u} km/h rồi quay đầu chạy về với vận tốc {v} km/h. Đồng hồ đo tốc độ trung bình cả hành trình sẽ chỉ bao nhiêu?", "km/h"),
        ("meet", "Hai tổ kiểm đường ray hẹn gặp nhau dọc tuyến, đi từ hai đầu cách nhau {d} km. Nếu xuất phát cùng lúc và lần lượt đi được {u} km, {v} km mỗi giờ, bao lâu họ gặp nhau?", "giờ"),
    ],
    "ratio": [
        ("share", "Tổ may chia {t} mét vải cho nhóm cắt áo và nhóm cắt quần theo tỉ lệ {a} : {b}. Nhóm cắt áo nhận mấy mét?", "m"),
        ("dilute", "Bình có {t} lít nước quả nguyên chất. Muốn pha nước quả với nước lọc theo tỉ lệ thể tích {a} : {b}, phải rót thêm mấy lít nước lọc?", "lít"),
        ("scale", "Rang {t} kg lạc cần {a} mẻ bằng nhau. Nếu rang {b} mẻ đầy như thế thì cần chuẩn bị mấy kg lạc?", "kg"),
        ("share", "Vườn có {t} cây giống, chỉ gồm bưởi và cam. Số cây bưởi so với số cây cam là {a} : {b}. Vườn có bao nhiêu cây bưởi?", "cây"),
        ("dilute", "Nồi đang có {t} lít nước cốt. Công thức ghi cứ {a} lít cốt thì pha với {b} lít nước. Người nấu cần đong bao nhiêu lít nước?", "lít"),
        ("scale", "Dệt được {t} mét chiếu trong {a} ngày thì với cùng nhịp làm việc, sau {b} ngày xưởng dệt được mấy mét?", "m"),
        ("share", "Thư viện nhận {t} cuốn sách để chia cho điểm trường trên đồi và điểm trường dưới bản theo tỉ lệ {a} : {b}. Điểm trên đồi nhận bao nhiêu cuốn?", "cuốn"),
        ("scale", "Để lát kín {t} mét vuông sân cần {a} thùng gạch. Cùng kiểu lát ấy, {b} thùng vừa đủ lát bao nhiêu mét vuông?", "m²"),
        ("dilute", "Có {t} kg đậu xanh để trộn với nếp. Mẻ xôi cần đậu và nếp theo tỉ lệ khối lượng {a} : {b}. Phải vo thêm mấy kg nếp?", "kg"),
        ("share", "Hai người góp công làm được {t} chiếc đèn. Số đèn mỗi người làm được theo thứ tự có tỉ lệ {a} : {b}. Người thứ nhất làm được bao nhiêu chiếc?", "chiếc"),
        ("scale", "Người đóng sổ dùng hết {t} tờ bìa cho {a} chồng sổ bằng nhau. Làm thêm {b} chồng cùng cỡ cần mấy tờ bìa?", "tờ"),
    ],
    "fraction": [
        ("left", "Cuộn dây dài {t} m. Lần đầu cắt đi 1/{a} cuộn, lần sau cắt 1/{b} phần dây còn lại. Cuối cùng còn mấy mét?", "m"),
        ("reverse", "Bán 1/{a} số trứng rồi biếu 1/{b} số còn lại thì trong rổ chỉ còn {t} quả. Ban đầu có mấy quả?", "quả"),
        ("second", "Bồn có {t} lít nước. Tưới luống cải hết 1/{a} bồn, tưới luống hẹ hết 1/{b} lượng còn lại. Riêng luống hẹ dùng mấy lít?", "lít"),
        ("left", "Tập giấy có {t} tờ. Bé xé 1/{a} số tờ để gấp thuyền rồi lấy 1/{b} số chưa dùng để cắt hoa. Còn mấy tờ nguyên?", "tờ"),
        ("reverse", "Đợt đầu kho xuất 1/{a} số bao gạo, đợt sau xuất 1/{b} số bao còn trong kho. Kiểm kê cuối ngày còn {t} bao. Đầu ngày có mấy bao?", "bao"),
        ("second", "Lớp có {t} cây con. Tổ đầu trồng 1/{a} số cây, tổ kế trồng 1/{b} số còn trong sọt. Tổ kế trồng mấy cây?", "cây"),
        ("left", "Từ {t} kg chè khô, dì đóng túi hết 1/{a}, sau đó cân cho khách lẻ 1/{b} chỗ chưa đóng túi. Còn bao nhiêu kg chè rời?", "kg"),
        ("reverse", "Người thợ dùng 1/{a} tấm da để cắt quai, sau đó dùng 1/{b} phần còn để làm ví. Miếng da thừa rộng {t} dm². Diện tích tấm ban đầu là bao nhiêu?", "dm²"),
        ("second", "Có {t} bầu đất. Bác ươm na vào 1/{a} số bầu rồi ươm ổi vào 1/{b} số bầu còn trống. Hỏi có mấy bầu ổi?", "bầu"),
        ("left", "Thùng có {t} chiếc cốc. Buổi họp sáng lấy ra 1/{a} số cốc, buổi chiều lấy tiếp 1/{b} phần còn trong thùng. Hỏi trong thùng còn mấy chiếc?", "chiếc"),
        ("reverse", "Đem phơi 1/{a} số ngô rồi xay 1/{b} phần chưa phơi, nhà còn {t} kg ngô chưa qua hai việc ấy. Trước đó nhà có mấy kg?", "kg"),
    ],
    "average": [
        ("mean", "Ngày đầu quầy bán {a} giỏ với giá {p} nghìn đồng một giỏ. Ngày sau bán {b} giỏ với giá {q} nghìn đồng một giỏ. Bình quân mỗi giỏ bán được mấy nghìn đồng?", "nghìn đồng"),
        ("gain", "Mua cả lô sứ hết {c} nghìn đồng, tiền chở về thêm {f} nghìn. Bán hết lô thu {r} nghìn đồng. Lãi bao nhiêu phần trăm so với toàn bộ vốn bỏ ra?", "%"),
        ("loss", "Chị mua mứt hết {c} nghìn đồng và trả {f} nghìn tiền hộp. Bán hết số mứt đóng hộp chỉ thu {r} nghìn. Tính phần trăm lỗ trên cả tiền mứt lẫn tiền hộp.", "%"),
        ("mean", "Tổ sớm có {a} người, mỗi người hái được {p} kg cà phê. Tổ muộn có {b} người, mỗi người hái {q} kg. Tính số kg bình quân một người hái được.", "kg"),
        ("gain", "Đợt hàng này tiền tre là {c} nghìn đồng, tiền công đan là {f} nghìn. Hàng bán được {r} nghìn đồng, không còn chi phí nào khác. Tỉ lệ lãi trên chi phí là bao nhiêu?", "%"),
        ("mean", "Có {a} can, mỗi can chứa {p} lít dầu, và {b} can khác, mỗi can chứa {q} lít. Chia lại cho đều vào từng ấy can đủ lớn thì mỗi can có mấy lít?", "lít"),
        ("loss", "Tiền giống một luống hoa là {c} nghìn, tiền đất và phân là {f} nghìn. Cả luống chỉ bán được {r} nghìn đồng. Nếu chỉ tính các khoản trên, phần lỗ bằng mấy phần trăm vốn?", "%"),
        ("mean", "Vườn trên có {a} luống, trung bình thu {p} kg mỗi luống. Vườn dưới có {b} luống, trung bình thu {q} kg. Gộp hai vườn thì bình quân mỗi luống được bao nhiêu kg?", "kg"),
        ("gain", "Bác mua lại chiếc bàn hết {c} nghìn rồi bỏ thêm {f} nghìn sửa chân bàn. Bán bàn được {r} nghìn đồng. So với tiền mua và sửa, bác lãi mấy phần trăm?", "%"),
        ("loss", "Sạp mua một kiện khăn giá {c} nghìn, cước xe {f} nghìn. Bán thanh lý thu về {r} nghìn đồng. Chủ sạp mất mấy phần trăm tổng số tiền đã chi?", "%"),
        ("mean", "Chặng đầu kéo dài {a} giờ, thuyền đi đều {p} km/h. Chặng sau dài {b} giờ, thuyền đi đều {q} km/h. Cả hành trình không nghỉ, tốc độ trung bình là bao nhiêu?", "km/h"),
    ],
}
JOBS = [
    ("Trong bếp", "nhặt rau", "vo gạo", "rửa nồi"),
    ("Ở thư viện", "bọc sách", "dán nhãn", "xếp sách lên kệ"),
    ("Ngoài vườn ươm", "gieo hạt", "tỉa cành", "đóng bầu"),
    ("Trước buổi hội làng", "treo cờ", "kê bàn", "trải chiếu"),
    ("nghề", "dệt chiếu", "đan lát", "làm gốm"),
    ("Ở xưởng may", "cắt rập", "đơm cúc", "là áo"),
]
SEATS = ["hàng ghế đầu rạp", "dãy bàn sát cửa", "ghế dài ở bến đò", "băng ghế ngoài sân", "hàng ghế trước sân khấu"]
NAMES = "Nụ Quế Duy Sâm Hân Kha Lâm Vũ Dần Thắm Điền Phượng Nghĩa Đào Dung".split()


def numeric(kind, i, j, unit):
    n = i * 4 + j
    k = 2 + (n * 7) % 11
    if j == 3:
        k *= 2
    a, b = 2 + n % 3, 3 + (n // 3) % 3
    if kind in {"mean", "share", "scale", "dilute"} and a == b:
        b += 1
    if kind in ("meet", "chase", "round"):
        u, v = (3 + n % 3, 4 + n % 3) if i in (6, 10) else (6 + n % 4, 12 + n % 6)
        if i in (1, 3, 5, 9):
            u, v = 30 + n % 6, 42 + n % 8
        if kind == "round":
            m, mult = [(1, 2), (2, 3), (1, 3), (3, 4)][j]
            scale = 1 + (i % 2) if j else 3 + i % 4
            u, v = (m+mult)*m*scale, (m+mult)*mult*scale
            if i == 2 and j == 3:
                u, v = 8, 24
            d = lcm(u, v) * (1 + i % 2)
            h, g = d // u, d // v
            work = f"Lượt đi mất {d} : {u} = {h} giờ, lượt về mất {d} : {v} = {g} giờ. Tốc độ trung bình là ({d} + {d}) : ({h} + {g})"
            result = Fraction(2*d, h+g)
        else:
            rate = u + v if kind == "meet" else v - u
            d = rate * (1 + (n+i) % 4)
            op, phrase = ("+", "đi được tổng cộng") if kind == "meet" else ("−", "rút ngắn khoảng cách được")
            x, y = (u, v) if kind == "meet" else (v, u)
            work = f"Mỗi giờ hai bên {phrase} {x} {op} {y} = {rate} km. Thời gian cần đi là {d} : {rate}"
            result = Fraction(d, rate)
        params = {"d": d, "u": u, "v": v}
    elif kind in ("share", "scale", "dilute"):
        t = k * (a+b if kind == "share" else a)
        if kind == "share":
            target = {0: "Nhóm cắt áo nhận", 3: "Số cây bưởi là", 6: "Điểm trên đồi nhận", 9: "Người thứ nhất làm được"}[i]
            work = f"Mỗi phần là {t} : ({a} + {b}) = {k} {unit}. {target} {k} × {a}"
            result = k*a
        else:
            basis, target = {
                1: ("Một phần nước quả là", "Nước lọc cần"),
                2: ("Một mẻ dùng", "Các mẻ cần"),
                4: ("Một phần nước cốt là", "Lượng nước pha thêm là"),
                5: ("Một ngày dệt được", "Cả đợt dệt được"),
                7: ("Một thùng lát được", "Chỗ gạch ấy lát được"),
                8: ("Một phần đậu cân nặng", "Số nếp cần vo là"),
                10: ("Một chồng sổ dùng", "Số bìa cần thêm là"),
            }[i]
            work = f"{basis} {t} : {a} = {k} {unit}. {target} {k} × {b}"
            result = k*b
        params = {"t": t, "a": a, "b": b}
    elif kind in ("left", "second", "reverse"):
        initial = a * b * k
        after = initial - initial//a
        taken = after//b
        end = after-taken
        if kind == "reverse":
            t = end
            work = f"Trước lần thứ hai có {t} : ({b} − 1) × {b} = {after} {unit}. Lượng ban đầu là {after} : ({a} − 1) × {a}"
            result = initial
        else:
            t = initial
            work = f"Sau lần đầu còn {t} − {t} : {a} = {after} {unit}. "
            if kind == "left":
                work += f"Sau lần kế còn {after} − {after} : {b}"
                result = end
            else:
                work += f"Riêng lần thứ hai dùng {after} : {b}"
                result = taken
        params = {"t": t, "a": a, "b": b}
    elif kind == "mean":
        p = 6 + k
        q = p + (a+b) * (1+j%2)
        total, measure = {0: ("Tổng tiền bán giỏ là", "nghìn đồng"), 3: ("Cả hai tổ hái được", "kg"), 5: ("Tổng lượng dầu là", "lít"), 7: ("Hai vườn thu được", "kg"), 10: ("Thuyền đi được", "km")}[i]
        work = f"{total} {a} × {p} + {b} × {q} = {a*p+b*q} {measure}. Bình quân là {a*p+b*q} : ({a} + {b})"
        result = Fraction(a*p+b*q, a+b)
        params = {"a": a, "p": p, "b": b, "q": q}
    else:
        cost = 200 * k if j == 3 else 100 * k
        f = 10 * (3 + j)
        c = cost - f
        pct = (2 + n % 7) * 5
        r = cost + (1 if kind == "gain" else -1) * cost * pct // 100
        diff = abs(r-cost)
        comparison = f"{r} − {cost}" if kind == "gain" else f"{cost} − {r}"
        label = "lãi" if kind == "gain" else "lỗ"
        work = f"Vốn là {c} + {f} = {cost} nghìn đồng. Khoản {label} là {comparison} = {diff} nghìn, tương ứng {diff} : {cost} × 100"
        result = pct
        params = {"c": c, "f": f, "r": r}
    assert Fraction(result).denominator == 1
    return params, work, int(result)


def math_families():
    for topic, scenes in SCENES.items():
        for i, (kind, pattern, unit) in enumerate(scenes):
            cases = []
            for j in range(4):
                params, reason, answer = numeric(kind, i, j, unit)
                if j in (1, 3):
                    cases.append(alternate(topic, kind, i, j, params, unit))
                    continue
                space = "" if unit == "%" else " "
                cases.append(([pattern.format(**params), f"{reason} = {answer}{space}{unit}."], {"task": kind, "unit": unit}))
            yield topic, f"{topic}-{i:02}", cases
    for i in range(11):
        cases = []
        for j in range(4):
            rng = random.Random(f"deep-grid-{i}-{j}")
            if i < len(JOBS):
                topic, *jobs = JOBS[i]
                a, b, c = rng.sample(NAMES, 3)
                x, y, z = rng.sample(jobs, 3)
                names = ", ".join(rng.sample([a, b, c], 3))
                intro = f"{topic}, {names} chia nhau ba việc: {', '.join(jobs)}."
                if topic == "nghề":
                    intro = f"{names} làm ba nghề khác nhau: {', '.join(jobs)}."
                else:
                    intro += " Mỗi người làm đúng một việc."
                clues = [f"{a} không {y}", f"{a} không {z}", f"{b} không {z}"]
                rng.shuffle(clues)
                question = ["Mỗi người nhận việc gì?", "Phân công thế nào mới khớp cả ba lời trên?", "Hãy ghép từng người với việc của họ.", "Ai làm việc nào?"][j]
                if topic == "nghề":
                    question = "Mỗi người làm nghề gì?"
                q = f"{intro} {'. '.join(clues)}. {question}"
                ans = f"Loại {y} và {z} thì {a} chỉ còn {x}. Việc {z} phải giao cho {c} vì {b} không làm việc ấy, còn {b} {y}."
                if i % 3 == 1:
                    ans = f"{a} đã loại hai việc {y} và {z}, vậy {a} {x}. Cả {a} lẫn {b} đều không {z} nên {c} {z}, còn {b} {y}."
                elif i % 3 == 2:
                    ans = f"Chỉ {c} có thể {z} vì {a} và {b} đều không nhận việc này. Trong hai việc còn lại, {a} không {y} nên {a} {x} và {b} {y}."
                kind = "jobs"
            else:
                a, b, c, d = rng.sample(NAMES, 4)
                seat = SEATS[i-len(JOBS)]
                shown = ", ".join(rng.sample([a, b, c, d], 4))
                patterns = [
                    [f"{a} ngồi ngay bên trái {b}", f"{c} ngồi ngay bên trái {d}", f"{b} ngồi bên trái {c}"],
                    [f"{b} ngồi ngay bên phải {a}", f"{c} ngồi ngay bên phải {b}", f"{d} ngồi bên phải {a}"],
                    [f"{d} ngồi ở đầu bên phải", f"{a} ngồi cách {c} đúng một ghế ở giữa", f"{a} ngồi bên trái {c}"],
                    [f"{a} ngồi ở đầu bên trái", f"{d} ngồi ngay bên phải {c}", f"{b} ngồi bên trái {c}"],
                    [f"{c} ngồi ngay bên trái {d}", f"{b} ngồi bên trái {d} và cách đúng một ghế ở giữa", f"{a} ngồi bên trái {b}"],
                ]
                clues = patterns[i-len(JOBS)]
                rng.shuffle(clues)
                target = ["ngoài cùng bên phải", "ngay bên trái " + c, "ngoài cùng bên trái", "ngay bên phải " + b][j]
                person = [d, b, a, c][j]
                q = f"Trên {seat} có bốn người: {shown}. {'. '.join(clues)}. Xếp đủ bốn người từ trái qua phải rồi cho biết ai ngồi {target}."
                reasons = [
                    f"Phải đặt cặp {a}, {b} trước cặp {c}, {d}",
                    f"Ba ghế {a}, {b}, {c} liền nhau và {d} phải ở phía sau {a}",
                    f"{d} chiếm ghế ngoài cùng bên phải, còn {a} và {c} phải chiếm hai đầu của ba ghế còn lại",
                    f"Sau ghế đầu của {a}, {b} phải ở bên trái cặp liền nhau {c}, {d}",
                    f"{b} cách {d} một ghế, ghế sát trái {d} đã dành cho {c}, còn {a} phải ở bên trái {b}",
                ]
                ans = f"{reasons[i-len(JOBS)]}, nên thứ tự từ trái qua phải là {a}, {b}, {c}, {d}. Người ngồi {target} là {person}."
                kind = "seats"
            cases.append(([q, ans], {"task": kind}))
        yield "grid", f"grid-{i:02}", cases
# Alternate questions change the requested quantity within a scene. The scene
# itself stays on one side of the family split, including its inverse problems.
FRAMES = {
    "motion": [
        "Hai thuyền rời hai bờ hồ cách nhau {d} km, cùng hướng về nhau với vận tốc {u} km/h và {v} km/h.",
        "Xe thư chạy sau xe hàng {d} km trên cùng một đường. Xe hàng đi {u} km/h, xe thư đi {v} km/h.",
        "Từ nhà lên nương dài {d} km. Bác đạp lượt đi với vận tốc {u} km/h, lượt về trên đường cũ với vận tốc {v} km/h.",
        "Hai xe rời hai đầu tuyến cách nhau {d} km và đi ngược chiều để gặp nhau. Xe khách đi {u} km/h, xe tải đi {v} km/h.",
        "Hạ đang đạp xe trước Lộc {d} km trên cùng đường. Hạ đi đều {u} km/h, Lộc đuổi theo với vận tốc {v} km/h.",
        "Điểm giao hàng cách kho {d} km. Xe chở hàng đi {u} km/h, trả hàng rồi chạy về kho theo đường cũ với vận tốc {v} km/h.",
        "Hai tổ khảo sát rời hai đầu kênh cách nhau {d} km và đi về phía nhau. Tổ trên đi {u} km/h, tổ dưới đi {v} km/h.",
        "Ca nô đi {d} km ngược dòng với tốc độ so với bờ {u} km/h rồi trở lại bến cũ với tốc độ so với bờ {v} km/h.",
        "Phà đã vượt lên trước xuồng {d} km, cả hai tiếp tục xuôi sông. Phà chạy {u} km/h, xuồng bám theo với vận tốc {v} km/h.",
        "Đường thử dài {d} km. Xe chạy lượt đi với vận tốc {u} km/h rồi quay về đúng đường đó với vận tốc {v} km/h.",
        "Hai tổ đi kiểm ray từ hai đầu tuyến cách nhau {d} km và tiến lại gần nhau. Tổ đầu đi {u} km/h, tổ kia đi {v} km/h.",
    ],
    "ratio": [
        "Hai nhóm chia hết {t} m vải. Phần may áo so với phần may quần theo tỉ lệ {a} : {b}.",
        "Bác có {t} lít nước quả nguyên chất, muốn pha nước quả với nước lọc theo tỉ lệ thể tích {a} : {b}; coi thể tích khi pha bằng tổng hai lượng.",
        "Chảo rang vừa {t} kg lạc trong {a} mẻ đầy như nhau. Đơn mới cần {b} mẻ đầy.",
        "Vườn có đúng {t} cây, chỉ gồm bưởi và cam. Số cây bưởi so với cam là {a} : {b}.",
        "Nồi có {t} lít nước cốt. Tỉ lệ thể tích cốt và nước cần pha là {a} : {b}; coi thể tích hai thứ cộng được với nhau.",
        "Xưởng dệt {t} mét chiếu trong {a} ngày làm đều tay. Đợt sắp tới kéo dài {b} ngày với nhịp dệt ấy.",
        "Hai điểm trường chia hết {t} cuốn sách. Điểm trên đồi và điểm dưới bản nhận theo tỉ lệ {a} : {b}.",
        "Để lát {t} mét vuông cần {a} thùng gạch. Lô mới có {b} thùng cùng loại, thợ vẫn lát theo cách cũ.", 
        "Mẻ xôi dùng hết {t} kg đậu xanh. Khối lượng đậu và nếp cần theo tỉ lệ {a} : {b}.",
        "Hai người làm tổng cộng {t} chiếc đèn. Số đèn người trước và người sau làm theo tỉ lệ {a} : {b}.",
        "Tổ đóng sổ dùng {t} tờ bìa cho {a} chồng sổ bằng nhau. Đợt tới làm {b} chồng y như vậy.",
    ],
    "fraction": [
        "Cuộn dây dài {t} m. Người thợ cắt 1/{a} cuộn trước, sau đó cắt 1/{b} phần còn lại.",
        "Người bán lấy 1/{a} số trứng bán cho khách rồi lấy 1/{b} phần còn lại đem biếu. Rổ còn {t} quả.",
        "Bồn chứa {t} lít nước. Bác lấy 1/{a} để tưới cải, rồi lấy 1/{b} lượng còn trong bồn để tưới hẹ.",
        "Bé có {t} tờ giấy, lấy 1/{a} tập giấy gấp thuyền rồi lấy 1/{b} phần chưa dùng để cắt hoa.",
        "Kho xuất 1/{a} số bao gạo ở lượt đầu, rồi xuất 1/{b} phần còn lại ở lượt kế. Trong kho còn {t} bao.",
        "Có {t} cây con. Tổ đầu trồng 1/{a} số cây, tổ sau trồng 1/{b} số còn trong sọt.",
        "Dì có {t} kg chè, đóng túi 1/{a} số chè rồi bán lẻ 1/{b} phần chưa đóng.",
        "Thợ cắt quai hết 1/{a} tấm da rồi lấy 1/{b} phần còn lại để làm ví. Miếng da thừa rộng {t} dm².",
        "Bác có {t} bầu đất. Bác ươm na vào 1/{a} số bầu, sau đó ươm ổi vào 1/{b} số bầu chưa dùng.",
        "Thùng có {t} chiếc cốc. Buổi sáng lấy 1/{a} số cốc, buổi chiều lấy 1/{b} phần còn trong thùng.",
        "Nhà đem phơi 1/{a} số ngô rồi đem xay 1/{b} phần chưa phơi. Còn {t} kg ngô chưa qua hai việc ấy.",
    ],
    "average": [
        "Quầy bán {a} giỏ giá {p} nghìn một giỏ rồi bán {b} giỏ giá {q} nghìn một giỏ.",
        "Một lô sứ giá {c} nghìn đồng, cước chở {f} nghìn. Bán hết lô thu {r} nghìn đồng.",
        "Tiền mứt là {c} nghìn đồng, tiền hộp là {f} nghìn. Bán cả lô mứt được {r} nghìn đồng.",
        "Tổ sớm có {a} người, trung bình hái {p} kg cà phê mỗi người; tổ muộn có {b} người, trung bình hái {q} kg.",
        "Đợt hàng tre tốn {c} nghìn tiền vật liệu và {f} nghìn tiền công. Khách trả cả lô {r} nghìn đồng.",
        "Có {a} can dầu chứa {p} lít mỗi can và {b} can chứa {q} lít mỗi can.",
        "Trồng lứa hoa tốn {c} nghìn tiền giống, {f} nghìn tiền đất và phân. Bán cả luống được {r} nghìn đồng.",
        "Vườn trên có {a} luống thu trung bình {p} kg mỗi luống; vườn dưới có {b} luống thu trung bình {q} kg.",
        "Tiền mua chiếc bàn cũ là {c} nghìn đồng. Sửa bàn hết {f} nghìn rồi bán được {r} nghìn đồng.",
        "Khăn mua cả kiện hết {c} nghìn, cước xe {f} nghìn. Sạp bán thanh lý cả kiện thu {r} nghìn đồng.",
        "Chặng đầu thuyền đi {a} giờ với vận tốc {p} km/h; chặng sau đi {b} giờ với vận tốc {q} km/h.",
    ],
}


def alternate(topic, kind, i, j, params, unit):
    frame = FRAMES[topic][i].format(**params)
    first = j == 1
    if topic == "motion":
        d, u, v = (params[k] for k in ("d", "u", "v"))
        if kind == "round":
            h, g = d//u, d//v
            if first:
                ask = "Lượt về tiết kiệm mấy giờ so với lượt đi?"
                work = f"Lượt đi mất {d} : {u} = {h} giờ, lượt về mất {d} : {v} = {g} giờ. Chênh lệch là {h} − {g}"
                answer, unit, task = h-g, "giờ", "leg_difference"
            else:
                ask = "Tính cả một giờ nghỉ giữa đường, từ lúc đi đến lúc về hết mấy giờ?"
                work = f"Đi mất {d} : {u} = {h} giờ, về mất {d} : {v} = {g} giờ. Tính cả giờ nghỉ là {h} + {g} + 1"
                answer, unit, task = h+g+1, "giờ", "elapsed"
        else:
            rate = u+v if kind == "meet" else v-u
            operation = f"{u} + {v}" if kind == "meet" else f"{v} − {u}"
            time = d//rate
            speed = u if first else v
            who = "chậm" if first else "nhanh"
            ask = f"Đến lúc gặp nhau, bên đi {who} hơn đi thêm được mấy km kể từ vị trí đã nêu?"
            work = f"Mỗi giờ khoảng cách rút đi {operation} = {rate} km, nên thời gian đến lúc gặp là {d} : {rate} = {time} giờ. Bên đi {who} hơn đi được {speed} × {time}"
            answer, unit, task = speed*time, "km", f"{kind}_{'slow' if first else 'fast'}"
    elif topic == "ratio":
        t, a, b = (params[k] for k in ("t", "a", "b"))
        if kind == "share":
            k = t//(a+b)
            who = {0:"nhóm may quần", 3:"số cây cam", 6:"điểm dưới bản", 9:"người sau"}[i]
            if first:
                ask = {0:"Nhóm may quần nhận mấy mét?", 3:"Có mấy cây cam?", 6:"Điểm dưới bản nhận bao nhiêu cuốn?", 9:"Người sau làm mấy chiếc?"}[i]
                work = f"Mỗi phần ứng với {t} : ({a} + {b}) = {k} {unit}. Tính theo {b} phần của {who} thì được {k} × {b}"
                answer, task = k*b, "other_share"
            else:
                ask = "Chênh lệch giữa hai phần chia là bao nhiêu?" if i != 3 else "Hai loại cây chênh nhau bao nhiêu cây?"
                work = f"Mỗi phần nhỏ bằng {t} : ({a} + {b}) = {k} {unit}. Hai bên chênh nhau {k} × ({max(a,b)} − {min(a,b)})"
                answer, task = k*abs(a-b), "share_gap"
        else:
            k = t//a
            if kind == "dilute":
                if first:
                    ask = "Khi pha xong sẽ được tổng cộng bao nhiêu lít?" if i != 8 else "Cả đậu lẫn nếp nặng bao nhiêu kg?"
                    work = f"Lượng cần thêm là {t} : {a} × {b} = {k*b} {unit}. Tổng cộng {t} + {k*b}"
                    answer, task = t+k*b, "mixture_total"
                else:
                    ask = "Chỉ dùng nửa lượng nguyên liệu đang có thì cần thêm bao nhiêu để vẫn đúng tỉ lệ?"
                    work = f"Cả lượng ban đầu cần thêm {t} : {a} × {b} = {k*b} {unit}. Dùng một nửa thì chỉ cần {k*b} : 2"
                    answer, task = Fraction(k*b, 2), "half_mix"
            else:
                noun = {2:"mẻ", 5:"ngày", 7:"thùng", 10:"chồng"}[i]
                ask = {2:"Nếu bớt một mẻ ở đơn mới thì cần mấy kg lạc?", 5:"Nếu đợt tới nghỉ một ngày thì dệt được mấy mét?", 7:"Nếu thiếu một thùng trong lô mới thì lát được bao nhiêu mét vuông?", 10:"Nếu đợt tới bớt một chồng thì cần mấy tờ bìa?"}[i] if first else {2:"Cả hai đơn rang cần tất cả mấy kg lạc?", 5:"Hai đợt cộng lại dệt được mấy mét?", 7:"Gộp số gạch hai lô thì lát được mấy mét vuông?", 10:"Cả hai đợt cần tất cả mấy tờ bìa?"}[i]
                factor = f"({b} − 1)" if first else f"({a} + {b})"
                work = f"Mỗi {noun} ứng với {t} : {a} = {k} {unit}. Tính theo số {noun} cần dùng thì được {k} × {factor}"
                answer, task = k*(b-1 if first else a+b), "scale_less" if first else "scale_both"
    elif topic == "fraction":
        t, a, b = (params[k] for k in ("t", "a", "b"))
        if kind == "reverse":
            after = t*b//(b-1)
            first_take = after//(a-1)
            ask = "Riêng lần đầu đã lấy đi bao nhiêu?" if first else "Riêng lần sau lấy đi bao nhiêu?"
            work = f"Ngay trước lần sau có {t} : ({b} − 1) × {b} = {after} {unit}. "
            if first:
                work += f"Chỗ đó ứng với {a} phần bớt một phần, nên lần đầu lấy {after} : ({a} − 1)"
                answer, task = first_take, "reverse_first"
            else:
                work += f"Lần sau lấy {after} : {b}"
                answer, task = after//b, "reverse_second"
        else:
            after = t-t//a
            second = after//b
            if first:
                ask = "Hai lần cộng lại đã dùng bao nhiêu?"
                work = f"Lần đầu dùng {t} : {a} = {t//a} {unit}. Lần sau dùng ({t} − {t//a}) : {b} = {second} {unit}. Cộng lại được {t//a} + {second}"
                answer, task = t//a+second, "both_used"
            else:
                ask = "Nếu lần thứ hai chỉ dùng nửa lượng vừa dự tính thì sau cả hai lần còn bao nhiêu?"
                work = f"Sau lần đầu còn {t} − {t} : {a} = {after} {unit}. Lần sau theo dự tính dùng {after} : {b} = {second} {unit}. Nếu chỉ dùng một nửa thì còn {after} − {second} : 2"
                answer, task = Fraction(after)-Fraction(second,2), "half_second"
    else:
        if kind == "mean":
            a, p, b, q = (params[k] for k in ("a", "p", "b", "q"))
            mean = (a*p+b*q)//(a+b)
            label = {0:"giá bán bình quân", 3:"số kg bình quân mỗi người", 5:"lượng dầu bình quân mỗi can", 7:"năng suất bình quân mỗi luống", 10:"tốc độ trung bình cả hành trình"}[i]
            if first:
                ask = f"So với mức {p} {unit} ban đầu, {label} cao hơn bao nhiêu?"
                work = f"Mức bình quân là ({a} × {p} + {b} × {q}) : ({a} + {b}) = {mean} {unit}. Phần cao hơn là {mean} − {p}"
                answer, task = mean-p, "mean_gain"
            else:
                ask = f"Nếu cả hai nhóm đều đạt mức {q} {unit} thì {label} tăng thêm bao nhiêu?" if i != 10 else f"Nếu cả hai chặng đều đi với vận tốc {q} km/h thì tốc độ trung bình sẽ tăng thêm bao nhiêu?"
                work = f"Mức cũ là ({a} × {p} + {b} × {q}) : ({a} + {b}) = {mean} {unit}. Mức mới bằng {q} {unit} nên chênh {q} − {mean}"
                answer, task = q-mean, "mean_to_high"
        else:
            c, f, r = (params[k] for k in ("c","f","r"))
            cost, unit = c+f, "nghìn đồng"
            if first:
                ask = "Muốn hòa vốn thì tiền bán đang thiếu bao nhiêu?" if kind == "loss" else "Khách có thể được bớt nhiều nhất bao nhiêu nghìn đồng mà người bán vẫn hòa vốn hoặc có lãi?"
                left, right = max(cost,r), min(cost,r)
                work = f"Cần thu lại {c} + {f} = {cost} nghìn đồng để hòa vốn. Phần chênh là {left} − {right}"
                answer, task = left-right, kind+"_cash"
            else:
                ask = "Giả sử phải trả thêm phí giao hàng bằng 10% số tiền thu, cuối cùng người bán còn lãi hay bị lỗ bao nhiêu nghìn đồng?"
                fee = r//10
                diff = r-fee-cost
                label = "lãi" if diff >= 0 else "lỗ"
                expr = f"{r} − {fee} − {cost}" if diff >= 0 else f"{cost} + {fee} − {r}"
                work = f"Vốn ban đầu là {c} + {f} = {cost} nghìn đồng, phí mới là {r} : 10 = {fee} nghìn. Tính đủ chi phí thì {label} {expr}" if diff else f"Vốn ban đầu là {c} + {f} = {cost} nghìn đồng, phí mới là {r} : 10 = {fee} nghìn. Bán vừa hòa vốn, phần chênh là {expr}"
                answer, task = abs(diff), "net_fee"
    if Fraction(answer).denominator != 1:
        raise ValueError((task, answer))
    return [frame + " " + ask, f"{work} = {int(answer)} {unit}."], {"task": task, "unit": unit}

