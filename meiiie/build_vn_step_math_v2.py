"""Build exact-arithmetic Vietnamese conversations. Run with py -m meiiie.build_vn_step_math_v2."""
import ast
from fractions import Fraction
import json
import operator
import random
import re

from meiiie.sft_v65_audit import OUT, Index, fields, rank, references, style, write_pack
from meiiie.verifiers_vn import verify_math_numeric

NAME = "vn_step_math_v2"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
SIGNS = {"*": " × ", "/": " / ", "+": " + ", "-": " − "}


def calculate(expr, values):
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.Name):
            return Fraction(values[node.id])
        if isinstance(node, ast.BinOp):
            return Fraction(OPS[type(node.op)](visit(node.left), visit(node.right)))
        raise ValueError(expr)
    return visit(ast.parse(expr, mode="eval").body)


# Each record is a complete situation. An expression in brackets prints the
# actual substituted equation and stores its result for later use in that turn.
# A tilde separates a new user turn from the preceding worked answer.
SCENES = {
"percent": """
ve_roi|Vé xem múa rối ở xưởng có giá {base} nghìn đồng trước ưu đãi. Bên tổ chức bớt {pct}% giá vé cho khách đặt sớm. Mỗi vé tiết kiệm mấy nghìn?|Cứ một trăm nghìn được bớt {pct} nghìn, nên số tiền tiết kiệm là [z=base*pct/100] nghìn đồng.|Mỗi vé bớt {z} nghìn đồng
chieutre|Tấm chiếu trúc đề giá {base} nghìn đồng, cuối phiên người bán hạ {pct}%. Khách mua lúc ấy trả bao nhiêu?|Giá hạ [u=base*pct/100] nghìn, lấy giá ghi trên chiếu trừ phần hạ còn [z=base-u] nghìn đồng.|Khách trả {z} nghìn đồng
den|Tiền vốn của chiếc đèn mây là {base} nghìn đồng. Xưởng định bán cao hơn vốn {pct}%. Giá bán sẽ là mấy nghìn?|Phần lãi dự tính là [u=base*pct/100] nghìn, cộng vốn thành [z=base+u] nghìn đồng.|Giá bán là {z} nghìn đồng
men|Hũ men gốm niêm yết {base} nghìn, thợ trong lò được bớt {pct}%. Hũ ấy bớt mấy nghìn?|Khoản bớt cho thợ là [z=base*pct/100] nghìn đồng.|Bớt {z} nghìn đồng
thue|Hóa đơn thuê tủ mát ghi {taxbase} nghìn đồng trước thuế và thuế suất {tax}%. Tính riêng phần thuế giúp tôi.|Lấy phí thuê nhân với thuế suất, ta có [z=taxbase*tax/100] nghìn đồng.|Tiền thuế là {z} nghìn đồng
phu|Tiền công sơn biển là {base} nghìn, làm đêm phụ thu {pct}%. Tính cả phụ thu thì hết mấy nghìn?|Phụ thu hết [u=base*pct/100] nghìn, cộng tiền công thành [z=base+u] nghìn đồng.|Tổng cộng {z} nghìn đồng
hat|Lô hạt dẻ có {base} kg, phần để rang chiếm {pct}%. Cân riêng phần ấy được mấy ký?|Khối lượng đem rang bằng [z=base*pct/100] kg.|Phần rang nặng {z} kg
tem|Một xấp tem in thử có {base} con, {pct}% bị lệch màu. Còn mấy con đúng màu?|Có [u=base*pct/100] con lệch màu, lấy cả xấp trừ đi thì còn [z=base-u] con.|Số tem đúng màu là {z} con
""",
"clock": """
in|Ca in lụa bắt đầu lúc {h} giờ {m} phút, chạy liền {d} phút. Thợ nhấc khung lúc mấy giờ?|Tính từ đầu giờ, kim phút đi hết [u=m+d] phút, tức {carry} giờ {minute} phút.|Thợ nhấc khung lúc {end} giờ {minute} phút
khau|Đồng hồ ở tiệm may chỉ {h} giờ {m} phút khi chị bắt đầu khâu viền. Khâu mất {d} phút thì xong lúc nào?|Cộng phần phút được [u=m+d] phút, chuyển sang giờ là {carry} giờ {minute} phút.|Chị khâu xong lúc {end} giờ {minute} phút
lo|Khay bánh cần ra lò lúc {h} giờ {early} phút. Muốn nướng đủ {d} phút thì phải đưa khay vào lúc nào?|Phải bắt đầu trước {h} giờ đúng [u=d-early] phút, tức là khi kim phút chỉ [v=60-u].|Giờ đưa khay vào là {prev} giờ {v} phút
chieu|Buổi chiếu bóng mở màn lúc {h} giờ {m} phút. Phim dài {dh} giờ {d} phút, vậy đèn bật lại lúc nào?|Cộng phút được [u=m+d] phút, nhớ {carry} giờ nên phần giờ là [z=h+dh+carry].|Đèn bật lại lúc {z} giờ {minute} phút
uong|Hẹn tưới khay rau mầm lúc {h} giờ {early} phút. Nếu tưới sớm {d} phút thì đồng hồ sẽ chỉ mấy giờ?|Số phút phải lùi trước {h} giờ là [u=d-early], nên phút trên mặt đồng hồ là [v=60-u].|Lúc tưới là {prev} giờ {v} phút
""",
"shopping": """
nep|Mua {n} kg nếp cẩm giá {p} nghìn mỗi ký và trả thêm {fee} nghìn tiền xay. Gộp hai khoản là mấy nghìn?|Nếp hết [u=n*p] nghìn, thêm tiền xay thành [z=u+fee] nghìn đồng.|Cả hai khoản hết {z} nghìn đồng
bac|Quầy hương liệu bán {n} gói quế với giá {p} nghìn một gói. Đưa {cash} nghìn thì lấy về bao nhiêu tiền lẻ?|Quế hết [u=n*p] nghìn, quầy gửi lại [z=cash-u] nghìn đồng.|Tiền thừa là {z} nghìn đồng
soi|Chỗ sợi đay nặng {n} kg, hóa đơn {total} nghìn đã tính cả {fee} nghìn phí chở. Một ký sợi giá mấy nghìn?|Riêng tiền sợi là [u=total-fee] nghìn, chia theo khối lượng được [z=u/n] nghìn mỗi ký.|Mỗi ký giá {z} nghìn đồng
bot|Chị mua {n} gói bột lá cẩm, một gói {p} nghìn, được trừ {fee} nghìn trên cả hóa đơn. Chị trả mấy nghìn?|Trước khi giảm, tiền bột là [u=n*p] nghìn, sau khi giảm còn [z=u-fee] nghìn đồng.|Chị trả {z} nghìn đồng
nut|Mỗi thẻ nút áo giá {p} nghìn đồng. Lấy {n} thẻ rồi trả cả thảy {cash} nghìn thì người bán thối mấy nghìn?|Số nút giá [u=p*n] nghìn, tiền thối tính bằng [z=cash-u] nghìn đồng.|Người bán thối {z} nghìn đồng
""",
"rate": """
phao|Phao đo dòng trôi đều {v} mét mỗi phút suốt {t} phút. Nó trôi xa mấy mét?|Quãng trôi bằng vận tốc nhân thời gian, được [z=v*t] mét.|Phao trôi {z} mét
may|Máy dập khoen đều tay, mỗi phút ra {v} chiếc. Để dập đủ {dist} chiếc phải chạy mấy phút?|Chia số khoen cho năng suất, ta được [z=dist/v] phút.|Máy cần {z} phút
conlan|Băng chuyền kéo sọt đi {dist} mét trong {t} phút. Trung bình mỗi phút sọt tiến được mấy mét?|Tốc độ kéo tính theo phút là [z=dist/t] mét mỗi phút.|Mỗi phút sọt tiến {z} mét
quet|Một con lăn quét được {v} mét vạch mỗi phút. Quét {t} phút rồi nối thêm {fee} mét đã kẻ sẵn thì vạch dài bao nhiêu?|Đoạn mới dài [u=v*t] mét, nối đoạn cũ thành [z=u+fee] mét.|Cả vạch dài {z} mét
loc|Bể đang có {fee} lít nước. Vòi lọc chảy đều {v} lít mỗi giờ. Giữ vòi mở {t} giờ, bể chưa tràn thì có mấy lít?|Vòi thêm [u=v*t] lít, tính cả phần sẵn có là [z=u+fee] lít.|Trong thùng có {z} lít
""",
"sharing": """
khoanh|Khoanh đất trồng dược liệu rộng {area} mét vuông, dành {a}/{b} diện tích ươm nghệ. Đất ươm nghệ rộng bao nhiêu?|Diện tích dành cho nghệ bằng [z=area*a/b] mét vuông.|Luống nghệ rộng {z} mét vuông
cao|Một mẻ cao nặng {area} gam. Thợ dành {a}/{b} mẻ làm mẫu rồi đóng phần còn lại vào lọ lớn. Lọ chứa mấy gam?|Mẫu cân được [u=area*a/b] gam, phần đóng lọ là [z=area-u] gam.|Trong lọ có {z} gam
gom|Hai bàn thợ chia {both} miếng đất nặn theo tỉ lệ {a} phần cho bàn trong, {b} phần cho bàn ngoài. Bàn ngoài nhận mấy miếng?|Mỗi phần có [u=both/(a+b)] miếng, bàn ngoài nhận [z=u*b] miếng.|Bàn ngoài được {z} miếng
day|Từ cuộn dây dù dài {area} mét, người thợ lấy {a}/{b} cuộn chia đều làm {a} sợi. Mỗi sợi dài mấy mét?|Đoạn cắt ra dài [u=area*a/b] mét, chia đều được [z=u/a] mét mỗi sợi.|Mỗi sợi dài {z} mét
vi|Chia {both} viên sáp theo tỉ lệ {a} và {b} giữa khay tròn và khay dẹt, khay tròn ứng với {a} phần. Khay tròn có mấy viên?|Một phần ứng với [u=both/(a+b)] viên, khay tròn có [z=u*a] viên.|Khay tròn nhận {z} viên
""",
"calendar": """
lich|Lịch thay lõi lọc rơi vào ngày {start} tháng tư. Dời muộn thêm {delay} ngày thì sang tháng năm vào ngày mấy?|Từ hôm hẹn đến hết tháng tư còn [u=30-start] ngày, số ngày lấn sang tháng năm là [z=delay-u].|ngày {z} tháng năm
muoi|Mẻ muối ủ {w} tuần rồi để thêm {extra} ngày mới mở nắp. Từ khi ủ đến khi mở là mấy ngày?|Đổi số tuần ra [u=w*7] ngày rồi cộng thời gian chờ, được [z=u+extra] ngày.|Mẻ muối chờ {z} ngày
moc|Hồi bác đóng đôi guốc đầu tiên, bác {age} tuổi còn dì {young} tuổi. Sau {w} năm nữa bác vẫn hơn dì mấy tuổi?|Cả hai cùng thêm tuổi nên khoảng cách vẫn bằng [z=age-young] tuổi.|Bác hơn dì {z} tuổi
phim|Đợt quay phim kéo dài {days} ngày trọn. Tách thành tuần nguyên thì còn dư mấy ngày?|Xếp đủ {w} tuần là [u=w*7] ngày, phần lẻ bằng [z=days-u] ngày.|Còn dư {z} ngày
bau|Vườn hẹn giao bầu giống sau {w} tuần kể từ hôm nay. Nếu giao sớm {extra} ngày thì còn phải chờ bao lâu?|Lịch cũ cách hôm nay [u=w*7] ngày, rút ngắn còn [z=u-extra] ngày.|Còn chờ {z} ngày
sinh|Năm nay cậu tròn {age} tuổi, cháu tròn {young} tuổi. Khi cháu bằng tuổi cậu bây giờ thì cậu tròn mấy tuổi?|Cháu cần thêm [u=age-young] năm, khi ấy tuổi cậu là [z=age+u].|Cậu tròn {z} tuổi
""",
"digits": """
du|Máy vừa in {pins} tem, đủ {roll} tem mới quấn được một cuộn. Còn mấy tem lẻ? Chỉ ghi số.|#z=pins%roll|{z}
mocso|Xưởng đánh số từ {serial} liên tiếp cho {count} móc khóa, tính cả chiếc đầu. Số trên chiếc cuối là bao nhiêu? Chỉ ghi số.|#z=serial+count-1|{z}
giay|Máy bế cắt {count} tờ mỗi nhịp, chạy {many} nhịp. Chỉ ghi số tờ đã cắt.|#z=count*many|{z}
kho|Kiểm kho thấy {serial} đinh tán bằng đồng và {count} chiếc bằng nhôm. Trả lời ngắn gọn bằng một con số cho tổng số đinh.|#z=serial+count|{z}
quay|Bộ đếm vòng đang chỉ {serial}. Quay lùi {count} vòng, số hiển thị là bao nhiêu? Chỉ ghi số.|#z=serial-count|{z}
luot|Trên bảng đếm, cổng đông ghi {serial} lượt, cổng tây ghi {smaller} lượt. Chỉ ghi số lượt chênh lệch.|#z=serial-smaller|{z}
""",
"followup": """
khuon|Mỗi khuôn ép được {n} bánh xà phòng, ép đầy {p} khuôn thì ra bao nhiêu bánh?|Mỗi khuôn cho cùng số bánh nên cả mẻ được [u=n*p] bánh.|Mẻ ép có {u} bánh~Tách riêng {fee} bánh để thử mùi thì còn đem bán được mấy bánh?|Trừ phần thử mùi từ mẻ vừa ép, ta còn [z=u-fee] bánh.|Số đem bán là {z} bánh
long|Có {n} lồng đèn, mỗi lồng cần {p} nan. Phải chuốt đủ mấy nan?|Số nan phải chuốt là [u=n*p] nan.|Cần {u} nan~Trong bó tre còn sẵn {fee} nan vừa cỡ. Vậy chuốt mới mấy nan?|Lấy nhu cầu vừa tính trừ phần có sẵn, còn [z=u-fee] nan.|Phải chuốt mới {z} nan
dong|Phiếu giao hàng ghi {n} hộp ron, mỗi hộp {p} vòng. Chuyến này giao mấy vòng?|Nhân số hộp với số vòng mỗi hộp được [u=n*p] vòng.|Chuyến hàng có {u} vòng~Khách xin gửi kèm {fee} vòng dự phòng, tổng số vòng phải giao là bao nhiêu?|Cộng phần dự phòng vào lô cũ được [z=u+fee] vòng.|Phải giao {z} vòng
binh|Kho nước màu có {n} bình, mỗi bình {p} lít. Tổng lượng nước màu là bao nhiêu?|Gom các bình lại được [u=n*p] lít.|Kho có {u} lít~Nếu rút ra {fee} lít nhuộm vải thì lượng dự trữ còn bao nhiêu?|Lấy lượng ban đầu trừ phần đem nhuộm còn [z=u-fee] lít.|Kho còn {z} lít
kep|Tổ đóng gáy đã mua {n} vỉ kẹp, mỗi vỉ {p} chiếc. Đếm cả lô được bao nhiêu chiếc?|Lô kẹp có [u=n*p] chiếc.|Tổ có {u} chiếc~Chủ tiệm biếu thêm {fee} chiếc rời. Đếm lại giúp tổ nhé.|Thêm phần tiệm biếu, số kẹp thành [z=u+fee] chiếc.|Tổ có tất cả {z} chiếc
"""}
def operands(r):
    n, p, fee = r.randint(3, 14), r.randint(6, 37), r.randint(2, 15)
    h, m, d = r.randint(5, 20), r.randint(31, 57), r.randint(32, 58)
    early = r.randint(2, 26)
    carry, minute = divmod(m+d, 60)
    a, b = r.choice(((2, 3), (3, 5), (3, 7), (4, 7), (5, 8), (5, 9)))
    k = r.randint(8, 63)
    w, extra = r.randint(2, 18), r.randint(1, 6)
    age, young = r.randint(30, 48), r.randint(12, 26)
    t, v = r.randint(6, 53), r.randint(3, 38)
    serial, count = r.randint(3201, 9827), r.randint(24, 96)
    cash = ((n*p)//50+1)*50
    start = r.randint(16, 29)
    roll = r.choice((500, 750, 1000, 1200, 1500))
    pct = r.choice((4, 5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75))
    price_step = Fraction(pct, 100).denominator
    return dict(n=n, p=p, fee=fee, cash=cash, total=n*p+fee, h=h, m=m, d=d, dh=r.randint(1,2),
                early=early, prev=h-1, carry=carry, minute=minute, end=h+carry,
                a=a, b=b, area=b*k, both=(a+b)*k, w=w, extra=extra, days=w*7+extra,
                age=age, young=young, v=v, t=t, dist=v*t, serial=serial,
                count=count, smaller=r.randint(715, 2199), many=r.randint(90, 340),
                roll=roll, pins=roll*r.randint(5,80)+r.randint(1,roll-1), start=start, delay=30-start+r.randint(1,28),
                tax=r.choice((5, 8, 10)), taxbase=100*r.randint(1, 16),
                base=price_step*r.randint(60//price_step+1, 800//price_step), pct=pct)


def render(spec, values):
    def equation(assignment):
        key, expr = assignment.split("=")
        substitutions = re.sub(r"[a-z]+", lambda m: str(values[m[0]]), expr)
        result = calculate(substitutions, {})
        if result.denominator != 1:
            raise ValueError(assignment)
        values[key] = int(result)
        pretty = re.sub(r"[*/+-]", lambda m: SIGNS[m[0]], substitutions)
        return f"{pretty} = {result}"

    msgs, finals = [], []
    for turn in spec.split("~"):
        q, working, conclusion = turn.split("|")
        q = q.format_map(values)
        if working.startswith("#"):
            equation(working[1:])
            reply = conclusion.format_map(values)
            gold = reply
        else:
            work = re.sub(r"\[([^\]]+)\]", lambda m: equation(m[1]), working).format_map(values)
            gold = conclusion.format_map(values)
            quantity = gold[re.search(r"\d", gold).start():]
            if "ngày {" in conclusion:
                quantity = "ngày " + quantity
            label = ("Đáp số: ", "Kết quả là ", "Đáp án: ")[int(rank(q)[:4], 16) % 3]
            reply = work + " " + label + quantity + "."
        msgs.extend((dict(role="user", content=q), dict(role="assistant", content=reply)))
        finals.append(gold)
    return msgs, finals


def materialize():
    ref, _ = references()
    held = Index()
    result = {"train": [], "eval": []}
    seen = set()
    def signature(prompt):
        return tuple(sorted(map(int, re.findall(r"\d+", prompt))))

    old_operands = set()
    for prefix in ("", "eval_"):
        old = OUT/f"{prefix}math_logic_vn_v1.jsonl"
        for row in map(json.loads, old.read_bytes().splitlines()):
            old_operands.update(signature(t["content"]) for t in row["messages"][::2])
    plans = {"eval": [], "train": []}
    for pillar, block in SCENES.items():
        scenes = sorted((line.split("|", 1) for line in block.strip().splitlines()),
                        key=lambda x: rank(NAME+"/"+x[0]))
        for i, (scene, spec) in enumerate(scenes):
            split = "eval" if i == 0 else "train"
            each, extra = divmod(150, len(scenes)-1)
            quota = 15 if i == 0 else each + (i <= extra)
            plans[split].append((pillar, f"{NAME}/{pillar}/{scene}", spec, quota))

    # Freeze all eight held-out scenes before choosing any training operands.
    for split, jobs in plans.items():
        for pillar, family, spec, quota in jobs:
            rng = random.Random(rank(family))
            count = 0
            failures = []
            for _ in range(2000):
                msgs, finals = render(spec, operands(rng))
                if msgs[0]["content"] in seen or signature(msgs[0]["content"]) in old_operands:
                    continue
                failures = [hit for s in fields({"messages": msgs}) for idx in (ref, held)
                            if (hit := idx.hits(s))]
                if failures:
                    continue
                row = dict(source=NAME, pillar=pillar, family_id=family, split=split,
                           domain_tag="<|hoithoai|>", messages=msgs)
                style(row)
                for q, a, gold in zip(msgs[::2], msgs[1::2], finals):
                    if not verify_math_numeric(q["content"], a["content"], gold, family):
                        raise ValueError((gold, a))
                result[split].append(row)
                seen.add(msgs[0]["content"])
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError((family, count, failures, msgs))
        if split == "eval":
            held.add_rows(result["eval"])
    for rows in result.values():
        rows.sort(key=lambda r: rank(r["messages"][0]["content"]))
    return result


def build(directory=OUT):
    return write_pack(NAME, materialize(), directory)


if __name__ == "__main__":
    print(build()["splits"])
