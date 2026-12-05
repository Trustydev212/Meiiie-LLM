"""Evaluate the literal A1 formulas with the formulas engine, on printed cell values."""
from functools import lru_cache
import re

import formulas
import numpy as np


@lru_cache(maxsize=512)
def compiled(expression):
    return formulas.Parser().ast(expression)[1].compile()


def address(ref):
    col, row = re.fullmatch(r"([A-Z])([1-9][0-9]*)", ref).groups()
    return ord(col), int(row)


def rectangle(ref, cells):
    start, _, end = ref.partition(":")
    left, top = address(start)
    right, bottom = address(end or start)
    return np.array([[cells[f"{chr(c)}{r}"] for c in range(left, right+1)]
                     for r in range(top, bottom+1)], dtype=object)


def compute(expression, cells):
    func = compiled(expression)
    result = np.asarray(func(*(rectangle(ref, cells) for ref in func.inputs))).item()
    if not isinstance(result, (float, int, np.number)) or not np.isfinite(result):
        raise ValueError((expression, result))
    return float(result)


def cases(i):
    thing, amount, groups = [
        ("sổ giao rau", "số bó", ("Cải","Dền","Ngót")),
        ("sổ mượn truyện", "số cuốn", ("Tranh","Ký","Thơ")),
        ("phiếu xuất bánh", "số hộp", ("Dẻo","Nếp","In")),
        ("bảng kê đồ gốm", "số chiếc", ("Bát","Ly","Đĩa")),
        ("sổ bán vé", "số vé", ("Sáng","Trưa","Tối")),
        ("phiếu lĩnh giấy", "số ram", ("Trắng","Kem","Xám")),
        ("sổ giao hàng", "số kiện", ("Bắc","Nam","Tây")),
        ("bảng thu hoạch", "số sọt", ("Cam","Ổi","Xoài")),
        ("sổ may áo", "số áo", ("Lam","Nâu","Tím")),
        ("bảng đặt nước", "số chai", ("Mơ","Sấu","Dâu")),
    ][i%10]
    r = i%4+2
    n = i+3
    a,b,c,d = [f"B{j}" for j in range(r,r+4)]
    k,l,m,o = [f"A{j}" for j in range(r,r+4)]
    qty = [n, n+6+i%4, n+1+i%2, n+4]
    vals = dict(zip((a,b,c,d),qty))
    tags = dict(zip((k,l,m,o),(groups[0],groups[1],groups[2],groups[0])))
    both = {**tags, **vals}
    span = a+":"+d
    keys = k+":"+o
    def lesson(family, ask, cells, expression, expected, why, follow, expr2, expected2, why2):
        lines = [" | ".join(f"{ref}={cells[ref]}" for ref in sorted(cells) if address(ref)[1] == row)
                 for row in sorted({address(ref)[1] for ref in cells})]
        q = f"Trong {thing}, {ask}\n" + "\n".join(lines)
        turns = [q]
        for formula, wanted, note in ((expression,expected,why),(expr2,expected2,why2)):
            actual = compute(formula,cells)
            if actual != wanted:
                raise ValueError((family, formula, actual, wanted))
            turns.append(f"`{formula}` cho kết quả **{actual:g}**. {note}")
            if len(turns) == 2:
                turns.append(follow)
        return family, turns

    yield lesson("sum_range",f"cột B ghi {amount} từng chuyến. Tính tổng bốn chuyến bằng một công thức.", vals,
                 f"=SUM({span})",sum(qty),f"Vùng {span} gồm cả chuyến đầu và chuyến cuối.",
                 "Chuyến đầu đã quyết toán riêng; ba chuyến sau cộng thế nào?",
                 f"=SUM({b}:{d})",sum(qty[1:]),f"Thu hẹp vùng tính từ ô {b} trở xuống.")
    yield lesson("mean",f"tìm {amount} trung bình mỗi lần ghi ở cột B.",vals,
                 f"=AVERAGE({span})",sum(qty)/4,"Bốn lần ghi có trọng số như nhau.",
                 "Nếu chỉ lấy hai lần cuối?",f"=AVERAGE({c}:{d})",sum(qty[2:])/2,
                 f"Hai lần cuối nằm ở {c} và {d}.")
    yield lesson("quota_if",f"B là {amount} thực nhận; chỉ tiêu đặt ở E1. Viết công thức trả số còn thiếu cho dòng {r}, đã đủ thì trả 0.",
                 {**vals,"E1":n+4},f"=IF({a}<$E$1,$E$1-{a},0)",4,
                 "Khi thực nhận thấp hơn chỉ tiêu, lấy chỉ tiêu trừ số thực nhận.",
                 "Kéo công thức xuống một dòng thì ô kế tiếp hiện bao nhiêu?",
                 f"=IF({b}<$E$1,$E$1-{b},0)",0,"Dòng này đã vượt chỉ tiêu nên số thiếu bằng 0.")
    yield lesson("count_tag",f"cột A dùng nhãn để phân loại. Đếm số dòng mang nhãn {groups[0]}.", tags,
                 f'=COUNTIF({keys},"{groups[0]}")',2,f"Nhãn {groups[0]} xuất hiện ở đầu và cuối vùng.",
                 f"Đếm riêng nhãn {groups[2]} thì đổi gì?",f'=COUNTIF({keys},"{groups[2]}")',1,
                 "Giữ nguyên vùng đếm và thay chuỗi điều kiện.")
    yield lesson("sum_tag",f"cột A ghi nhóm, B ghi {amount}. Cộng riêng nhóm {groups[0]}.",both,
                 f'=SUMIF({keys},"{groups[0]}",{span})',qty[0]+qty[3],
                 f"Hai dòng mang nhãn {groups[0]} đóng góp số ở cột B.",
                 f"Nhóm {groups[1]} góp bao nhiêu?",f'=SUMIF({keys},"{groups[1]}",{span})',qty[1],
                 f"Chỉ ô {b} nằm cùng dòng với nhãn cần cộng.")
    yield lesson("lookup_first",f"cần dò nhãn ở E1 trong cột A để lấy {amount} từ B. Dùng VLOOKUP khớp chính xác.",{**both,"E1":groups[0]},
                 f"=VLOOKUP(E1,{k}:{d},2,FALSE)",qty[0],"Khi nhãn lặp lại, phép dò lấy dòng khớp đầu tiên.",
                 f"Nếu bỏ dòng {r} khỏi vùng dò?",f"=VLOOKUP(E1,{l}:{d},2,FALSE)",qty[-1],
                 f"Lần khớp còn lại nằm cùng dòng với {d}.")
    yield lesson("lookup_left",f"mã nhóm nằm bên phải ở cột C, {amount} nằm ở B. Dò mã ở E1 để lấy số bên trái.",
                 {**vals,**{ref.replace('A','C'):s for ref,s in tags.items()},"E1":groups[2]},
                 f"=INDEX({span},MATCH(E1,C{r}:C{r+3},0))",qty[2],
                 "MATCH tìm vị trí khớp chính xác trong C rồi INDEX đọc cùng vị trí ở B.",
                 "Muốn biết riêng số thứ tự của dòng khớp trong vùng dò?",
                 f"=MATCH(E1,C{r}:C{r+3},0)",3,"Vị trí trong vùng được đánh số bắt đầu từ 1.")
    yield lesson("absolute_rate",f"B ghi {amount}, A1 ghi đơn giá tính bằng nghìn đồng. Nhập ở C{r} công thức tiền có thể kéo xuống.",
                 {"A1":n+1,**vals},f"={a}*$A$1",qty[0]*(n+1),
                 f"{a} là lượng của dòng đang tính, còn $A$1 giữ cố định địa chỉ đơn giá.",
                 f"Kéo xuống C{r+1} thì công thức và số tiền là gì?",f"={b}*$A$1",qty[1]*(n+1),
                 f"Tham chiếu đến lượng chuyển thành {b}, đơn giá vẫn lấy từ A1.")
    yield lesson("running_total",f"muốn cột C cộng dồn {amount} từ lần đầu đến dòng đang đứng. Viết công thức ở C{r+1} để kéo xuống.",
                 vals,f"=SUM($B${r}:{b})",sum(qty[:2]),"Đầu vùng được khóa vào lần đầu, cuối vùng đi theo dòng hiện tại.",
                 "Sau khi kéo xuống thêm một dòng, tổng lũy kế thành bao nhiêu?",
                 f"=SUM($B${r}:{c})",sum(qty[:3]),"Vùng cộng dồn dài thêm đúng một ô.")
    yield lesson("weighted",f"hai lô đầu có {amount} ghi ở B, giá mỗi đơn vị ghi ở C. Tính đơn giá bình quân theo lượng của hai lô.",
                 {a:2,b:6,f"C{r}":n,f"C{r+1}":n+4},f"=({a}*C{r}+{b}*C{r+1})/SUM({a}:{b})",n+3,
                 "Lấy tổng tiền của hai lô chia cho tổng lượng.", "Nếu chỉ cần tổng tiền trước khi chia?",
                 f"={a}*C{r}+{b}*C{r+1}",8*n+24,"Mỗi lô đóng góp lượng nhân với đơn giá riêng.")
    yield lesson("count_bound",f"có mấy lượt ghi {amount} từ {n+4} trở lên? Viết công thức đếm.", vals,
                 f'=COUNTIF({span},">={n+4}")',2,"Dấu bằng giữ lại cả lượt chạm ngưỡng.",
                 "Nếu chỉ đếm lượt vượt hẳn ngưỡng?",f'=COUNTIF({span},">{n+4}")',1,
                 f"Chỉ lượt ghi ở {b} còn đạt điều kiện.")
    yield lesson("minmax",f"tính độ chênh giữa lượt có {amount} cao nhất và thấp nhất.",vals,
                 f"=MAX({span})-MIN({span})",max(qty)-min(qty),"Hiệu giữa hai cực trị cho biết khoảng dao động.",
                 "Nếu chỉ xét hai lượt cuối?",f"=MAX({c}:{d})-MIN({c}:{d})",abs(qty[2]-qty[3]),
                 "Cả hai hàm giờ chỉ xét hai ô cuối.")
    yield lesson("nonadjacent",f"lượt thứ nhất và thứ ba thuộc chung một phiếu. Tính riêng tổng {amount} cho phiếu ấy.",
                 vals,f"=SUM({a},{c})",qty[0]+qty[2],"Hai đối số riêng giúp bỏ qua lượt xen giữa.",
                 "Gộp thêm lượt thứ tư nhưng vẫn bỏ lượt thứ hai?",f"=SUM({a},{c}:{d})",sum(qty)-qty[1],
                 f"Lấy ô {a} cùng với vùng hai lượt cuối.")

