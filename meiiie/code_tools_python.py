"""Small authored Python exercises. Each example has a separate result calculation."""
import ast
import builtins
from contextlib import redirect_stdout
from io import StringIO

SAFE = {name: getattr(builtins, name) for name in
        "print range len sum list dict zip enumerate sorted set tuple".split()}


def execute(code):
    # Only the small instruction set used by these lessons may enter exec.
    tree = ast.parse(code)
    allowed = (ast.Module, ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.If, ast.FunctionDef,
               ast.arguments, ast.arg, ast.Return, ast.Call, ast.Attribute, ast.Name, ast.Constant,
               ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Slice, ast.Subscript, ast.BinOp,
               ast.UnaryOp, ast.Compare, ast.ListComp, ast.comprehension, ast.Load, ast.Store,
               ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.USub, ast.Eq, ast.GtE, ast.Is)
    for node in ast.walk(tree):
        if type(node) not in allowed or isinstance(node, ast.Attribute) and node.attr not in {
                "append", "get", "copy", "pop", "index", "count"}:
            raise ValueError(ast.dump(node))
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError(node.id)
    out = StringIO()
    with redirect_stdout(out):
        exec(compile(tree, "<bài Python>", "exec"), {"__builtins__": SAFE.copy()})
    return out.getvalue().removesuffix("\n")


def block(code):
    return f"```python\n{code}\n```"


def cases(i):
    label, var = [
        ("số vở", "vo"), ("số ghế", "ghe"), ("số trang", "trang"), ("số vé", "ve"),
        ("số bút", "but"), ("số ảnh", "anh"), ("số hộp", "hop"), ("số túi", "tui"),
        ("số tem", "tem"), ("số chai", "chai"), ("số khay", "khay"), ("số cốc", "coc")
    ][i % 12]
    n = i + 2
    a, b, c = n+3, n, 2*n+1
    xs = [a, b, c, b]
    first = f"{var} = {xs}"
    key = ("sen", "trà", "sứ", "tre", "lụa", "mây", "cói", "gốm", "thêu", "đan", "lúa", "chanh")[i % 12]
    def trace(family, ask, code, expected, why, follow, other, second, reason):
        for snippet, value in ((code, expected), (other, second)):
            if execute(snippet) != str(value):
                raise ValueError((family, snippet, value))
        return family, [ask+"\n"+block(code), f"In ra `{expected}`. {why}",
                        follow+"\n"+block(other), f"In ra `{second}`. {reason}"]

    def fix(family, ask, original, observed, repaired, wanted, reason, more, detail):
        for snippet, value in ((original, observed), (repaired, wanted)):
            if execute(snippet) != str(value):
                raise ValueError((family, snippet, value))
        return family, [ask+"\n"+block(original),
                        f"Đoạn cũ in `{observed}`. {reason}\n{block(repaired)}\nSau khi sửa, máy in `{wanted}`.",
                        more, detail]

    code = f"{first}\nchon = {var}[1::2]\nprint(chon)"
    yield trace("stride", f"Bốn lần kiểm kê cho dãy {label} dưới đây. Lát cắt giữ lại những số nào?", code, [b,b],
                "Lát cắt bắt đầu ở chỉ số 1 rồi nhảy sang 3.", "Nếu bắt đầu sớm hơn một ô thì sao?",
                code.replace("[1::2]", "[::2]"), [a,c], "Lần này lấy chỉ số 0 và 2.")
    code = f"{first}\nmoc = {a}\ndu = [x for x in {var} if x >= moc]\nprint(du)"
    yield trace("threshold", f"Lọc {label} theo mốc {a}. Còn những phần tử nào khi in?", code,
                [x for x in xs if x>=a], f"Số bằng {a} cũng qua bộ lọc.", "Hạ mốc xuống đúng mức thấp nhất thì sao?",
                code.replace(f"moc = {a}", f"moc = {b}"), xs, f"Mọi phần tử đều đạt mốc {b}.")
    code = f"{first}\ntong = 0\nfor x in {var}:\n    tong += x % 2\nprint(tong)"
    yield trace("remainders", f"Vòng lặp này cộng gì từ dãy {label}, và cuối cùng in mấy?", code,
                sum(x%2 for x in xs), "Mỗi số lẻ góp một đơn vị, mỗi số chẵn góp 0.", "Đổi số chia thành 3, kết quả còn như cũ chứ?",
                code.replace("% 2", "% 3"), sum(x%3 for x in xs), "Mỗi lượt cộng phần dư khi chia số đang xét cho 3.")
    code = f"gia = {{'{key}': {a}}}\ncu = gia.get('mận', {b})\nprint(cu, len(gia))"
    yield trace("dict_get", "Giá dự phòng có làm bảng giá dài thêm không? Hai số in ra là gì?", code,
                f"{b} 1", "Tra khóa vắng bằng get chỉ trả giá dự phòng.", f"Tra mặt hàng {key} đang có thì sao?",
                code.replace("'mận'",repr(key)), f"{a} 1", "Khóa có sẵn nên máy lấy giá đã lưu.")
    code = f"{first}\ncuoi = {var}.pop()\nprint(cuoi, {var})"
    yield trace("pop", f"Tách lần ghi {label} cuối ra khỏi sổ. Màn hình hiện gì?", code,
                f"{b} {xs[:3]}", "pop vừa trả phần tử cuối vừa rút nó khỏi danh sách.", "Rút phần tử đầu có cùng tác dụng lên độ dài chứ?",
                code.replace("pop()", "pop(0)"), f"{a} {xs[1:]}", "Rút ở đầu cũng làm danh sách ngắn đi một phần tử.")
    positions = ([b,a,c,b], [a,b,b,c], [a,c,b,b])[i%3]
    left, right = [j for j,x in enumerate(positions) if x == b]
    code = f"{var} = {positions}\nvi_tri = {var}.index({b})\nprint(vi_tri)"
    yield trace("first_match", f"Số {b} xuất hiện hai lần. Lệnh tra vị trí in số nào?", code, left,
                "index dừng ở lần gặp đầu, tính từ vị trí 0.", f"Nếu bắt đầu tìm từ chỉ số {left+1}?",
                code.replace(f"index({b})",f"index({b}, {left+1})"), right, "Chỉ số trả về vẫn tính từ đầu danh sách.")
    code = f"{first}\nnhan = list(enumerate({var}, {n}))\nprint(nhan[-1])"
    yield trace("enumerate", f"Đánh số các lần ghi {label} từ {n}. Cặp cuối in thế nào?", code,
                (n+3,b), "Phần đầu của cặp là nhãn, phần sau là số đã ghi.", "Nếu cần xem cặp thứ hai?",
                code.replace("[-1]", "[1]"), (n+1,b), "Cặp thứ hai mang nhãn kế tiếp nhãn đầu.")
    code = f"{first}\nnguoc = {var}[::-1]\nprint(nguoc[:2])"
    yield trace("reverse_prefix", f"Đọc ngược sổ {label} rồi lấy hai lần ghi. Kết quả là gì?", code, [b,c],
                "Hai số ở cuối dãy gốc xuất hiện theo thứ tự ngược.", "Còn hai số cuối của dãy đảo?",
                code.replace("[:2]", "[-2:]"), [b,a], "Chúng ứng với phần tử thứ hai rồi phần tử đầu của sổ gốc.")
    code = f"{first}\nbac = sorted({var})\nprint(bac[-2])"
    yield trace("rank_repeat", f"Xếp {label} tăng dần. Phần tử áp chót là số nào?", code, sorted(xs)[-2],
                "Hai lần ghi giống nhau vẫn chiếm hai chỗ.", "Nếu chỉ giữ các mức khác nhau rồi lấy mức thấp nhất?",
                code.replace(f"sorted({var})",f"sorted(set({var}))").replace("[-2]", "[0]"), b, "Mức thấp nhất đứng đầu sau khi sắp xếp.")
    code = f"nhom = ['{key}', 'đào', 'ổi']\nluong = [{a}, {b}]\ncap = list(zip(nhom, luong))\nprint(cap)"
    yield trace("zip_short", "Ghép tên với lượng tồn như dưới đây, có mấy cặp và gồm những cặp nào?", code,
                [(key,a),("đào",b)], "Dãy lượng tồn hết trước nên tên cuối chưa có cặp.", "Bổ sung lượng tồn cho tên cuối thì danh sách đổi ra sao?",
                code.replace(str([a,b]),str([a,b,c])), [(key,a),("đào",b),("ổi",c)], "Tên cuối đã có lượng tồn tương ứng.")
    code = f"{first}\nban = {var}\nban.append({c})\nprint({var})"
    yield fix("alias", f"Cần giữ nguyên dãy {label} ban đầu. Dòng nào khiến việc thêm vào bản phụ làm đổi dãy gốc?",
              code, xs+[c], code.replace(f"ban = {var}",f"ban = {var}.copy()"), xs,
              "Dòng 2 gán hai tên cho cùng danh sách. Sao chép ngay ở đó.", "Với dãy toàn số này, sửa một ô của bản sao thì sao?",
              "Hai danh sách có các ô riêng. Gán số mới vào một ô của bản sao vẫn giữ được số cũ trong dãy gốc.")
    code = f"tong = 0\nfor so in range(1, {n}):\n    tong += so\nprint(tong)"
    yield fix("range_end",f"Muốn cộng cả số {n}. Vì sao tổng đang in bị thiếu?",code,n*(n-1)//2,
              code.replace(f"1, {n}", f"1, {n+1}"),n*(n+1)//2,
              f"Cận phải ở dòng 2 bị loại nên vòng lặp dừng ở {n-1}.", f"Đổi cận trái từ 1 sang 0 có bù được số {n} không?",
              f"Thêm số 0 chỉ thêm một lượt cộng 0. Muốn tính cả {n} vẫn phải chỉnh cận phải.")
    code = f"def ghi(x, so=[]):\n    so.append(x)\n    return so\nghi({a})\nprint(ghi({b}))"
    repaired = f"def ghi(x, so=None):\n    if so is None: so = []\n    so.append(x)\n    return so\nghi({a})\nprint(ghi({b}))"
    yield fix("default_list",f"Hai phiếu ghi {label} phải độc lập. Vì sao phiếu thứ hai dính cả số của phiếu trước?",
              code,[a,b],repaired,[b],"Danh sách mặc định ở dòng 1 được dùng lại. Tạo danh sách trong thân hàm khi thiếu đối số.",
              "Muốn ghi tiếp lên cùng một phiếu có được không?", "Được. Truyền cùng một danh sách vào đối số thứ hai trong hai lần gọi.")
    code = f"{first}\ntong = 0\nfor x in {var}:\n    tong = x\nprint(tong)"
    yield fix("reset_accumulator",f"Cần tổng {label} sau bốn lượt ghi. Chỗ nào đang làm mất số cũ?",code,b,
              code.replace("tong = x","tong += x"),sum(xs),"Dòng 4 ghi đè tổng của các lượt trước. Đổi phép gán thành phép cộng dồn.",
              "Nếu sổ chưa có lần ghi nào thì bản sửa in gì?", "Tổng vẫn bằng 0 vì vòng lặp chưa chạy lượt nào.")
    code = f"{first}\nnhom = [{var}] * 2\nnhom[0].append({a})\nprint(nhom[1])"
    yield fix("shared_inner",f"Hai tổ có cùng {label} ban đầu. Vì sao ghi thêm cho tổ đầu lại hiện ở tổ sau?",code,xs+[a],
              code.replace(f"[{var}] * 2",f"[{var}.copy(), {var}.copy()]"),xs,
              "Dòng 2 lặp lại tham chiếu đến cùng một danh sách con. Mỗi tổ cần một bản sao riêng.",
              "Hai tổ vẫn có thể có cùng số lượng sau khi sao chép chứ?", "Có. Nội dung ban đầu bằng nhau, nhưng thêm vào sổ của tổ đầu chỉ đổi sổ đó.")
    code = f"{first}\nlich = {var}[1:3]\nlich[0] = {c}\nprint({var}[1], lich[0])"
    yield trace("slice_copy", f"Tôi chép hai lần ghi {label} sang danh sách phụ rồi sửa ô đầu. Hai số nào xuất hiện?", code, f"{b} {c}",
                "Lát cắt tạo danh sách mới, còn ô thứ hai của sổ gốc giữ số cũ.", "Nếu ghi ngược từ đoạn đã sửa vào sổ gốc?",
                code.replace("print(",f"{var}[1:3] = lich\nprint("), f"{c} {c}", "Phép gán lát cắt thay trực tiếp hai ô trong sổ gốc.")

