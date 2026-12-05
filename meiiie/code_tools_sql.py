"""Relational tasks with a printed fixture, its SQLite result and a Python oracle."""
import re
import sqlite3
from contextlib import closing


def table(name, columns, rows):
    lines = [" | ".join(map(str, row)) for row in (columns, *rows)]
    return name + "\n" + "\n".join(lines)


def render(rows):
    return "\n".join(" | ".join("NULL" if v is None else str(v) for v in row) for row in rows)


def run(tables, sql):
    with closing(sqlite3.connect(":memory:")) as db:
        for fixture in tables.split("\n\n"):
            name, head, *lines = fixture.splitlines()
            cols = head.split(" | ")
            if not all(re.fullmatch("[a-z_]+", s) for s in (name, *cols)):
                raise ValueError(head)
            values = [tuple(int(x) if x.isdecimal() else x for x in line.split(" | ")) for line in lines]
            db.execute(f"CREATE TABLE {name} ({', '.join(cols)})")
            db.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' for _ in cols)})", values)
        db.execute("PRAGMA query_only=ON")
        return db.execute(sql).fetchall()


def cases(i):
    name, unit, ident, group, value, book, title, names = [
        ("don_hang","số kiện","ma_don","ma_kho","so_kien","kho","ten_kho",("Bến Tre","Cà Mau","Hội An")),
        ("hoc_sinh","số buổi trực","ma_hs","ma_lop","buoi_truc","lop","ten_lop",("Mầm","Lá","Chồi")),
        ("sach","số trang","ma_sach","ma_tu","so_trang","tu_sach","ten_tu",("Truyện","Thơ","Ký")),
        ("nhan_vien","số ca","ma_nv","ma_to","so_ca","to_truc","ten_to",("Sáng","Chiều","Đêm")),
        ("phieu_muon","số cuốn","ma_phieu","ma_quay","so_cuon","quay","ten_quay",("Thiếu nhi","Bạn đọc","Lưu động")),
        ("chuyen_xe","số khách","ma_chuyen","ma_tuyen","so_khach","tuyen","ten_tuyen",("Ven hồ","Qua đèo","Ra bến")),
        ("lo_banh","số khay","ma_lo","ma_loai","so_khay","loai_banh","ten_loai",("Bánh dẻo","Bánh in","Bánh nếp")),
        ("buoi_hoc","số tiết","ma_buoi","ma_mon","so_tiet","mon_hoc","ten_mon",("Văn","Nhạc","Vẽ")),
    ][i % 8]
    n = i + 3
    low, high = n, n + 4
    ids = [10*n+j for j in (1,3,4,7,9)]
    ids = ids[i%5:] + ids[:i%5]
    y, w = ids[1], ids[3]
    records = list(zip(ids,[1,2,1,4,2],[low,high,high,n+2,n+1]))
    if i%2:
        records.append((10*n+6,1,n+i%4))
    def matching(predicate):
        return sorted((key,) for key, grp, qty in records if predicate(grp,qty))
    def quantities(grp):
        return [qty for _,g,qty in records if g == grp]
    ranked = sorted(records, key=lambda r: (-r[2],r[0]))
    totals = [(g,sum(quantities(g))) for g in (1,2,4)]
    known = {1:names[0],2:names[1],3:names[2]}
    labels = [(j+1, s) for j,s in enumerate(names)]
    main = table(name,(ident,group,value),records)
    joined = main + "\n\n" + table(book,(group,title),labels)
    def lesson(family, ask, sql, expected, detail, follow, sql2, exp2, why, fixture=main):
        turns = [f"{ask}\n```text\n{fixture}\n```"]
        for query, rows, note in ((sql,expected,detail),(sql2,exp2,why)):
            actual = run(fixture, query)
            if actual != rows:
                raise ValueError((family,query,actual,rows))
            turns.append(f"```sql\n{query};\n```\n{note}\n```text\n{render(actual)}\n```")
            if len(turns) == 2:
                turns.append(follow)
        return family, turns

    def select(fields, tail=""):
        return f"SELECT {fields} FROM {name}" + ("\n"+tail if tail else "")
    yield lesson("inclusive",f"Viết truy vấn lấy {ident} có {unit} từ {high} trở lên, xếp mã tăng dần.",
                 select(ident,f"WHERE {value} >= {high} ORDER BY {ident}"),matching(lambda g,q: q>=high),
                 f"Hai dòng chạm đúng mức {high}.",f"Nếu chỉ cần các mã có {unit} dưới {high}?",
                 select(ident,f"WHERE {value} < {high} ORDER BY {ident}"),matching(lambda g,q: q<high),"Các mã đạt đúng ngưỡng bị loại.")
    order = f"ORDER BY {value} DESC, {ident}"
    yield lesson("tie_break",f"Lấy hai {ident} đứng đầu theo {unit}; nếu hòa thì ưu tiên mã nhỏ.",
                 select(ident,order+" LIMIT 2"),[(row[0],) for row in ranked[:2]],"Cột mã quyết định thứ tự của hai dòng bằng nhau.",
                 "Nếu chỉ chọn một dòng và ưu tiên mã lớn khi hòa?",
                 select(ident,order+" DESC LIMIT 1"),[max(matching(lambda g,q: q==high))],"Mã lớn hơn đứng đầu cặp đồng hạng.")
    grouped = f"GROUP BY {group}"
    yield lesson("group_sum",f"Cộng {unit} riêng từng {group}; trả mã nhóm và tổng theo mã nhóm tăng.",
                 select(f"{group}, SUM({value})",f"{grouped} ORDER BY {group}"),totals,"Mỗi mã nhóm có một dòng tổng.",
                 f"Chỉ xem nhóm mang mã 2 thì viết gọn thế nào?",select(f"SUM({value})",f"WHERE {group} = 2"),
                 [(totals[1][1],)],"Lọc hai dòng của nhóm 2 rồi cộng.")
    yield lesson("having",f"Nhóm theo {group}, chỉ lấy mã có ít nhất hai bản ghi và số bản ghi tương ứng, mã nhỏ trước.",
                 select(f"{group}, COUNT(*)",f"{grouped} HAVING COUNT(*) >= 2 ORDER BY {group}"),[(g,len(quantities(g))) for g in (1,2)],
                 "Điều kiện HAVING xét số dòng sau khi gom nhóm.","Muốn tìm nhóm chỉ có đúng một dòng?",
                 select(group,f"{grouped} HAVING COUNT(*) = 1 ORDER BY {group}"),[(4,)],"Nhóm 4 chỉ xuất hiện một lần.")
    yield lesson("group_mean",f"Tính trung bình {unit} cho nhóm 1. Dùng truy vấn nào?",
                 select(f"AVG({value})",f"WHERE {group} = 1"),[(sum(quantities(1))/len(quantities(1)),)],"Phép lấy trung bình chỉ xét các dòng mang mã nhóm 1.",
                 "Gộp cả nhóm 2 vào phép tính trung bình thì ra bao nhiêu?",
                 select(f"AVG({value})",f"WHERE {group} IN (1, 2)"),[((sum(quantities(1))+sum(quantities(2)))/(len(records)-1),)],
                 "Mỗi bản ghi thuộc hai nhóm này có trọng số ngang nhau.")
    join = f"FROM {name} a INNER JOIN {book} b\nON a.{group} = b.{group}"
    yield lesson("inner_lookup",f"Ghép {ident} với {title}, chỉ lấy mã khớp danh mục và xếp theo {ident}.",
                 f"SELECT a.{ident}, b.{title} {join}\nORDER BY a.{ident}",
                 sorted((k,known[g]) for k,g,_ in records if g in known),
                 f"Mã {w} mang khóa 4, ngoài danh mục.",f"Nếu chỉ cần các mã thuộc {names[1]}?",
                 f"SELECT a.{ident} {join}\nWHERE b.{title} = '{names[1]}' ORDER BY a.{ident}",
                 matching(lambda g,q: g==2),"Tên nhóm nằm ở phía bảng danh mục.",joined)
    left = f"FROM {book} b LEFT JOIN {name} a\nON b.{group} = a.{group}"
    yield lesson("left_count",f"Đếm bản ghi ứng với từng {title}, kể cả mục chưa dùng. Xếp theo mã danh mục.",
                 f"SELECT b.{title}, COUNT(a.{ident}) {left}\nGROUP BY b.{group}, b.{title} ORDER BY b.{group}",
                 [(s,len(quantities(g))) for g,s in labels],f"Đếm cột mã phía bản ghi để {names[2]} nhận số 0.",
                 "Chỉ hiện tên mục còn trống thì lọc ở đâu?",
                 f"SELECT b.{title} {left}\nWHERE a.{ident} IS NULL ORDER BY b.{group}",[(names[2],)],
                 "Dòng chưa ghép được có mã bản ghi NULL.",joined)
    yield lesson("distinct",f"Có những mã {group} nào thực sự xuất hiện? Liệt kê tăng dần, mỗi mã một lần.",
                 select(f"DISTINCT {group}", f"ORDER BY {group}"),[(1,),(2,),(4,)],"DISTINCT gộp các mã trùng nhau.",
                 "Chỉ cần số lượng mã khác nhau?",
                 select(f"COUNT(DISTINCT {group})"),[(3,)],"Các mã 1, 2 và 4 mỗi mã chỉ được đếm một lần.")
    yield lesson("between",f"Tra {ident} có {unit} trong đoạn từ {n+1} đến {n+2}, lấy cả hai đầu, mã nhỏ trước.",
                 select(ident,f"WHERE {value} BETWEEN {n+1} AND {n+2} ORDER BY {ident}"),matching(lambda g,q: n+1<=q<=n+2),
                 "Hai giá trị biên đều thỏa điều kiện.", "Còn các mã nằm ngoài đoạn đó?",
                 select(ident,f"WHERE {value} NOT BETWEEN {n+1} AND {n+2} ORDER BY {ident}"),matching(lambda g,q: not n+1<=q<=n+2),
                 "Các dòng ở hai đầu mút vẫn thuộc đoạn nên bị loại.")
    yield lesson("below_mean",f"Lấy {ident} có {unit} thấp hơn trung bình cả bảng; xếp mã tăng.",
                 select(ident,f"WHERE {value} < (SELECT AVG({value}) FROM {name}) ORDER BY {ident}"),
                 matching(lambda g,q: q*len(records)<sum(r[2] for r in records)),"Truy vấn con tính một mức trung bình chung.", "Nếu chỉ lấy các mã cùng đạt mức cao nhất?",
                 select(ident,f"WHERE {value} = (SELECT MAX({value}) FROM {name}) ORDER BY {ident}"),matching(lambda g,q: q==high),
                 "So với giá trị lớn nhất giữ được cả hai mã đồng hạng.")
    yield lesson("offset",f"Sắp theo {ident} tăng, bỏ bản ghi đầu rồi lấy hai mã kế tiếp.",
                 select(ident,f"ORDER BY {ident} LIMIT 2 OFFSET 1"),[(r[0],) for r in sorted(records)[1:3]],"OFFSET bỏ qua một dòng trước khi lấy hai dòng.",
                 "Trang kế tiếp vẫn dài hai dòng thì bắt đầu ở đâu?",
                 select(ident,f"ORDER BY {ident} LIMIT 2 OFFSET 3"),[(r[0],) for r in sorted(records)[3:5]],"Đã đi qua ba dòng tính cả dòng bỏ đầu tiên.")
    yield lesson("difference",f"Khoảng chênh giữa {unit} lớn nhất và nhỏ nhất trong bảng bằng bao nhiêu? Viết một truy vấn.",
                 select(f"MAX({value}) - MIN({value})"),[(high-low,)],"Hai cực trị được lấy trên toàn bộ bảng.",
                 "Nếu chỉ xét nhóm 2?",select(f"MAX({value}) - MIN({value})",f"WHERE {group} = 2"),
                 [(high-n-1,)],"Hai cực trị giờ chỉ lấy trong nhóm mang mã 2.")
    yield lesson("conjunction",f"Tìm {ident} của nhóm 2 có {unit} lớn hơn {n+1}, theo thứ tự mã.",
                 select(ident,f"WHERE {group} = 2 AND {value} > {n+1} ORDER BY {ident}"),[(y,)],
                 "Cả hai điều kiện phải đúng trên cùng một dòng.", "Đổi sang lấy dòng thỏa ít nhất một điều kiện thì sao?",
                 select(ident,f"WHERE {group} = 2 OR {value} > {n+1} ORDER BY {ident}"),matching(lambda g,q: g==2 or q>n+1),
                 "Mỗi dòng thỏa một hoặc cả hai điều kiện đều xuất hiện một lần.")
    yield lesson("conditional_count",f"Trên một dòng, trả số bản ghi nhóm 1 và số bản ghi còn lại.",
                 select(f"SUM(CASE WHEN {group} = 1 THEN 1 ELSE 0 END),\n       SUM(CASE WHEN {group} <> 1 THEN 1 ELSE 0 END)"),
                 [(len(quantities(1)),len(records)-len(quantities(1)))],"Mỗi bản ghi cộng một đơn vị vào đúng một phía.", "Nếu thay nhóm cần tách thành nhóm 4?",
                 select(f"SUM(CASE WHEN {group} = 4 THEN 1 ELSE 0 END),\n       SUM(CASE WHEN {group} <> 4 THEN 1 ELSE 0 END)"),
                 [(1,len(records)-1)],"Chỉ một bản ghi thuộc nhóm 4.")

