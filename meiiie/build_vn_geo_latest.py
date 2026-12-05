"""Build the dated Vietnamese geography curriculum from the cited Markdown tables, on CPU."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from unicodedata import normalize

from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS, overlaps_eval
from meiiie.eval_vn import vietnamese_ai_slop_hits


ROOT = Path(__file__).resolve().parents[1]
VERSION = "vn_geo_2025_2026_v1"
REFERENCE = ROOT / "research/14_vn_geography_2025_2026_facts.md"
OUT = ROOT / "assets/astra_curriculum"
TAG = "<|hoithoai|>"
FROZEN = {
    "benchmarks/vmlu_valid.jsonl": 744,
    "benchmarks/harness_heldout_v2.jsonl": 25,
    "benchmarks/multiturn_eval_v1.jsonl": 17,
    "eval_prompts/vn_eval_v1.jsonl": 24,
    "benchmarks/blind_ab_100_v1.jsonl": 140,
}
# Each eligible family has two questions. Reserve whole relations before packing.
EVAL_FAMILIES = {"center": 4, "region": 4, "code": 1, "river": 4, "island": 3,
                 "heritage": 3, "mountain": 1}


def digest(data):
    return sha256(data).hexdigest()


def stable(text):
    return digest(f"{VERSION}/{text}".encode())


def cited_table(doc, header):
    lines = doc.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {header} |"))
    result = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        result.append([cell.strip() for cell in line.strip("|").split("|")])
    return result


def listing(value):
    first, sep, last = value.rpartition(", ")
    return f"{first} và {last}" if sep else value


def mid(text):
    """Lowercase a common noun after a preposition without changing a proper name."""
    return re.sub(r"^(Sông|Đặc khu|Đô thị|Thánh địa|Quần thể|Thành nhà|Vườn|Khu|Vịnh)\b",
                  lambda m: m[0].lower(), text)


def make_rows(doc):
    rows = []

    def add(topic, subject, evidence, question, answer, repair=False):
        rows.append({"domain_tag": TAG, "source": f"{VERSION}/{topic}",
                     "family_id": f"{topic}/{subject}", "evidence": evidence,
                     "task": "premise_repair" if repair else "factual",
                     "messages": [{"role": "user", "content": question},
                                  {"role": "assistant", "content": answer}]})

    units = cited_table(doc, "Mã")
    names = {r[1] for r in units}
    predecessors = [old for r in units for old in r[3].split(", ")]
    assert len(units) == len(names) == len({r[0] for r in units}) == 34
    assert len(predecessors) == len(set(predecessors)) == 63
    assert Counter(r[2] for r in units) == {"TP": 6, "Tỉnh": 28}
    assert Counter(r[7] for r in units) == {"Bắc Bộ": 15, "Trung Bộ": 11, "Nam Bộ": 8}
    merged = {r[1] for r in units if ", " in r[3]}
    assert len(merged) == 23

    for i, (code, name, kind, parents, seat, office, region, broad, directory) in enumerate(units):
        src = "202/2025/QH15, Điều 1"
        title = name if name.startswith("Thành phố ") else ("thành phố " if kind == "TP" else "tỉnh ") + name
        old = parents.split(", ")
        if name in merged:
            add("merger", name, src,
                f"Những địa phương nào hợp thành {title} trong đợt sắp xếp tháng 6/2025?",
                f"{listing(parents)} hợp thành {title} mới.")
            for former in old:
                if former != name:
                    add("merger", name, src, f"Địa bàn tỉnh {former} cũ thuộc tỉnh, thành nào vào tháng 7/2025?",
                        f"Sau sắp xếp, địa bàn {former} thuộc {title}.")
            if len(old) == 3:
                add("merger", name, src,
                    f"Mình ghi {name} mới chỉ gồm {old[0]} và {name} cũ. Danh sách này đủ chưa?",
                    f"Còn thiếu {old[1]}. Ba đơn vị hợp nhất năm 2025 là {listing(parents)}.", True)
            else:
                add("merger", name, src,
                    f"Tháng 7/2025 vẫn đếm {old[0]} và {name} thành hai đơn vị cấp tỉnh riêng được chứ?"
                    if old[0] != name else f"Tháng 7/2025 còn tính riêng {old[1]} và {name} ở cấp tỉnh không?",
                    f"Hai địa phương đã hợp nhất thành {title} trong tháng 6/2025.", True)
        else:
            add("merger", name, src, f"Trong đợt sắp xếp cấp tỉnh tháng 6/2025, {name} nhập với địa phương nào?",
                f"{name} thuộc nhóm 11 đơn vị giữ nguyên địa giới cấp tỉnh trong đợt này.")

        center_src = re.search(r"\((https://[^)]+)\)", directory)[1]
        center_questions = [
            f"Trung tâm chính trị và hành chính của {name} sau đợt sắp xếp năm 2025 nằm ở khu vực nào?",
            f"Trên bản đồ sau tháng 6/2025, nên đánh dấu trung tâm hành chính của {name} ở đâu?",
            f"Muốn tìm nơi đặt cơ quan hành chính cấp tỉnh của {name}, mình nên nhìn vào khu vực nào?",
        ]
        add("center", name, center_src, center_questions[i % 3],
            f"Trung tâm đặt ở khu vực {seat}. Trụ sở UBND ở {office}.")
        add("center", name, center_src,
            f"Danh bạ Chính phủ ghi trụ sở UBND cấp tỉnh của {name} ở đâu?",
            f"Trụ sở UBND ở {office}, thuộc {name}.")

        plan = "252/2025/QH15, Điều 1 khoản 2 điểm a"
        wrong = {"Bắc Bộ": "Trung Bộ", "Trung Bộ": "Bắc Bộ", "Nam Bộ": "Trung Bộ"}[broad]
        add("region", name, plan, f"Trong quy hoạch tổng thể điều chỉnh cuối năm 2025, {name} thuộc vùng nào?",
            f"{name} thuộc vùng {region}.")
        if i % 2:
            add("region", name, plan, f"Xếp {name} vào {wrong} trên bản đồ ba miền có đúng không?",
                f"{name} nằm ở {broad}. Trong quy hoạch, địa phương này thuộc vùng {region}.", True)
        else:
            add("region", name, plan, f"Nếu chia Việt Nam thành Bắc Bộ, Trung Bộ và Nam Bộ thì {name} ở miền nào?",
                f"{name} nằm ở {broad}.")
        add("code", name, "19/2025/QĐ-TTg, Phụ lục I",
            f"Mã đơn vị hành chính cấp tỉnh của {name} trong danh mục tháng 7/2025 là bao nhiêu?",
            f"{name} có mã {code}.")
        add("code", name, "19/2025/QĐ-TTg, Phụ lục I",
            f"Trong bảng mã hành chính tháng 7/2025, mã cấp tỉnh {code} ứng với địa phương nào?",
            f"Mã {code} là mã của {title}.")

    borders = cited_table(doc, "Địa phương")
    assert {r[0] for r in borders} == merged
    for name, neighbors, abroad, sea in borders:
        local = neighbors.split(", ")
        assert set(local) <= names - {name}
        src = "202/2025/QH15, Điều 1"
        add("boundary", name, src, f"Theo địa giới tháng 6/2025, {name} giáp những tỉnh, thành nào trong nước?",
            f"{name} giáp {listing(neighbors)}.")
        if abroad != "—":
            add("boundary", name, src, f"Sau sắp xếp năm 2025, biên giới đất liền của {name} tiếp giáp nước nào?",
                f"{name} có biên giới đất liền với {listing(abroad)}.")
        if sea == "Có":
            add("boundary", name, src, f"Theo ranh giới mới năm 2025, {name} có giáp biển không?",
                f"Có. Địa giới của {name} tiếp giáp Biển Đông.")
        else:
            add("boundary", name, src, f"Nếu tô màu các địa phương ven biển trên bản đồ tháng 7/2025 thì có tô {name} không?",
                f"{name} nằm trong đất liền nên không thuộc nhóm ven biển.")

    rivers = cited_table(doc, "Sông, suối")
    # Several unrelated rivers have the same local name (notably the Hiếu).
    river_context = {"Sông Hiếu": " ở Nghệ An", "Sông Chò": " ở Khánh Hòa",
                     "Sông Giềng": " trong lưu vực sông Dinh",
                     "Sông Pha": " trong lưu vực sông Cái Phan Rang"}
    for i, (river, into, basin) in enumerate(rivers):
        src = "205/QĐ-TTg ngày 31/01/2026, danh mục lưu vực sông"
        stream = mid(river) + river_context.get(river, "")
        add("river", river, src, [
            f"Nước {stream} đổ vào sông nào?",
            f"Từ {stream}, nước chảy tiếp vào dòng sông nào?",
            f"Dòng nào nhận nước từ {stream}?",
        ][i % 3], f"{river} đổ vào {mid(into)}.")
        add("river", river, src,
            f"Theo danh mục năm 2026, phần lưu vực {mid(river)} trên đất Việt Nam thuộc địa bàn nào?"
            if river not in river_context else
            f"Lưu vực {mid(river)} đổ vào {mid(into)} nằm trên địa bàn nào theo danh mục năm 2026?",
            f"Phần lưu vực này nằm trên địa bàn {listing(basin)}.")

    islands = cited_table(doc, "Đặc khu tháng 7/2025")
    assert len(islands) == len({r[0] for r in islands}) == 13
    for island, parent in islands:
        src = {"Hoàng Sa": "1659/NQ-UBTVQH15, Điều 1 khoản 92",
               "Trường Sa": "1667/NQ-UBTVQH15, Điều 1 khoản 65"}.get(island, "19/2025/QĐ-TTg, Phụ lục II")
        add("island", island, src,
            f"Trên bản đồ hành chính Việt Nam tháng 7/2025, đặc khu {island} trực thuộc địa phương nào?",
            f"Đặc khu {island} trực thuộc {parent}.")
        add("island", island, src, f"Trong mô hình hai cấp, {island} là một huyện của {parent} phải không?",
            f"{island} là đặc khu cấp xã trực thuộc {parent} từ tháng 7/2025.", True)
        if island == "Hoàng Sa":
            add("island", island, src, "Nghị quyết 1659 năm 2025 lập đặc khu nào trên toàn bộ địa bàn huyện Hoàng Sa cũ?",
                "Đó là đặc khu Hoàng Sa thuộc thành phố Đà Nẵng.")
        if island == "Trường Sa":
            add("island", island, src, "Ba đơn vị nào hợp thành đặc khu Trường Sa trong đợt sắp xếp năm 2025?",
                "Đặc khu Trường Sa được lập từ thị trấn Trường Sa, xã Song Tử Tây và xã Sinh Tồn.")

    heritage = cited_table(doc, "Di sản")
    assert len(heritage) == 9
    for site, location, dates in heritage:
        year = dates.split()[0]
        add("heritage", site, "UNESCO World Heritage List, Viet Nam",
            f"UNESCO ghi danh di sản {mid(site)} lần đầu vào năm nào?",
            f"UNESCO ghi danh lần đầu năm {year}." if year not in {"1994", "2003"}
            else ("Vịnh Hạ Long được ghi danh năm 1994. Quần đảo Cát Bà được bổ sung năm 2023."
                  if year == "1994" else "Phong Nha – Kẻ Bàng được ghi danh năm 2003. Hin Nam Nô của Lào được bổ sung năm 2025."))
        if year == "2003":
            answer = "Phong Nha – Kẻ Bàng thuộc Quảng Trị của Việt Nam. Hin Nam Nô nằm bên Lào."
        else:
            answer = f"Di sản nằm trên địa bàn {listing(location)}."
        add("heritage", site, "UNESCO World Heritage List, Viet Nam + 202/2025/QH15",
            f"Sau đợt sắp xếp năm 2025, di sản {mid(site)} nằm ở đâu?", answer)

    for topic, subject, source, question, answer, repair in CURATED:
        add(topic, subject, source, question, answer, repair)
    provinces = ", ".join(r[1] for r in units if r[2] == "Tỉnh")
    add("timeline", "national", "19/2025/QĐ-TTg, Phụ lục I",
        "Bỏ sáu thành phố trực thuộc trung ương ra, danh sách 28 tỉnh tháng 7/2025 gồm những tỉnh nào?",
        f"Theo thứ tự mã hành chính, 28 tỉnh là {listing(provinces)}.")
    return rows


# Questions about changes over time need explicit dates on both sides of the transition.
CURATED = [
    ("merger", "Tây Ninh", "202/2025/QH15, Điều 1 khoản 18 và 21",
     "Long An và Tiền Giang cũ cùng nhập vào Tây Ninh trong năm 2025 phải không?",
     "Long An hợp nhất với Tây Ninh. Tiền Giang hợp nhất với Đồng Tháp.", True),
    ("merger", "Quảng Ngãi", "202/2025/QH15, Điều 1 khoản 11 và 12",
     "Có phải Kon Tum nhập với Gia Lai vì cả hai tỉnh cũ đều ở Tây Nguyên?",
     "Năm 2025, Kon Tum hợp nhất với Quảng Ngãi. Gia Lai hợp nhất với Bình Định.", True),
    ("boundary", "Đắk Lắk", "202/2025/QH15, Điều 1 khoản 15",
     "Vì sao bản đồ năm 2024 vẽ Đắk Lắk ở trong đất liền mà bản đồ năm 2025 lại vẽ tỉnh này giáp biển?",
     "Địa giới tỉnh đã thay đổi. Năm 2025, Đắk Lắk hợp nhất với tỉnh ven biển Phú Yên nên tỉnh mới có bờ biển.", False),
    ("mountain", "bach_ma", "Cục Bảo tồn thiên nhiên và Đa dạng sinh học, Vườn quốc gia Bạch Mã",
     "Núi Bạch Mã nằm ở đoạn nào của dãy Trường Sơn?",
     "Bạch Mã nằm ở phần cuối của dãy Trường Sơn Bắc, nơi núi vươn ra gần biển.", False),
    ("mountain", "ngu_hanh_son", "Trung tâm Văn hóa – Điện ảnh Đà Nẵng, Di tích danh thắng Ngũ Hành Sơn",
     "Nghe tên Ngũ Hành Sơn, mình tưởng danh thắng ở Đà Nẵng này có đúng năm ngọn núi. Đếm như vậy đã đủ chưa?",
     "Ở đây có sáu ngọn núi đá vôi. Riêng Hỏa Sơn gồm hai ngọn là Dương Hỏa Sơn và Âm Hỏa Sơn.", True),
    ("mountain", "ngu_hanh_son", "Trung tâm Văn hóa – Điện ảnh Đà Nẵng, Di tích danh thắng Ngũ Hành Sơn",
     "Ngoài hai ngọn Hỏa Sơn, Ngũ Hành Sơn ở Đà Nẵng còn những ngọn núi nào?",
     "Bốn ngọn còn lại là Kim Sơn, Mộc Sơn, Thủy Sơn và Thổ Sơn.", False),
    ("island", "Phú Quốc", "UBND đặc khu Phú Quốc, Vị trí chiến lược và điều kiện tự nhiên",
     "Đảo Phú Quốc nằm trong vịnh nào ở phía tây nam Việt Nam?",
     "Đảo Phú Quốc nằm trong vịnh Thái Lan.", False),
    ("island", "Lý Sơn", "UBND đặc khu Lý Sơn, Báo cáo phổ cập giáo dục năm 2025",
     "Hai đảo có dân cư ở Lý Sơn thường được gọi là gì?",
     "Đó là Đảo Lớn và Đảo Bé.", False),
    ("timeline", "national", "175/2024/QH15 + 202/2025/QH15",
     "Cuối năm 2024, con số 63 trên bản đồ hành chính Việt Nam gồm những loại đơn vị nào?",
     "Lúc đó Việt Nam có 58 tỉnh và 5 thành phố trực thuộc trung ương.", False),
    ("timeline", "national", "175/2024/QH15",
     "Ngày 1/1/2025, việc thành lập thành phố Huế có làm cả nước tăng lên 64 tỉnh, thành không?",
     "Tổng số vẫn là 63. Thành phố Huế trực thuộc trung ương được thành lập trên toàn bộ địa bàn tỉnh Thừa Thiên Huế.", True),
    ("timeline", "national", "175/2024/QH15 + 202/2025/QH15",
     "Bản đồ tháng 3/2025 ghi 63 tỉnh, thành, trong đó có 6 thành phố trực thuộc trung ương. Con số này đúng với thời điểm đó chứ?",
     "Đúng. Từ đầu tháng 1 đến trước ngày 12/6/2025, Việt Nam có 57 tỉnh và 6 thành phố trực thuộc trung ương.", False),
    ("timeline", "national", "202/2025/QH15, Điều 1–2",
     "Bản đồ mình dùng còn ghi 63 tỉnh, thành. Đến tháng 7/2025 còn dùng được con số ấy không?",
     "Đó là con số trước ngày 12/6/2025. Sang tháng 7/2025, cả nước có 34 đơn vị cấp tỉnh, gồm 28 tỉnh và 6 thành phố trực thuộc trung ương.", True),
    ("timeline", "national", "202/2025/QH15, Điều 1–2",
     "Ngày Quốc hội quyết định sắp xếp cấp tỉnh và ngày chính quyền các tỉnh mới hoạt động có trùng nhau không?",
     "Quốc hội thông qua Nghị quyết 202 ngày 12/6/2025 và nghị quyết có hiệu lực ngay hôm đó. Chính quyền ở các địa phương mới bắt đầu hoạt động ngày 1/7/2025.", False),
    ("timeline", "national", "202/2025/QH15, Điều 1 khoản 24",
     "Vì sao 52 đơn vị cấp tỉnh tham gia sắp xếp mà kết quả cuối cùng lại là 34 đơn vị?",
     "52 đơn vị hợp thành 23 tỉnh, thành mới. Cộng thêm 11 địa phương giữ nguyên thì cả nước có 34 đơn vị cấp tỉnh.", False),
    ("timeline", "national", "202/2025/QH15, Điều 1 khoản 24",
     "Có phải cả 34 tỉnh, thành đều được hình thành do sáp nhập năm 2025?",
     "Có 23 đơn vị hình thành sau sáp nhập, gồm 19 tỉnh và 4 thành phố. Mười một địa phương còn lại giữ nguyên địa giới cấp tỉnh.", True),
    ("timeline", "national", "202/2025/QH15 + 19/2025/QĐ-TTg",
     "Sáu thành phố trực thuộc trung ương vào tháng 7/2025 là những thành phố nào?",
     "Sáu thành phố là Hà Nội, Hải Phòng, Huế, Đà Nẵng, Thành phố Hồ Chí Minh và Cần Thơ.", False),
    ("timeline", "national", "202/2025/QH15, Điều 1 khoản 24",
     "Những địa phương nào giữ nguyên địa giới cấp tỉnh trong đợt sắp xếp tháng 6/2025?",
     "Chín tỉnh là Cao Bằng, Điện Biên, Lai Châu, Sơn La, Lạng Sơn, Quảng Ninh, Thanh Hóa, Nghệ An và Hà Tĩnh. Hai thành phố là Hà Nội và Huế.", False),
    ("timeline", "national", "175/2024/QH15, Điều 1–2",
     "Huế lên thành phố trực thuộc trung ương cùng ngày chính quyền hai cấp đi vào hoạt động phải không?",
     "Huế trở thành thành phố trực thuộc trung ương từ ngày 1/1/2025, sớm hơn sáu tháng so với ngày 1/7/2025.", True),
    ("timeline", "national", "175/2024/QH15, Điều 1",
     "Trên bản đồ năm 2024 còn tên tỉnh Thừa Thiên Huế. Đến năm 2025 địa bàn ấy mang tên gì ở cấp tỉnh?",
     "Từ ngày 1/1/2025, toàn bộ địa bàn tỉnh Thừa Thiên Huế trở thành thành phố Huế trực thuộc trung ương.", False),
    ("government", "two_tiers", "203/2025/QH15, Điều 2 + Luật 72/2025/QH15, Điều 1",
     "Khi bỏ cấp huyện từ tháng 7/2025, Việt Nam còn những cấp hành chính địa phương nào?",
     "Còn cấp tỉnh và cấp xã. Xã, phường và đặc khu trực thuộc tỉnh hoặc thành phố trực thuộc trung ương.", False),
    ("government", "two_tiers", "203/2025/QH15, Điều 2",
     "Cấp huyện kết thúc hoạt động trên cả nước từ ngày nghị quyết sắp xếp cấp tỉnh được thông qua phải không?",
     "Cấp huyện kết thúc hoạt động từ ngày 1/7/2025. Ngày 12/6/2025 là mốc Quốc hội thông qua nghị quyết sắp xếp cấp tỉnh.", True),
    ("government", "two_tiers", "Luật 72/2025/QH15, Điều 1",
     "Đặc khu trong mô hình chính quyền hai cấp năm 2025 ngang cấp với xã hay tỉnh?",
     "Đặc khu là đơn vị cấp xã, cùng cấp với xã và phường.", False),
    ("government", "two_tiers", "Luật 72/2025/QH15, Điều 1 và 51",
     "Sau ngày 1/7/2025, phường vẫn qua quận rồi mới đến cấp thành phố trực thuộc trung ương phải không?",
     "Phường trực thuộc cấp tỉnh. Từ ngày 1/7/2025, cấp huyện, trong đó có quận, đã kết thúc hoạt động.", True),
    ("timeline", "national", "30/2026/QH16, Điều 1–2",
     "Đồng Nai trở thành thành phố trực thuộc trung ương từ ngày nào? Lúc ấy có nhập thêm tỉnh nào không?",
     "Thành phố Đồng Nai được thành lập từ ngày 30/4/2026 trên toàn bộ địa bàn tỉnh Đồng Nai. Đợt này không nhập thêm tỉnh nào.", False),
    ("timeline", "national", "30/2026/QH16 + 202/2025/QH15",
     "Tháng 5/2026, Việt Nam có bao nhiêu tỉnh và bao nhiêu thành phố trực thuộc trung ương?",
     "Lúc đó cả nước có 27 tỉnh và 7 thành phố trực thuộc trung ương. Đồng Nai là thành phố thứ bảy.", False),
    ("timeline", "national", "36/2026/QH16, Điều 1–2",
     "Trước và sau ngày 1/9/2026, cách gọi Quảng Ninh ở cấp tỉnh thay đổi thế nào?",
     "Trước mốc đó là tỉnh Quảng Ninh. Từ ngày 1/9/2026, toàn bộ địa bàn tỉnh trở thành thành phố Quảng Ninh trực thuộc trung ương.", False),
    ("timeline", "national", "36/2026/QH16 + 39/2026/QH16",
     "Ngày 10/9/2026, cả nước đã có chín thành phố trực thuộc trung ương chưa?",
     "Ngày đó cả nước có tám thành phố trực thuộc trung ương và 26 tỉnh. Bắc Ninh trở thành thành phố thứ chín vào ngày 20/9/2026.", True),
    ("timeline", "national", "39/2026/QH16, Điều 1–2",
     "Bắc Ninh sau khi hợp nhất với Bắc Giang năm 2025 đã là thành phố trực thuộc trung ương ngay chưa?",
     "Sau đợt hợp nhất năm 2025, Bắc Ninh vẫn là tỉnh. Thành phố Bắc Ninh trực thuộc trung ương được thành lập từ ngày 20/9/2026.", True),
    ("timeline", "national", "30/2026/QH16 + 36/2026/QH16 + 39/2026/QH16",
     "Đến ngày 2/12/2026, có còn đúng là cả nước có 28 tỉnh và sáu thành phố trực thuộc trung ương?",
     "Đó là cơ cấu sau sắp xếp năm 2025. Đến ngày 2/12/2026, Việt Nam có 25 tỉnh và 9 thành phố trực thuộc trung ương, tổng cộng vẫn là 34.", True),
    ("timeline", "national", "30/2026/QH16 + 36/2026/QH16 + 39/2026/QH16",
     "Kể tên các thành phố trực thuộc trung ương của Việt Nam tính đến đầu tháng 12/2026.",
     "Chín thành phố là Hà Nội, Hải Phòng, Huế, Đà Nẵng, Thành phố Hồ Chí Minh, Cần Thơ, Đồng Nai, Quảng Ninh và Bắc Ninh.", False),
    ("mountain", "hoang_lien", "Cục Bảo tồn thiên nhiên và Đa dạng sinh học, Vườn quốc gia Hoàng Liên",
     "Vườn quốc gia Hoàng Liên trải trên địa bàn những tỉnh nào ở Tây Bắc?",
     "Vườn quốc gia Hoàng Liên nằm trên địa bàn hai tỉnh Lào Cai và Lai Châu.", False),
    ("mountain", "hoang_lien", "Kho dữ liệu Văn hóa số quốc gia, Vườn quốc gia Hoàng Liên",
     "Dãy núi có vườn quốc gia Hoàng Liên mang tên gì?",
     "Vườn quốc gia này nằm trên dãy Hoàng Liên Sơn.", False),
    ("mountain", "ba_den", "Ban quản lý Khu du lịch quốc gia Núi Bà Đen",
     "Ngọn núi nào ở Tây Ninh cao nhất Nam Bộ?",
     "Đó là núi Bà Đen, cao 986 mét.", False),
    ("mountain", "ba_den", "Ban quản lý Khu du lịch quốc gia Núi Bà Đen",
     "Núi Bà Đen ở miền Nam có cao hơn một nghìn mét không?",
     "Đỉnh Bà Đen cao 986 mét, thấp hơn mốc một nghìn mét 14 mét.", False),
    ("river_system", "mekong", "Bộ Nông nghiệp và Môi trường, quy hoạch thủy lợi lưu vực sông Cửu Long",
     "Hai nhánh chính của sông Mê Công chảy vào vùng đồng bằng ở Nam Bộ có tên gì?",
     "Đó là sông Tiền và sông Hậu.", False),
    ("heritage", "Vườn quốc gia Phong Nha – Kẻ Bàng và Vườn quốc gia Hin Nam Nô", "UNESCO 47 COM 8B.6",
     "Phần di sản được bổ sung vào Phong Nha – Kẻ Bàng năm 2025 cũng nằm ở Việt Nam phải không?",
     "Phần được bổ sung là vườn quốc gia Hin Nam Nô ở Lào. Từ năm 2025, di sản trải trên cả hai nước.", True),
]


def load_benchmarks():
    suites = {}
    for relative, count in FROZEN.items():
        path = ROOT / "assets" / relative
        prompts = []
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            texts = [item[k] for k in ("prompt", "question") if k in item] + item.get("turns", [])
            assert texts and all(isinstance(s, str) and s.strip() for s in texts), path
            prompts.extend(texts)
        assert len(prompts) == count, (relative, len(prompts), count)
        suites[path.name] = prompts
    assert len(IDENTITY_EVAL_PROMPTS) == 8
    suites["IDENTITY_EVAL_PROMPTS"] = list(IDENTITY_EVAL_PROMPTS)
    return suites


def split_families(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family_id"]].append(row)
    held = set()
    for topic, count in EVAL_FAMILIES.items():
        eligible = [family for family, members in groups.items()
                    if family.startswith(topic + "/") and len(members) == 2]
        assert len(eligible) >= count
        held.update(sorted(eligible, key=stable)[:count])
    splits = {"train": [], "eval": []}
    for family, members in groups.items():
        splits["eval" if family in held else "train"].extend(members)
    for batch in splits.values():
        batch.sort(key=lambda r: stable(r["messages"][0]["content"]))
    return splits


def audit(splits, suites):
    keys = {}
    families = {}
    counts = {}
    overlaps = Counter({name: 0 for name in suites})
    slop = 0
    for split, batch in splits.items():
        keys[split] = set()
        families[split] = set()
        categories = Counter()
        for row in batch:
            q, a = row["messages"]
            assert row["domain_tag"] == TAG and (q["role"], a["role"]) == ("user", "assistant")
            question, answer = q["content"], a["content"]
            key = re.sub(r"[^\w]+", " ", question.casefold()).strip()
            assert key not in keys[split], question
            keys[split].add(key)
            families[split].add(row["family_id"])
            categories[row["source"].split("/")[-1]] += 1
            assert all(t == normalize("NFC", t).strip() and "\n" not in t for t in (question, answer))
            assert answer.endswith(".") and 1 <= len(re.findall(r"[.!?]+", answer)) <= 3, answer
            hits = vietnamese_ai_slop_hits(answer)
            assert hits == 0, answer
            slop += hits
            for name, prompts in suites.items():
                hit = any(overlaps_eval(t, prompts) for t in (question, answer, question + " " + answer))
                overlaps[name] += hit
                assert not hit, (name, row["family_id"], question)
        counts[split] = {"rows": len(batch), "families": len(families[split]),
                         "premise_repairs": sum(r["task"] == "premise_repair" for r in batch),
                         "by_topic": dict(sorted(categories.items()))}
    assert 400 <= len(splits["train"]) <= 600 and len(splits["eval"]) == 40
    shared_keys = keys["train"] & keys["eval"]
    shared_families = families["train"] & families["eval"]
    assert not shared_keys and not shared_families
    eval_prompts = [r["messages"][0]["content"] for r in splits["eval"]]
    assert not any(overlaps_eval(r["messages"][0]["content"], eval_prompts) for r in splits["train"])
    return {"version": VERSION, "facts_as_of": "2026-12-02", **counts,
            "frozen_prompts": {name: len(prompts) for name, prompts in suites.items()},
            "frozen_prompts_total": sum(map(len, suites.values())),
            "frozen_overlapping_rows": dict(overlaps),
            "assistant_ai_slop_hits": slop, "train_eval_shared_families": len(shared_families),
            "train_eval_shared_normalized_prompts": len(shared_keys),
            "train_eval_overlaps_eval_prompt_hits": 0}


def build():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all curriculum checks.")
    source = REFERENCE.read_bytes()
    splits = split_families(make_rows(source.decode("utf-8")))
    benchmarks = load_benchmarks()
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        stage = Path(temp)
        files = {}
        reopened = {}
        for split, rows in splits.items():
            name = ("" if split == "train" else "eval_") + VERSION + ".jsonl"
            payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
            (stage / name).write_bytes(payload)
            files[name] = digest(payload)
            reopened[split] = [json.loads(line) for line in (stage / name).read_bytes().splitlines()]
        manifest = audit(reopened, benchmarks)
        manifest.update(reference_sha256=digest(source), files_sha256=files)
        manifest_name = VERSION + "_manifest.json"
        rendered = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        (stage / manifest_name).write_bytes(rendered.encode("utf-8"))
        for name in [*files, manifest_name]:
            (stage / name).replace(OUT / name)
    print(rendered, end="")
    for topic in ("timeline", "merger", "center", "river", "island"):
        sample = next(r for r in splits["train"] if r["family_id"].startswith(topic + "/"))
        print(json.dumps(sample, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
