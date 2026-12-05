from meiiie import build_vn_science_multihop as science


def test_age_label_requires_both_annotated_birth_years():
    titles = ["An", "Bình"]
    evidence = {"An": ["An (sinh ngày 2 tháng 1 năm 1970) là một nhà toán học."],
                "Bình": ["Bình (3 tháng 2 năm 1965 – 7 tháng 4 năm 2020) là một nhà vật lý."]}
    question = "An nhỏ tuổi hơn Bình phải không?"
    indices = {"An": [0], "Bình": [0]}
    assert science.verified_pair(question, "đúng", titles, {}, evidence, indices) == (titles, "birth_year_comparison")
    assert science.verified_pair(question, "không", titles, {}, evidence, indices) is None
    assert science.verified_pair(question, "đúng", titles, {}, evidence, {**indices, "Bình": [1]}) is None


def test_bridge_rejects_answer_only_in_uncited_sentence():
    titles = ["An", "Sao Mai"]
    evidence = {"An": ["An từng theo học ở trường Sao Mai."], "Sao Mai": ["Trường thành lập năm 1980."]}
    parts = {"An": evidence["An"][0], "Sao Mai": evidence["Sao Mai"][0] + " Trường chuyển đến Huế."}
    question = "Ngôi trường An từng theo học thành lập năm nào?"
    assert science.verified_pair(question, "1980", titles, parts, evidence, {}) == (titles, "extractive_bridge")
    assert science.verified_pair(question, "Huế", titles, parts, evidence, {}) is None


def test_wiki_passage_keys_include_full_lead_and_training_excerpt():
    title = "Định lý ví dụ"
    lead = ("Trong toán học, định lý ví dụ là một phát biểu về tính hội tụ của một dãy số thực. "
            "Giả thiết này chỉ áp dụng cho dãy số dương.")
    paragraph = "Dãy số thực có thể được mô tả bằng các số hạng liên tiếp và một quy luật xác định. "
    article = "\n".join([lead, *(f"Phần {i}. " + (paragraph * 16).strip() for i in range(3))])
    concepts = {title: "mathematics"}
    assert science.wiki_row(4, title, lead, "shard", concepts) is None
    row = science.wiki_row(4, title, article, "shard", concepts)
    assert row is not None
    answer = row["messages"][1]["content"]
    assert answer == lead.split(". ")[0] + "."
    assert science.passage_keys(row) == {science.passage_digest(answer), science.passage_digest(lead)}
    assert science.wiki_row(4, title + " (định hướng)", article, "shard", concepts) is None

def test_birth_comparison_accepts_annotated_alias_but_checks_gold():
    titles = ["Lan", "An"]
    facts = {"Lan": ["Lan (tên khai sinh Nguyễn Lan; sinh ngày 4 tháng 3 năm 1978) là nhà văn."],
             "An": ["An (25 tháng 6 năm 1980 tại Huế) là nhà giáo."]}
    ids = {t: [0] for t in titles}
    q = "Lan lớn tuổi hơn An phải không?"
    assert science.verified_pair(q, "đúng", titles, {}, facts, ids) == (titles, "birth_year_comparison")
    assert science.verified_pair(q, "không", titles, {}, facts, ids) is None


def test_proper_name_exception_cannot_hide_adjacent_english():
    assert not science.noisy("Ban nhạc The Beatles đến từ nước Anh.")
    assert science.noisy("Ban nhạc The Beatles sử dụng collective excitation.")

def test_reject_flattened_exponents_and_unrelated_subjects():
    for title, field, lead in [
        ("Số nguyên tố Mersenne", "mathematics",
         "Số nguyên tố Mersenne là một số nguyên tố có giá trị bằng 2n − 1."),
        ("Phần mềm tiện ích", "computing",
         "Khác với phần mềm tiện ích, phần mềm ứng dụng phục vụ các công việc cụ thể của người dùng."),
    ]:
        body = "Người đọc có thể đối chiếu từng chi tiết trong ví dụ để hiểu cách thực hiện phép tính. "
        article = "\n".join([lead, *[f"Phần {i}. " + (body * 20).strip() for i in range(4)]])
        assert science.wiki_row(4, title, article, "shard", {title: field}) is None
