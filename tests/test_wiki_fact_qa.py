import pytest
from tokenizers import Tokenizer

from meiiie.wiki_curation import english_leak, rich_paragraphs, stub_reason
from meiiie import build_wiki_fact_qa as wiki


def test_extract_complete_lead_sentences_and_preserve_qualifiers():
    first = "Sông An là một con sông ở miền Trung."
    second = "Sông bắt nguồn từ vùng núi phía tây và chảy qua một đồng bằng ven biển."
    assert wiki.answer_from_lead(f"{first}[1] {second} Câu thứ ba.") == first + " " + second
    assert wiki.answer_from_lead(first + " " + second[:-1]) is None
    assert wiki.answer_from_lead(first.replace("là", "(chỉ vào mùa mưa) là") + " " + second) is None
    assert wiki.topic_for("Giải đấu là một giải bóng đá cấp quốc gia tại Việt Nam.") is None


def test_reject_benchmark_in_unused_lead_tail_and_short_benchmark_title(monkeypatch):
    answer = "Sông An là một con sông bắt nguồn từ vùng núi phía tây và chảy qua một đồng bằng ven biển."
    prompt = "Ai là người đặt tên cho núi Bạc?"
    pool = [(-50, 1, "Sông An", answer, answer + " " + prompt, "wiki", []),
            (-49, 2, "Sông An", answer, answer + " Phía nam là sông Hồng.", "wiki", []),
            (-48, 3, "Núi Bạc", answer, answer, "wiki", []),
            (-47, 4, "Sông An", answer, answer, "wiki", [])]
    monkeypatch.setattr(wiki, "TARGETS", {"train": 1})
    rows = wiki.select({("train", "vn_landforms"): pool}, [prompt], wiki.Tokenizer.from_file(str(wiki.TOKENIZER)))
    assert [r["page_id"] for r in rows["train"]] == [4]

@pytest.mark.parametrize("title,lead", [
    ("(48538) 1993 RF15", "Một thiên thể nằm trong Hệ Mặt Trời."),
    ("Ngôi sao", "Thiên thể này còn có tên HD 143."),
    ("Một chi", "Đây là một loài động vật thuộc họ cá chép."),
    ("Đơn vị cũ", "Nơi này từng là một thị xã thuộc tỉnh Nghĩa Bình."),
    ("Sông Mã (huyện)", "Sông Mã là một huyện miền núi cũ ở Sơn La."),
])
def test_long_articles_cannot_rescue_stub_subjects(title, lead):
    assert stub_reason(title, lead)


def test_english_phrases_and_ascii_vietnamese():
    for term in ("collective excitation", "tuple", "framework", "algorithm", "binary search", "(Collective Mode)", "Hilbert Space"):
        assert english_leak(f"Khái niệm này còn gọi là {term}.")
    assert not english_leak("Trong hai con sông này, người ta đo pH, CO2 và nhiệt độ.")


def test_causal_phrase_in_biography_does_not_imply_a_physical_phenomenon():
    lead = "Hoàng Hoa Trung là một nhà hoạt động từ thiện người Việt Nam."
    second = "Các hoạt động từ thiện của anh được người dân trong vùng biết đến nhờ những bữa cơm dành cho trẻ em."
    follow = wiki.followup(second, lead, "Hoàng Hoa Trung", "vn_society")
    assert all("hiện tượng" not in m["content"] for m in follow)


def test_richness_counts_prose_not_headings_or_padding():
    para = "Đây là một đoạn văn hoàn chỉnh kể về quá trình hình thành của một dòng sông. "
    big = (para * 48).strip()
    assert rich_paragraphs(big + "\nĐịa lý\nLịch sử\nChú thích") is None
    assert rich_paragraphs("\n".join([para] * 4)) is None
    assert rich_paragraphs("\n".join([big] + [para] * 3)) is None
    assert rich_paragraphs("\n".join([big, *[f"Đoạn {i} kể tiếp. {para}" for i in range(3)]]))
