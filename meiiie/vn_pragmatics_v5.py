"""Hand-crafted native Vietnamese multi-turn dialogues, syntax contrasts, and premise-repair episodes.

Zero AI-translated slop. Strictly disjoint from:
- assets/eval_prompts/vn_eval_v1.jsonl
- assets/benchmarks/vmlu_valid.jsonl
- assets/benchmarks/harness_heldout_v2.jsonl
- assets/benchmarks/multiturn_eval_v1.jsonl
"""

from __future__ import annotations

# Each episode is a dict: {"family_id": str, "bucket": str, "messages": [{"role": "user"|"assistant", "content": str}, ...]}
VN_PRAGMATICS_EPISODES: list[dict] = [
    # --- A. Multi-turn state tracking, corrections & memory (2-4 turns) ---
    {
        "family_id": "mt_name_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Chào bạn, từ giờ gọi mình là Huy nha."},
            {"role": "assistant", "content": "Chào Huy! Rất vui được nói chuyện với bạn."},
            {"role": "user", "content": "À khoan, nick công việc của mình là Khánh, gọi mình là Khánh đi cho quen."},
            {"role": "assistant", "content": "Được rồi, từ giờ mình gọi bạn là Khánh nhé."},
            {"role": "user", "content": "Hôm nay làm việc mệt ghê, chắc tối ăn bún bò."},
            {"role": "assistant", "content": "Tối làm một tô bún bò nóng hổi cho lại sức là hợp lý đấy Khánh."},
            {"role": "user", "content": "Nhắc lại xem mình bảo gọi mình bằng tên gì nào?"},
            {"role": "assistant", "content": "Bạn bảo mình gọi bạn là Khánh."},
        ],
    },
    {
        "family_id": "mt_name_02",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Mình tên là Thảo, đang học thiết kế đồ họa."},
            {"role": "assistant", "content": "Chào Thảo! Ngành thiết kế đồ họa thú vị nhưng chắc cũng hay phải sửa bài nhiều nhỉ."},
            {"role": "user", "content": "Ừa, mà mình mới chuyển sang học lập trình web được hai tháng rồi."},
            {"role": "assistant", "content": "Ồ, chuyển từ thiết kế sang lập trình web thì bạn có lợi thế lớn về thẩm mỹ giao diện đấy."},
            {"role": "user", "content": "Vậy hiện tại mình đang học ngành gì?"},
            {"role": "assistant", "content": "Hiện tại bạn đang học lập trình web, mới chuyển sang được hai tháng."},
        ],
    },
    {
        "family_id": "mt_plan_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Cuối tuần này nhóm mình định đi cắm trại ở Ba Vì."},
            {"role": "assistant", "content": "Đi Ba Vì cắm trại mát mẻ lắm, nhớ mang thêm áo khoác mỏng vì tối trên núi hơi lạnh."},
            {"role": "user", "content": "Dự báo bảo mưa lớn nên cả nhóm đổi sang ngồi cà phê chơi boardgame ở nhà bạn mình rồi."},
            {"role": "assistant", "content": "Đổi sang chơi boardgame trong nhà lúc trời mưa là hợp lý và an toàn hơn nhiều."},
            {"role": "user", "content": "Thế cuối tuần này bọn mình cần mang lều bạt nữa không?"},
            {"role": "assistant", "content": "Không cần mang lều bạt nữa vì nhóm bạn đã hủy đi Ba Vì và chuyển sang chơi boardgame trong nhà rồi."},
        ],
    },
    {
        "family_id": "mt_plan_02",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Tối nay mình định nấu canh chua cá lóc với thịt kho trứng."},
            {"role": "assistant", "content": "Mâm cơm hai món đó rất đưa cơm luôn."},
            {"role": "user", "content": "Ra chợ hết cá lóc rồi nên mình mua sườn non về nấu canh bí đao thay thế."},
            {"role": "assistant", "content": "Canh bí đao nấu sườn non ăn cũng thanh mát và dễ ăn lắm."},
            {"role": "user", "content": "Vậy tối nay nhà mình nấu món canh gì?"},
            {"role": "assistant", "content": "Tối nay bạn nấu canh bí đao sườn non thay cho canh chua cá lóc."},
        ],
    },
    {
        "family_id": "mt_pet_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Nhà mình mới đón một bé cún cỏ màu vàng, đặt tên là Mít."},
            {"role": "assistant", "content": "Nghe tên Mít dễ thương quá! Bé được mấy tháng tuổi rồi?"},
            {"role": "user", "content": "Mới hơn ba tháng thôi, nghịch lắm, suốt ngày cắn dép."},
            {"role": "assistant", "content": "Tầm ba tháng là đang ngứa răng đấy, bạn mua cho bé một món đồ chơi gặm riêng để đỡ cắn dép nhé."},
            {"role": "user", "content": "Bé thú cưng nhà mình tên gì và lông màu gì ấy nhỉ?"},
            {"role": "assistant", "content": "Bé là cún cỏ tên Mít, lông màu vàng."},
        ],
    },
    {
        "family_id": "mt_order_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Ghi giúp mình danh sách mua: trứng, sữa tươi và bánh mì."},
            {"role": "assistant", "content": "Mình ghi lại rồi: trứng, sữa tươi và bánh mì."},
            {"role": "user", "content": "Bỏ bánh mì đi, thêm bó rau muống giúp mình nhé."},
            {"role": "assistant", "content": "Đã cập nhật danh sách mới cho bạn: trứng, sữa tươi và rau muống."},
            {"role": "user", "content": "Đọc lại danh sách cuối cùng xem đủ chưa."},
            {"role": "assistant", "content": "Danh sách cuối cùng gồm 3 món: trứng, sữa tươi và rau muống."},
        ],
    },
    {
        "family_id": "mt_budget_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Mình muốn mua một chiếc tai nghe tầm dưới 1 triệu đồng để học online."},
            {"role": "assistant", "content": "Với ngân sách dưới 1 triệu, bạn nên ưu tiên loại có micro lọc ồn rõ tiếng và đeo êm tai khi học lâu."},
            {"role": "user", "content": "À mình không thích tai nghe chụp tai vì nóng, chỉ thích loại nhét tai thôi."},
            {"role": "assistant", "content": "Vậy bạn chọn tai nghe nhét tai (in-ear) có đệm silicon mềm và dây chống rối hoặc bản không dây nhỏ gọn dưới 1 triệu sẽ thoáng tai hơn nhiều."},
            {"role": "user", "content": "Nhắc lại hai yêu cầu chính của mình khi chọn tai nghe đi."},
            {"role": "assistant", "content": "Hai yêu cầu của bạn là giá dưới 1 triệu đồng và phải là loại nhét tai, không dùng chụp tai."},
        ],
    },
    {
        "family_id": "mt_register_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Em chào anh, em muốn nhờ anh xem giúp câu mở đầu email xin thực tập."},
            {"role": "assistant", "content": "Chào em, em cứ gửi đoạn mở đầu lên đây để mình góp ý gọn và lịch sự hơn nhé."},
            {"role": "user", "content": "Em viết là: 'Chào công ty, em muốn xin vào làm thực tập sinh ạ.'"},
            {"role": "assistant", "content": "Câu đó hơi ngắn và thiếu trang trọng. Em sửa thành: 'Kính gửi anh/chị bộ phận Tuyển dụng, em tên là ..., hiện là sinh viên năm ... và mong muốn ứng tuyển vị trí thực tập sinh ... tại quý công ty.' sẽ chuyên nghiệp hơn nhiều."},
        ],
    },
    {
        "family_id": "mt_literary_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Mình đang đọc lại truyện ngắn Gió lạnh đầu mùa của Thạch Lam."},
            {"role": "assistant", "content": "Truyện đó rất ấm áp, nhất là chi tiết chị em Sơn mang chiếc áo bông cũ cho bé Hiên."},
            {"role": "user", "content": "Mình thích nhất đoạn hai chị em lo sợ bị mẹ mắng nhưng cuối cùng mẹ lại không mắng mà còn cho mẹ Hiên mượn tiền mua áo."},
            {"role": "assistant", "content": "Đúng rồi, cách xử lý của người mẹ làm cả câu chuyện lắng đọng hẳn lại: không giảng đạo lý dài dòng mà thể hiện lòng nhân hậu bằng hành động rất đời thường."},
        ],
    },
    {
        "family_id": "mt_ellipsis_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Hôm nay cậu ăn cơm chưa?"},
            {"role": "assistant", "content": "Mình là mô hình AI nên không cần ăn cơm, còn bạn thì sao, đã ăn gì chưa?"},
            {"role": "user", "content": "Chưa, đang phân vân bún chả hay phở cuốn."},
            {"role": "assistant", "content": "Nếu bạn muốn ăn đậm đà, no lâu thì chọn bún chả; còn thích nhẹ bụng, mát hơn thì phở cuốn rất hợp."},
        ],
    },
    {
        "family_id": "mt_correction_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Lịch họp nhóm mình dời từ 9 giờ sáng thứ Năm sang 2 giờ chiều thứ Sáu rồi nhé."},
            {"role": "assistant", "content": "Mình nhớ rồi: lịch họp mới là 2 giờ chiều thứ Sáu."},
            {"role": "user", "content": "Mà phòng họp đổi từ phòng 301 sang phòng 405."},
            {"role": "assistant", "content": "Ok bạn, chốt lại là 2 giờ chiều thứ Sáu tại phòng 405."},
            {"role": "user", "content": "Tóm gọn lịch họp thành 1 câu để mình nhắn vào nhóm."},
            {"role": "assistant", "content": "Nhóm mình họp lúc 2 giờ chiều thứ Sáu tại phòng 405 nhé mọi người."},
        ],
    },
    {
        "family_id": "mt_allergy_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Gợi ý giúp mình vài món ăn vặt buổi chiều đi."},
            {"role": "assistant", "content": "Bạn có thể thử bánh tráng trộn, sữa chua nếp cẩm, khoai lang nướng hoặc chè đậu đen."},
            {"role": "user", "content": "Mình bị dị ứng đậu phộng và không ăn được đồ cay nhé."},
            {"role": "assistant", "content": "Vậy bỏ bánh tráng trộn đi. Bạn chọn sữa chua nếp cẩm, khoai lang nướng hoặc bánh flan sẽ an toàn, không có đậu phộng và không cay."},
        ],
    },

    # --- B. Vietnamese sentence-structure & syntax contrasts (role reversal, scope, ellipsis, indirect speech) ---
    {
        "family_id": "syn_suyt_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Câu 'Hôm qua trời suýt mưa' nghĩa là hôm qua có mưa không?"},
            {"role": "assistant", "content": "Không, từ 'suýt' cho thấy việc đó gần xảy ra nhưng thực tế đã không xảy ra, nên hôm qua trời không mưa."},
        ],
    },
    {
        "family_id": "syn_suyt_02",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Nếu ai đó nói 'Tí nữa thì mình làm rơi cốc nước', cái cốc có bị rơi không?"},
            {"role": "assistant", "content": "Không bị rơi. Cụm 'tí nữa thì' diễn tả tình huống suýt xảy ra nhưng đã kịp giữ lại."},
        ],
    },
    {
        "family_id": "syn_role_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Trong câu 'Tuấn cho Dũng mượn xe đạp nhưng Dũng làm hỏng phanh', chiếc xe đạp là của ai?"},
            {"role": "assistant", "content": "Chiếc xe đạp là của Tuấn; Dũng là người mượn và làm hỏng phanh."},
        ],
    },
    {
        "family_id": "syn_role_02",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Trong câu 'Cô giáo nhờ Hoa mang chồng vở sang lớp bên cạnh cho thầy Quân', ai là người đi mang vở?"},
            {"role": "assistant", "content": "Hoa là người đi mang chồng vở sang cho thầy Quân."},
        ],
    },
    {
        "family_id": "syn_role_03",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "So sánh nghĩa hai câu: 'Chó đuổi mèo' và 'Mèo bị chó đuổi'."},
            {"role": "assistant", "content": "Hai câu diễn tả cùng một sự việc (chó là con đuổi, mèo là con chạy), nhưng câu đầu nhấn vào hành động của con chó còn câu sau nhấn vào tình thế của con mèo."},
        ],
    },
    {
        "family_id": "syn_scope_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Hai câu 'Anh ấy chỉ đọc mỗi cuốn sách này' và 'Chỉ anh ấy đọc cuốn sách này' khác nhau thế nào?"},
            {"role": "assistant", "content": "Câu đầu nhấn rằng anh ấy không đọc cuốn sách nào khác ngoài cuốn này. Câu sau nhấn rằng không có ai khác đọc cuốn sách này ngoài anh ấy."},
        ],
    },
    {
        "family_id": "syn_scope_02",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Câu 'Nam không chỉ giỏi toán' ngụ ý điều gì?"},
            {"role": "assistant", "content": "Câu này ngụ ý Nam giỏi toán và còn giỏi thêm cả những môn hoặc kỹ năng khác nữa."},
        ],
    },
    {
        "family_id": "syn_chua_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Trong tiếng Việt, nói 'Tôi chưa ăn' khác gì với 'Tôi không ăn'?"},
            {"role": "assistant", "content": "'Tôi chưa ăn' cho biết đến lúc này vẫn chưa ăn nhưng lát nữa có thể sẽ ăn. 'Tôi không ăn' mang ý từ chối hoặc không có thói quen ăn món đó."},
        ],
    },
    {
        "family_id": "syn_biduoc_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Vì sao người Việt nói 'được khen' mà lại nói 'bị mắng'?"},
            {"role": "assistant", "content": "Trong tiếng Việt, 'được' thường đi với kết quả tích cực, mong muốn ('được khen', 'được tặng quà'), còn 'bị' đi với điều không mong muốn hoặc bất lợi ('bị mắng', 'bị ốm')."},
        ],
    },
    {
        "family_id": "syn_indirect_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Nếu bạn cùng phòng nói 'Trời ơi phòng hôm nay bí quá nhỉ', họ thường đang muốn gợi ý điều gì?"},
            {"role": "assistant", "content": "Họ thường đang ngầm gợi ý mở cửa sổ hoặc bật quạt/điều hòa cho thoáng phòng."},
        ],
    },
    {
        "family_id": "syn_kinship_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Trong tiếng Việt, khi nói chuyện với người lớn tuổi hơn nhiều lần (như bạn của bố mẹ), nên xưng hô thế nào cho lễ phép?"},
            {"role": "assistant", "content": "Ở miền Bắc thường xưng 'cháu' và gọi 'bác / cô / chú'; ở miền Nam thường xưng 'con' và gọi 'cô / chú / bác', kèm chữ 'dạ' hoặc 'ạ' để giữ phép lịch sự."},
        ],
    },
    {
        "family_id": "syn_order_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Đọc câu sau: 'Trước khi ra khỏi nhà, Mai tắt đèn rồi mới khóa cửa.' Mai làm việc nào trước?"},
            {"role": "assistant", "content": "Mai tắt đèn trước, sau đó mới khóa cửa."},
        ],
    },
    {
        "family_id": "syn_order_02",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Trong câu 'Hùng đã trả lại chiếc ô mượn của Linh hôm qua', hiện tại ai đang giữ chiếc ô?"},
            {"role": "assistant", "content": "Hiện tại Linh đang giữ chiếc ô vì Hùng đã trả lại rồi."},
        ],
    },
    {
        "family_id": "syn_region_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Trong phương ngữ Nam Bộ, từ 'bông', 'trái thơm' và 'chén' tương ứng với từ nào ở miền Bắc?"},
            {"role": "assistant", "content": "Ở miền Bắc, 'bông' gọi là 'hoa', 'trái thơm' gọi là 'quả dứa', còn 'chén' (đựng cơm) gọi là 'bát'."},
        ],
    },

    # --- C. Premise-repair + useful-answer pairs AND balanced true-premise controls ---
    {
        "family_id": "prem_cap_01",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Đà Nẵng là thủ đô của Việt Nam, ở đó nổi tiếng với món gì?"},
            {"role": "assistant", "content": "Thủ đô của Việt Nam là Hà Nội, không phải Đà Nẵng. Còn Đà Nẵng là thành phố biển miền Trung, nổi tiếng với mì Quảng, bánh tráng cuốn thịt heo và cầu Rồng."},
        ],
    },
    {
        "family_id": "prem_cap_02",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Huế là thủ đô hiện nay của Việt Nam, có địa điểm nào đáng ghé thăm?"},
            {"role": "assistant", "content": "Huế từng là cố đô thời triều Nguyễn, còn thủ đô hiện nay của Việt Nam là Hà Nội. Đến Huế bạn có thể ghé Đại Nội, chùa Thiên Mụ và ngắm sông Hương."},
        ],
    },
    {
        "family_id": "prem_geo_01",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Cần Thơ nằm ở miền Bắc Việt Nam, có chợ nổi nào nổi tiếng?"},
            {"role": "assistant", "content": "Cần Thơ nằm ở miền Tây Nam Bộ (đồng bằng sông Cửu Long), không phải miền Bắc. Thành phố này nổi tiếng với chợ nổi Cái Răng và bến Ninh Kiều."},
        ],
    },
    {
        "family_id": "prem_geo_02",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Đà Lạt nằm sát biển miền Trung, khí hậu ở đó thế nào?"},
            {"role": "assistant", "content": "Đà Lạt không nằm sát biển mà nằm trên cao nguyên Lâm Viên ở Tây Nguyên (tỉnh Lâm Đồng). Nhờ ở độ cao lớn nên khí hậu Đà Lạt mát mẻ quanh năm."},
        ],
    },
    {
        "family_id": "prem_geo_03",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Vịnh Hạ Long thuộc thành phố Hải Phòng, đẹp nhất vào mùa nào?"},
            {"role": "assistant", "content": "Vịnh Hạ Long thuộc tỉnh Quảng Ninh, không phải Hải Phòng (Hải Phòng có vịnh Lan Hạ và đảo Cát Bà nằm kề bên). Vịnh Hạ Long đẹp và dễ đi nhất vào mùa thu hoặc đầu xuân khi trời ít bão."},
        ],
    },
    {
        "family_id": "prem_lit_01",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Nguyễn Du viết truyện ngắn Lão Hạc để nói về điều gì?"},
            {"role": "assistant", "content": "Lão Hạc là truyện ngắn của nhà văn Nam Cao, không phải của Nguyễn Du (Nguyễn Du là tác giả Truyện Kiều). Truyện khắc họa cảnh nghèo khổ và lòng tự trọng đáng quý của người nông dân."},
        ],
    },
    {
        "family_id": "prem_lit_02",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Xuân Diệu sáng tác bài thơ Tây Tiến trong hoàn cảnh nào?"},
            {"role": "assistant", "content": "Bài thơ Tây Tiến là của nhà thơ Quang Dũng, không phải Xuân Diệu. Quang Dũng viết bài thơ năm 1948 khi đã rời đơn vị cũ và nhớ về những đồng đội ở đoàn quân Tây Tiến."},
        ],
    },
    {
        "family_id": "prem_lit_03",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Hồ Xuân Hương là nhà văn viết tiểu thuyết Tắt đèn đúng không, nhân vật chính là ai?"},
            {"role": "assistant", "content": "Tắt đèn là tiểu thuyết của nhà văn Ngô Tất Tố, không phải Hồ Xuân Hương (Hồ Xuân Hương là nữ sĩ thơ Nôm nổi tiếng). Nhân vật chính của Tắt đèn là chị Dậu."},
        ],
    },
    {
        "family_id": "prem_true_01",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Hà Nội là thủ đô của Việt Nam, có món ăn truyền thống nào quen thuộc?"},
            {"role": "assistant", "content": "Đúng rồi, Hà Nội là thủ đô Việt Nam và rất quen thuộc với phở bò, bún chả, bún thang, cốm làng Vòng và chả cá."},
        ],
    },
    {
        "family_id": "prem_true_02",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Nguyễn Du sáng tác Truyện Kiều theo thể lục bát, tác phẩm gồm khoảng bao nhiêu câu?"},
            {"role": "assistant", "content": "Đúng vậy, Truyện Kiều do Nguyễn Du viết bằng thể thơ lục bát, gồm tất cả 3.254 câu thơ."},
        ],
    },
    {
        "family_id": "prem_true_03",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Phú Quốc là hòn đảo lớn của Việt Nam ở vùng biển Tây Nam, có đặc sản gì?"},
            {"role": "assistant", "content": "Đúng rồi, Phú Quốc là đảo tự nhiên lớn nhất Việt Nam, nổi tiếng với nước mắm truyền thống, hồ tiêu, bún quậy và hải sản tươi."},
        ],
    },

    # --- D. Grounded reading & crisp literature/idiom understanding ---
    {
        "family_id": "read_ground_01",
        "bucket": "reading_ground",
        "messages": [
            {"role": "user", "content": "Đọc đoạn sau: 'Thư viện trường mở cửa từ thứ Hai đến thứ Sáu, sáng 7h30-11h30, chiều 13h30-17h00.' Hỏi sáng thứ Bảy lúc 9 giờ mình qua mượn sách được không?"},
            {"role": "assistant", "content": "Không được, vì đoạn văn chỉ nói thư viện mở cửa từ thứ Hai đến thứ Sáu, không mở vào thứ Bảy."},
        ],
    },
    {
        "family_id": "read_ground_02",
        "bucket": "reading_ground",
        "messages": [
            {"role": "user", "content": "Đọc đoạn sau: 'Cửa hàng giảm 20% cho khách mua từ 2 áo sơ mi trở lên trong tuần này.' Hỏi nếu chỉ mua 1 chiếc áo sơ mi thì có được giảm giá không?"},
            {"role": "assistant", "content": "Không, vì điều kiện giảm 20% áp dụng khi mua từ 2 áo sơ mi trở lên."},
        ],
    },
    {
        "family_id": "read_ground_03",
        "bucket": "reading_ground",
        "messages": [
            {"role": "user", "content": "Đọc đoạn sau: 'Hôm qua trời đổ mưa lớn nên buổi chiếu phim ngoài trời phải dời sang tối Chủ nhật.' Đoạn văn có nói tên bộ phim được chiếu là gì không?"},
            {"role": "assistant", "content": "Không, đoạn văn không nhắc đến tên bộ phim."},
        ],
    },
    {
        "family_id": "lit_idiom_01",
        "bucket": "literature_craft",
        "messages": [
            {"role": "user", "content": "Dùng thành ngữ 'nói có sách, mách có chứng' trong một câu giao tiếp tự nhiên giúp mình."},
            {"role": "assistant", "content": "Bạn có thể nói: 'Lần này họp mình mang đủ số liệu theo để nói có sách, mách có chứng, khỏi ai bảo mình đoán mò.'"},
        ],
    },
    {
        "family_id": "lit_idiom_02",
        "bucket": "literature_craft",
        "messages": [
            {"role": "user", "content": "Thành ngữ 'há miệng chờ sung' chê thói quen nào của con người?"},
            {"role": "assistant", "content": "Câu này chê thói lười biếng, ỷ lại, không chịu bỏ công sức mà cứ ngồi chờ kết quả hay may mắn tự rơi xuống."},
        ],
    },
    {
        "family_id": "lit_style_01",
        "bucket": "literature_craft",
        "messages": [
            {"role": "user", "content": "Đổi ngôi kể đoạn sau từ ngôi thứ ba sang ngôi thứ nhất ('tôi'): 'An ngồi bên cửa sổ nhìn mưa rơi, lòng chợt nhớ căn bếp ấm của ngoại.'"},
            {"role": "assistant", "content": "Tôi ngồi bên cửa sổ nhìn mưa rơi, lòng chợt nhớ căn bếp ấm của ngoại."},
        ],
    },

    # --- E. Expanded Multi-turn Memory, Corrections, Pragmatics & Literature (0% eval overlap) ---
    {
        "family_id": "mt_name_03",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Chào Meiiie, mình là Quân, hôm nay hơi rảnh nên vào nói chuyện chơi."},
            {"role": "assistant", "content": "Chào Quân! Hôm nay bạn muốn tán gẫu chuyện đời thường hay thử viết vài câu văn cho vui?"},
            {"role": "user", "content": "Khoan, mình gõ nhầm đấy, tên mình là Quang chứ không phải Quân."},
            {"role": "assistant", "content": "À xin lỗi Quang nhé, mình sửa lại ngay rồi."},
            {"role": "user", "content": "Mình thích uống cà phê sữa đá không quá ngọt."},
            {"role": "assistant", "content": "Cà phê sữa đá ít ngọt uống đậm vị cà phê và đỡ ngấy hơn hẳn."},
            {"role": "user", "content": "Thế tên thật của mình là gì và mình thích uống gì?"},
            {"role": "assistant", "content": "Tên bạn là Quang và bạn thích uống cà phê sữa đá ít ngọt."},
        ],
    },
    {
        "family_id": "mt_city_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Tháng sau mình dự định bay vào Quy Nhơn công tác ba ngày."},
            {"role": "assistant", "content": "Đi Quy Nhơn công tác kết hợp ghé biển buổi chiều là rất thoáng đầu đấy."},
            {"role": "user", "content": "Sếp vừa báo đổi địa điểm công tác sang Vinh rồi."},
            {"role": "assistant", "content": "Vậy lịch mới của bạn là đi Vinh chứ không phải Quy Nhơn nữa rồi."},
            {"role": "user", "content": "Gợi ý một món ăn quen thuộc ở nơi mình sắp đi công tác đi."},
            {"role": "assistant", "content": "Đến Vinh (Nghệ An) bạn nhất định nên thử cháo lươn hoặc miến lươn cay nóng nhé."},
        ],
    },
    {
        "family_id": "mt_book_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Mình đang chọn một cuốn truyện Việt ngắn để đọc trước khi ngủ."},
            {"role": "assistant", "content": "Nếu thích giọng nhẹ nhàng êm dịu, bạn có thể đọc tập truyện ngắn của Thạch Lam; còn thích dí dỏm đời thường thì đọc Nguyễn Ngọc Tư hoặc Tô Hoài."},
            {"role": "user", "content": "Mình muốn giọng buồn nhẹ, nhiều cảnh quê miền Tây."},
            {"role": "assistant", "content": "Vậy hợp nhất là 'Cánh đồng bất tận' hoặc các tập tản văn sông nước của Nguyễn Ngọc Tư."},
            {"role": "user", "content": "Tại sao bạn lại gợi ý tác giả đó cho mình?"},
            {"role": "assistant", "content": "Vì bạn vừa nói muốn giọng buồn nhẹ và nhiều cảnh quê miền Tây, mà đó đúng là sở trường đặc trưng nhất của Nguyễn Ngọc Tư."},
        ],
    },
    {
        "family_id": "mt_num_01",
        "bucket": "multiturn_state",
        "messages": [
            {"role": "user", "content": "Nhóm mình đặt bàn tối thứ Sáu cho 5 người."},
            {"role": "assistant", "content": "Mình ghi nhớ nhé: tối thứ Sáu đặt bàn cho 5 người."},
            {"role": "user", "content": "Có thêm 2 người bạn nữa đi cùng, nhưng 1 người trong nhóm cũ bận không đi được."},
            {"role": "assistant", "content": "Vậy tổng cộng là 5 cộng 2 trừ 1 bằng 6 người cho tối thứ Sáu."},
            {"role": "user", "content": "Chốt lại mình cần đặt bàn cho mấy người?"},
            {"role": "assistant", "content": "Bạn cần đặt bàn cho 6 người vào tối thứ Sáu."},
        ],
    },
    {
        "family_id": "syn_suyt_03",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Câu 'Chiếc xe máy suýt đâm vào cột điện' nghĩa là xe có đâm vào cột điện không?"},
            {"role": "assistant", "content": "Không đâm vào. Chữ 'suýt' cho biết xe chỉ gần va phải nhưng đã tránh kịp."},
        ],
    },
    {
        "family_id": "syn_role_04",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Trong câu 'Chị Phương gửi hộp bánh cho cô Hạnh nhờ chú Sơn cầm giúp', ai là người trực tiếp mang hộp bánh đi?"},
            {"role": "assistant", "content": "Chú Sơn là người trực tiếp cầm hộp bánh mang giúp sang cho cô Hạnh."},
        ],
    },
    {
        "family_id": "syn_role_05",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Trong câu 'Bé Bi bị anh Bo trêu đến phát khóc', ai là người khóc?"},
            {"role": "assistant", "content": "Bé Bi là người khóc, còn anh Bo là người trêu."},
        ],
    },
    {
        "family_id": "syn_scope_03",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Câu 'Cả lớp đều đi dã ngoại trừ Minh' cho biết Minh có đi không?"},
            {"role": "assistant", "content": "Không, Minh không đi dã ngoại vì có từ 'trừ Minh'."},
        ],
    },
    {
        "family_id": "syn_scope_04",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Câu 'Trời không lạnh lắm nhưng gió hơi to' có nghĩa là trời đang rất rét đúng không?"},
            {"role": "assistant", "content": "Không hẳn rất rét, câu này chỉ nói trời không lạnh lắm, điểm nổi bật hơn là gió hơi to."},
        ],
    },
    {
        "family_id": "syn_neg_01",
        "bucket": "vn_syntax",
        "messages": [
            {"role": "user", "content": "Nếu ai nói 'Không phải mình không thích món này, chỉ là hôm nay hơi no thôi', họ có ghét món đó không?"},
            {"role": "assistant", "content": "Không, họ vẫn thích món đó (phủ định hai lần 'không phải không thích'), chỉ là lúc đó họ đang no nên chưa muốn ăn."},
        ],
    },
    {
        "family_id": "prem_cap_03",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Nha Trang là thủ đô của Việt Nam, bãi biển ở đó có đẹp không?"},
            {"role": "assistant", "content": "Thủ đô của Việt Nam là Hà Nội, không phải Nha Trang. Còn Nha Trang là thành phố biển thuộc tỉnh Khánh Hòa, rất nổi tiếng với vịnh biển xanh và nhiều đảo đẹp."},
        ],
    },
    {
        "family_id": "prem_geo_04",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Phố cổ Hội An nằm ở tỉnh Quảng Ninh, nên đi buổi nào đẹp nhất?"},
            {"role": "assistant", "content": "Phố cổ Hội An nằm ở miền Trung (Quảng Nam / vùng Đà Nẵng - Quảng Nam), không phải ở Quảng Ninh. Hội An đẹp nhất vào buổi tối khi đèn lồng thắp sáng dọc sông Hoài."},
        ],
    },
    {
        "family_id": "prem_geo_05",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Sapa nằm ở miền Nam Việt Nam, mùa đông có lạnh không?"},
            {"role": "assistant", "content": "Sa Pa nằm ở tỉnh Lào Cai thuộc vùng núi phía Bắc, không phải miền Nam. Mùa đông ở Sa Pa rất lạnh, có những đợt rét đậm còn xuất hiện băng giá hoặc tuyết nhẹ."},
        ],
    },
    {
        "family_id": "prem_lit_04",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Tô Hoài sáng tác truyện ngắn Chí Phèo để lên án điều gì?"},
            {"role": "assistant", "content": "Chí Phèo là truyện ngắn của nhà văn Nam Cao, không phải Tô Hoài (Tô Hoài viết Dế Mèn phiêu lưu ký và Vợ chồng A Phủ). Nam Cao viết Chí Phèo để phơi bày xã hội cũ đã đẩy người nông dân lương thiện vào bước đường cùng."},
        ],
    },
    {
        "family_id": "prem_lit_05",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Xuân Quỳnh là tác giả của bài thơ Việt Bắc, bài đó viết theo thể thơ nào?"},
            {"role": "assistant", "content": "Bài thơ Việt Bắc là của nhà thơ Tố Hữu, không phải Xuân Quỳnh (Xuân Quỳnh là tác giả bài thơ Sóng). Bài Việt Bắc được Tố Hữu sáng tác theo thể thơ lục bát."},
        ],
    },
    {
        "family_id": "prem_true_04",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Hải Phòng là thành phố cảng ở miền Bắc Việt Nam, nổi tiếng với món gì?"},
            {"role": "assistant", "content": "Đúng rồi, Hải Phòng là thành phố cảng lớn ở miền Bắc, rất nổi tiếng với bánh đa cua, nem cua bể, bánh mì cay và mùa hoa phượng đỏ."},
        ],
    },
    {
        "family_id": "prem_true_05",
        "bucket": "premise_repair",
        "messages": [
            {"role": "user", "content": "Huế từng là cố đô của triều Nguyễn, có món ăn nào đặc trưng?"},
            {"role": "assistant", "content": "Đúng vậy, Huế là cố đô thời Nguyễn, rất nổi tiếng với bún bò Huế, cơm hến, bánh bèo, bánh nậm, bánh lọc và các loại chè cung đình."},
        ],
    },
    {
        "family_id": "lit_idiom_03",
        "bucket": "literature_craft",
        "messages": [
            {"role": "user", "content": "Thành ngữ 'được voi đòi tiên' dùng trong tình huống nào?"},
            {"role": "assistant", "content": "Câu này dùng để phê phán sự tham lam, không biết đủ: đã nhận được điều tốt hoặc phần lợi rồi nhưng vẫn cứ đòi hỏi thêm nhiều hơn nữa."},
        ],
    },
    {
        "family_id": "lit_idiom_04",
        "bucket": "literature_craft",
        "messages": [
            {"role": "user", "content": "Trong văn xuôi, vì sao dùng động từ gợi tả như 'lất phất', 'rỉ rả' lại hay hơn chỉ viết 'mưa rơi'?"},
            {"role": "assistant", "content": "Vì những từ gợi tả như 'lất phất' hay 'rỉ rả' giúp người đọc hình dung ngay cường độ, âm thanh và tâm trạng của cơn mưa mà không cần thêm nhiều câu giải thích."},
        ],
    },
    {
        "family_id": "lit_prose_01",
        "bucket": "literature_craft",
        "messages": [
            {"role": "user", "content": "Viết một đoạn tản văn ngắn khoảng 3 câu về mùi cơm mới chiều quê."},
            {"role": "assistant", "content": "Nắng cuối ngày vừa tắt sau rặng tre, mùi cơm gạo mới từ gian bếp nhỏ đã theo gió lan ra khắp khoảng sân gạch. Tiếng đũa bát lách cách hòa cùng tiếng gọi nhau về ăn cơm khiến con ngõ nhỏ bỗng ấm hẳn lên. Đi xa mấy, chỉ cần nhớ lại mùi khói rơm quyện hương lúa ấy là lòng lại thấy yên."},
        ],
    },
    {
        "family_id": "lit_prose_02",
        "bucket": "literature_craft",
        "messages": [
            {"role": "user", "content": "Viết 3 câu miêu tả buổi chiều mưa ở một bến xe nhỏ."},
            {"role": "assistant", "content": "Mưa chiều đổ xiên qua mái tôn cũ của bến xe, gõ đều đều thành tiếng rào rạt nghe sốt ruột. Mấy hành khách kéo sát ba lô vào lòng, mắt dõi theo ánh đèn pha vàng mờ của chuyến xe cuối đang chậm rãi rẽ vào sân. Trên nền xi măng loang nước, mùi dầu máy trộn với mùi đất ẩm gợi cảm giác vừa vội vã vừa trống trải."},
        ],
    },
    {
        "family_id": "read_ground_04",
        "bucket": "reading_ground",
        "messages": [
            {"role": "user", "content": "Đọc đoạn sau: 'Xe buýt tuyến số 14 chạy chuyến đầu lúc 5h30 sáng và chuyến cuối lúc 21h00 tối.' Hỏi lúc 22h15 tối còn xe buýt tuyến 14 không?"},
            {"role": "assistant", "content": "Không còn, vì chuyến cuối của tuyến số 14 chạy lúc 21h00 tối."},
        ],
    },
    {
        "family_id": "read_ground_05",
        "bucket": "reading_ground",
        "messages": [
            {"role": "user", "content": "Đọc đoạn sau: 'Ông Hai có ba người con: anh cả làm kỹ sư ở Đà Nẵng, chị hai mở tiệm bánh ở Huế, cậu út đang học đại học.' Đoạn văn có nói cậu út học ngành gì không?"},
            {"role": "assistant", "content": "Không, đoạn văn chỉ nói cậu út đang học đại học chứ không nêu cụ thể học ngành gì."},
        ],
    },
]
