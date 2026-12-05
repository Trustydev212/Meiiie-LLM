"""Original worked examples. Each yield is an exercise, with an optional linked exchange."""
from fractions import Fraction
from math import comb, factorial, gcd, perm


def vi(x):
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x).replace(".", ",")


def math_cases(i):
    a, b, k = 14 + i, 11 + 2*i, 3 + i % 6
    yield "sets", "union", (
        f"Có {a} bạn đăng ký vẽ, {b} bạn đăng ký đàn, trong đó {k} bạn ghi tên ở cả hai sổ. Cần bao nhiêu thẻ vào cửa nếu mỗi bạn nhận một thẻ?",
        f"Cộng số tên trong hai sổ sẽ tính hai lần những bạn học cả đàn lẫn vẽ. Số thẻ cần in là {a} + {b} − {k} = {a+b-k}.",
        f"Trong {a} bạn đăng ký vẽ, nếu chỉ phát màu cho người không học đàn thì cần mấy phần?",
        f"Gạch khỏi sổ vẽ những tên cũng có trong sổ đàn. Còn {a-k} bạn nhận màu.")
    yield "sets", "complement", (
        f"Trong {a+b} cuốn sách trên xe, {a} cuốn có nhãn xanh. Lấy phần bù của nhóm nhãn xanh thì còn bao nhiêu cuốn?",
        f"Tập đang xét chỉ gồm sách trên xe. Bỏ các cuốn nhãn xanh khỏi tập ấy thì còn {a+b} − {a} = {b} cuốn.",
        "Nếu đưa thêm sách từ kho lên xe thì phần bù có đổi không?",
        "Phải xem nhãn của sách mới. Cuốn nào không có nhãn xanh sẽ gia nhập phần bù.")
    n = i + 4
    yield "counting", "team", (
        f"Có {n} người biết chèo xuồng. Chọn một đôi đi lấy nước, ai ngồi trước cũng được. Có mấy đôi khác nhau?",
        f"Mỗi người có thể ghép với bất kỳ người nào còn lại. Đếm theo người gọi tên trước sẽ lặp mỗi đôi hai lần, nên có {comb(n, 2)} đôi.",
        f"Vẫn {n} người ấy, nếu phải ghi rõ ai giữ lái, ai múc nước thì sao?",
        f"Đổi nhiệm vụ là đổi cách phân công. Lúc này có {perm(n,2)} cách.")
    yield "counting", "order", (
        f"Muốn treo {n} tấm ảnh khác nhau thành một hàng, dùng hết ảnh. Có bao nhiêu thứ tự treo?",
        f"Chọn ảnh đầu rồi chọn tiếp trong những ảnh còn lại. Nhân số lựa chọn từ vị trí đầu đến vị trí cuối, ta được {n}! = {factorial(n)} thứ tự.",
        f"Trong {n} tấm ấy có một tấm chân dung phải treo đầu hàng. Còn mấy cách?",
        f"Tấm chân dung đã có chỗ. Hoán vị các tấm còn lại được {factorial(n-1)} cách.")
    yield "probability", "draw", (
        f"Túi vải có {k} thẻ đỏ và {n} thẻ lam cùng kích cỡ. Xóc đều rồi rút ngẫu nhiên một thẻ, cơ hội gặp thẻ đỏ là bao nhiêu?",
        f"Mỗi thẻ có cơ hội được rút như nhau. Lấy số thẻ đỏ chia cho tổng số thẻ, ta được xác suất {Fraction(k,k+n)}.",
        f"Nếu trong {k} thẻ đỏ có một thẻ vừa rút trúng và được giữ lại, cơ hội rút đỏ lần sau là bao nhiêu?",
        f"Cả số thẻ đỏ và tổng số thẻ đều bớt một. Xác suất lần sau là {Fraction(k-1,k+n-1)}.")
    yield "graph_degree", "degree", (
        f"Mạng đường trong xóm có {n+3} đoạn, mỗi đoạn nối hai ngã khác nhau. Cộng số đầu đường ở mọi ngã thì được bao nhiêu?",
        f"Mỗi đoạn đóng góp một đầu ở mỗi ngã mà nó nối. Tổng bậc bằng {n+3} × 2 = {2*(n+3)}.",
        f"Xóm mở thêm {k} đoạn, chỉ nối giữa các ngã cũ. Tổng bậc bây giờ là bao nhiêu?",
        f"Mỗi đoạn mới vẫn có hai đầu để đếm. Tổng bậc tăng thêm {2*k}, thành {2*(n+3+k)}.")
    yield "trees", "tree", (
        f"Có {n+4} chòi nghỉ nối với nhau bằng những lối mòn. Giữa hai chòi bất kỳ chỉ có một đường đi đơn. Có mấy lối nối trực tiếp?",
        f"Sơ đồ là một cây. Tính từ chòi đầu, mỗi chòi mới cần đúng một lối nối vào phần đã có, nên có {n+3} lối.",
        "Nếu nối thêm hai chòi cũ vốn chưa kề nhau thì sao?",
        "Giữa chúng đã có đường đi. Ghép đường đó với lối mới sẽ khép thành một vòng.")
    yield "shortest_path", "route", (
        f"Từ bến đến chợ chỉ có hai lối: đi thẳng {a+b} phút hoặc qua cầu, hai chặng mất {a} và {k} phút. Nhanh nhất là mấy phút?",
        f"Thời gian qua cầu là {a+k} phút. So với lối thẳng, đi qua cầu tiết kiệm được {b-k} phút.",
        "Nếu ở cầu phải đợi đúng bằng phần thời gian vừa tiết kiệm?",
        "Lúc ấy hai lối mất thời gian bằng nhau. Đường qua cầu vẫn ngắn nhất nhưng không còn là lựa chọn duy nhất.")
    yield "congruence", "mod", (
        f"Bảng điện lần lượt bật {k} màu rồi quay về màu đầu. Đánh số màu từ 0. Sau {a+b} lần chuyển kể từ màu 0, bảng ở màu số mấy?",
        f"Mỗi vòng trọn đưa bảng về màu ban đầu. Lấy số lần chuyển chia cho độ dài vòng, số dư là { (a+b)%k}.",
        f"Nếu bấm thêm đúng {k} lần?",
        "Bảng đi qua trọn một vòng nên trở về đúng màu vừa tìm. Hai số lần bấm chênh nhau một bội của độ dài vòng.")
    yield "linear_equations", "linear", (
        f"Tiệm in thu {a} nghìn tiền làm khuôn, mỗi tấm thiệp thêm {k} nghìn. Hóa đơn {a+k*n} nghìn ứng với mấy tấm?",
        f"Trừ tiền khuôn thì riêng phần in là {k*n} nghìn. Chia phần này cho giá mỗi tấm được {n} tấm thiệp.",
        f"Nếu không phải làm khuôn mới và chỉ đặt thêm {k} tấm, cần trả thêm bao nhiêu?",
        f"Khuôn cũ dùng lại được nên khoản thêm chỉ phụ thuộc số thiệp. Tiệm thu thêm {k*k} nghìn đồng.")
    yield "quadratics", "roots", (
        f"Hai cạnh nguyên dương của khung ảnh có tổng {a+k} cm và tích {a*k} cm². Tìm hai cạnh bằng cách lập phương trình.",
        f"Gọi một cạnh là x thì hai cạnh là nghiệm của x² − {a+k}x + {a*k} = 0. Tách thành tích hai nhân tử cho hai độ dài {k} cm và {a} cm.",
        "Đổi tên chiều dài và chiều rộng có sinh ra khung khác không?",
        "Hai nghiệm chỉ đổi vai cho nhau. Kích thước của khung vẫn là cùng một cặp độ dài.")
    yield "geometry", "triangle", (
        f"Mảnh bìa tam giác có đáy {2*n} cm. Đỉnh đối diện cách đường thẳng chứa đáy {k} cm. Mảnh bìa rộng bao nhiêu xăng-ti-mét vuông?",
        f"Ghép với một tam giác bằng nó sẽ được hình bình hành cùng đáy và chiều cao. Diện tích mảnh bìa bằng {2*n} × {k} : 2 = {n*k} cm².",
        "Dời đỉnh song song với đáy mà giữ nguyên hai đầu đáy thì sao?",
        "Khoảng cách vuông góc tới đáy vẫn vậy. Diện tích giữ nguyên dù hình dạng có thể thay đổi.")
    yield "progressions", "steps", (
        f"Bậc ghế đầu có {a} chỗ, mỗi bậc sau nhiều hơn {k} chỗ. Bậc thứ {n} có mấy chỗ?",
        f"Từ bậc đầu đến bậc cần tìm có {n-1} lần tăng. Cộng phần tăng vào số chỗ ban đầu được {a+k*(n-1)} chỗ.",
        "Vì sao không tính một lần tăng ngay ở bậc đầu?",
        "Số chỗ ban đầu đã cho sẵn. Chỉ khi bước sang bậc kế tiếp mới có thêm chỗ.")
    yield "pigeonhole", "pockets", (
        f"Chia {k*n+1} hạt cườm vào {n} ngăn. Dù chia thế nào, chắc chắn có ngăn chứa ít nhất bao nhiêu hạt? Tìm mức cao nhất có thể cam kết.",
        f"Nếu mỗi ngăn chỉ nhận tối đa {k} hạt thì còn thừa một hạt. Rải đều rồi đặt hạt dư vào một ngăn cho thấy mức bảo đảm vừa đúng là {k+1} hạt.",
        "Có biết trước ngăn nào sẽ đạt mức đó không?",
        "Chỉ biết phải tồn tại một ngăn như vậy. Đổi cách rải hạt có thể đổi ngăn chứa nhiều nhất.")


# (element, proton count, mass number); the atom in each exercise is neutral.
NUCLIDES = (("cacbon",6,12),("nitơ",7,15),("oxi",8,18),("natri",11,23),
            ("magie",12,25),("nhôm",13,27),("silic",14,29),("photpho",15,31),
            ("lưu huỳnh",16,34),("clo",17,37),("kali",19,41),("canxi",20,44),
            ("sắt",26,56),("đồng",29,65),("kẽm",30,66),("neon",10,22),
            ("agon",18,40),("bo",5,11),("liti",3,7),("flo",9,19))
SOLUTES = (("đường glucozơ",180),("muối ăn",58.5),("đường saccarozơ",342),
           ("kali clorua",74.5),("natri hiđrocacbonat",84))


def chem_cases(i):
    name,z,a = NUCLIDES[i % len(NUCLIDES)]
    yield "atomic_structure", "nucleus", (
        f"Một nguyên tử {name} trung hòa có {z} proton và số khối {a}. Trong hạt nhân có mấy neutron?",
        f"Số khối đếm cả proton lẫn neutron. Bỏ phần proton ra thì còn {a-z} neutron.",
        f"Nguyên tử {name} ấy còn có bao nhiêu electron khi đang trung hòa?",
        f"Nguyên tử trung hòa nên điện tích âm của electron vừa đủ bù điện tích dương. Có {z} electron.")
    sol,m = SOLUTES[i % len(SOLUTES)]
    n = 2 + i
    yield "amount", "mol", (
        f"Cân được {vi(n*m)} g {sol} tinh khiết, biết M bằng {vi(m)} g/mol. Mẫu này ứng với mấy mol?",
        f"Mỗi mol có khối lượng {vi(m)} g. Lấy khối lượng đã cân chia cho khối lượng một mol, ta được {n} mol.",
        f"Lấy bớt {vi(m/2)} g từ mẫu {sol} ấy thì trong phần lấy ra có mấy mol?",
        f"Phần lấy ra nặng đúng một nửa khối lượng của một mol {sol}. Lượng chất lấy ra là 0,5 mol.")
    v = 125*(i+1)
    c = (2+i%9)/4
    yield "molarity", "molar", (
        f"Có {vi(v*c/1000)} mol {sol} trong {v} mL dung dịch. Nồng độ mol bằng bao nhiêu?",
        f"Thể tích dung dịch là {vi(v/1000)} L. Chia lượng chất tan cho thể tích ấy được {vi(c)} mol/L.",
        f"Thêm nước đến khi thể tích đạt {v*4} mL thì sao?",
        f"Lượng chất tan giữ nguyên còn thể tích tăng gấp bốn. Nồng độ mới là {vi(c/4)} mol/L.")
    total = (i+3)*100
    mass = (i+3)*(4+i)
    yield "mass_fraction", "percent", (
        f"Mẫu nước đường nặng {total} g, trong đó có {mass} g đường. Đường chiếm mấy phần trăm khối lượng?",
        f"Mẫu đem cân đã gồm cả nước lẫn đường. Phần trăm khối lượng đường là {vi(100*mass/total)}%.",
        f"Muốn cân riêng nước trong mẫu {total} g này thì dự kiến được bao nhiêu gam, biết mẫu chỉ gồm nước và đường?",
        f"Đường đã chiếm {mass} g trong số cân chung. Khối lượng nước còn lại là {total-mass} g.")
    h = 2+i%5
    factor = (1,2,4,5)[(i//5)%4]
    yield "acidity", "ph", (
        f"Hai dung dịch loãng có pH lần lượt là {h} và {h+factor}, cùng nhiệt độ. Hoạt độ ion H⁺ ở mẫu đầu gấp mấy lần mẫu sau?",
        f"Mỗi nấc pH tăng ứng với hoạt độ H⁺ giảm mười lần. Hai mẫu cách nhau {factor} nấc, nên tỉ số là {10**factor}.",
        "Chỉ nhìn khoảng cách giữa hai số pH thì có biết mẫu nào axit hơn không?",
        "Khoảng cách cho biết độ chênh. Phải nhìn cả thứ tự: mẫu có pH thấp hơn có hoạt độ H⁺ lớn hơn.")
    # Ratios follow the equation, even if the sample size is fractional.
    y = (i+1)/2
    yield "stoichiometry", "water", (
        f"Trên giấy, xét phản ứng 2H₂ + O₂ → 2H₂O. Muốn tạo {vi(2*y)} mol nước theo đúng phương trình thì cần bao nhiêu mol O₂?",
        f"Hệ số cho biết lượng O₂ bằng một nửa lượng nước tạo thành. Cần {vi(y)} mol O₂.",
        "Có đọc hệ số ấy thành tỉ lệ khối lượng được không?",
        "Các hệ số đếm phân tử hoặc mol. Muốn đổi sang khối lượng còn phải nhân với khối lượng mol của từng chất.")
    yield "hydrocarbons", "alkane", (
        f"Một ankan mạch hở có {n} nguyên tử cacbon trong mỗi phân tử. Phân tử ấy có mấy nguyên tử hiđro?",
        f"Trong mạch no không vòng, số nguyên tử hiđro bằng hai lần số cacbon rồi cộng hai. Phân tử này có {2*n+2} nguyên tử hiđro.",
        f"Nếu vẫn dùng {n} cacbon ấy mà khép lại thành một vòng chỉ có liên kết đơn?" if n>=3 else "Liên kết giữa hai cacbon trong ankan thuộc loại nào?",
        f"Hai đầu mạch nối với nhau và mất tổng cộng hai hiđro. Số hiđro còn {2*n}." if n>=3 else "Hai cacbon nối với nhau bằng liên kết đơn. Các hóa trị còn lại được lấp bằng hiđro.")
    raw = 15 + 2*i
    yield "solubility", "crystals", (
        f"Ở nhiệt độ đang xét, 100 g nước hòa tan tối đa {raw} g một loại muối. Cho {raw*2+n} g muối vào 200 g nước, khuấy đến cân bằng. Còn mấy gam rắn?",
        f"Lượng nước trong cốc giữ được tối đa {raw*2} g muối tan. Phần còn ở đáy là {n} g.",
        "Nếu vẫn thấy tinh thể dưới đáy thì có nghĩa là muối không tan à?",
        "Một phần muối đã tan. Khi dung dịch bão hòa, lượng thêm vượt sức hòa tan mới còn ở dạng rắn.")
    yield "gas_volume", "gas", (
        f"Trong mô hình khí lí tưởng, một mẫu khí chiếm {n*3} L ở áp suất {n} kPa. Giữ nhiệt độ và lượng khí cố định, tăng áp suất đến {n*3} kPa. Thể tích mới là bao nhiêu?",
        f"Tích áp suất với thể tích giữ nguyên. Áp suất tăng gấp ba nên thể tích giảm còn {n} L.",
        "Nếu khí thoát ra trong lúc nén thì phép suy ra ấy còn dùng được không?",
        "Mẫu khi đó đã mất bớt hạt khí. Muốn tính thể tích mới còn phải biết lượng khí còn lại.")


def bio_cases(i):
    n, r = 4+i, 1+i%5
    yield "mitosis", "mitosis", (
        f"Theo dõi {n} tế bào ở mô phân sinh. Tất cả cùng nguyên phân {r} đợt, không tế bào nào chết. Cuối cùng có mấy tế bào?",
        f"Sau mỗi đợt, mỗi tế bào cho hai tế bào con. Nhân đôi số ban đầu qua từng đợt thì có {n*2**r} tế bào.",
        "Số tế bào tăng như thế có làm bộ nhiễm sắc thể trong từng nhân tăng theo không?",
        "Các nhiễm sắc thể đã được sao chép rồi chia đều. Mỗi nhân con vẫn giữ bộ nhiễm sắc thể như nhân mẹ.")
    yield "meiosis", "haploid", (
        f"Ở một loài giả định, tế bào sinh tinh có bộ lưỡng bội gồm {2*n} nhiễm sắc thể. Mỗi tinh tử sau giảm phân bình thường mang mấy chiếc?",
        f"Từng cặp tương đồng đã phân li, mỗi tinh tử chỉ nhận một chiếc từ mỗi cặp. Bộ đơn bội có {n} nhiễm sắc thể.",
        f"Nếu có {r} tế bào sinh tinh ban đầu cùng hoàn tất giảm phân?",
        f"Mỗi tế bào ban đầu cho bốn tinh tử. Cả nhóm tạo ra {r*4} tinh tử.")
    seq = "".join("ATGX"[(i // (4**j) + j + i*j) % 4] for j in range(7))
    complement = seq.translate(str.maketrans("ATGX","TAXG"))
    yield "dna_copy", "dna", (
        f"Trên sơ đồ nhân đôi, một đoạn mạch khuôn viết từ trái sang phải là 3′-{seq}-5′. Mạch ADN mới nằm đối diện được ghi thế nào theo cùng chiều nhìn?",
        f"Mạch mới là 5′-{complement}-3′. Hai mạch ngược chiều nhau và các bazơ đối diện bắt cặp theo nguyên tắc bổ sung.",
        "Có phải cả hai mạch của phân tử con đều mới tạo thành?",
        "Mỗi phân tử con giữ một mạch cũ của phân tử mẹ. Mạch còn lại được tổng hợp dựa trên mạch cũ ấy.")
    yield "transcription", "rna", (
        f"Một đoạn ADN dùng làm khuôn phiên mã có thứ tự 3′-{seq}-5′. Viết đoạn ARN tương ứng theo chiều tổng hợp được không?",
        f"Đoạn ARN là 5′-{complement.replace('T','U')}-3′. Khi gặp A trên khuôn, enzim lắp U vào ARN.",
        "Nếu nhìn mạch ADN không dùng làm khuôn theo chiều của ARN thì thấy gì?",
        "Mạch đó cũng bổ sung với mạch khuôn. Viết theo chiều của ARN, nó có cùng trình tự, riêng các vị trí U được thay bằng T.")
    codons = "GUU GUX GUA GUG GXU GXX GXA GXG GGU GGX GGA GGG XUU XUX XUA XUG AXU AXX AXA AXG".split()
    codon = codons[i%len(codons)]
    yield "translation", "anticodon", (
        f"Trên sơ đồ dịch mã chỉ xét bắt cặp bổ sung chuẩn. Với bộ ba 5′-{codon}-3′ của mARN, ghi bộ ba đối mã từ trái sang phải ngay bên dưới thế nào?",
        f"Ghi 3′-{codon.translate(str.maketrans('AUGX','UAXG'))}-5′. Viết ngược chiều hai đầu giúp từng bazơ của tARN nằm đúng dưới bazơ mà nó bắt cặp.",
        "Axit amin có tự tìm đến bộ ba trên mARN không?",
        "tARN mang axit amin đến ribôxôm. Bộ ba đối mã của tARN nhận biết bộ ba tương ứng trên mARN.")
    pairs = (("AA","Aa"),("Aa","Aa"),("Aa","aa"),("aa","aa"),("AA","aa"),("AA","AA"))
    p,q = pairs[i%6]
    target = ("Aa","aa","AA")[(i//6 + i)%3]
    labels = {"Aa": "dị hợp", "AA": "đồng hợp trội", "aa": "đồng hợp lặn"}
    offspring = ["".join(sorted((x,y))) for x in p for y in q]
    prob = Fraction(offspring.count(target),4)
    yield "mendel_one", "genotype", (
        f"Ở đậu, đem cây {labels[p]} {p} lai với cây {labels[q]} {q}. Nếu hai alen phân li đều và thụ tinh ngẫu nhiên, xác suất một hạt có kiểu gen {labels[target]} {target} là bao nhiêu?",
        f"Ghép từng alen cây mẹ có thể cho với từng alen của cây bố, có tính cả những tổ hợp trùng nhau. Phần tổ hợp mang kiểu gen {target} là {prob}.",
        f"Nếu một quả chỉ có {n} hạt, có bắt buộc phần hạt mang kiểu gen {target} phải đúng bằng xác suất ấy không?",
        "Đó là xác suất cho từng lần thụ tinh. Một quả ít hạt có thể cho tỉ lệ quan sát lệch khá xa.")
    first,second = (("Aa","Aa"),("Aa","aa"),("Aa","AA"))[i%3]
    left,right = (("Bb","bb"),("Bb","Bb"),("BB","Bb"))[(i//3)%3]
    recess_a, recess_b = bool(i%2), bool(i%4<2)
    ta,tb = ("lặn" if recess_a else "trội"),("lặn" if recess_b else "trội")
    pa = Fraction(first.count("a")*second.count("a"),4)
    pb = Fraction(left.count("b")*right.count("b"),4)
    pa,pb = pa if recess_a else 1-pa, pb if recess_b else 1-pb
    yield "mendel_two", "phenotype", (
        f"Cho cây {first+left} lai với cây {second+right}. Hai gen phân li độc lập, trội hoàn toàn. Xác suất đời con biểu hiện tính trạng {ta} ở gen A và {tb} ở gen B là bao nhiêu?",
        f"Xét riêng từng gen, xác suất kiểu hình cần tìm lần lượt là {pa} và {pb}. Do phân li độc lập, xác suất đồng thời bằng tích của chúng, tức {pa*pb}.",
        "Nếu hai gen di truyền liên kết thì còn nhân hai xác suất ấy ngay được không?",
        "Phải biết các alen đi cùng nhau trong giao tử ra sao. Giả thiết độc lập dùng trong phép nhân ban đầu lúc này cần được xét lại.")
    yield "ecological_energy", "energy", (
        f"Trong một đồng cỏ, sinh vật sản xuất tích lũy {n*1000} kJ sinh khối mới. Số liệu thực đo cho thấy {r+5}% năng lượng ấy đi vào sinh khối mới của thú ăn cỏ. Lượng đó là bao nhiêu?",
        f"Chỉ lấy phần năng lượng thực sự tích lại ở bậc kế tiếp. Nhân theo tỉ lệ đã đo được {n*10*(r+5)} kJ.",
        "Phần năng lượng chưa đi vào sinh khối của thú ăn cỏ thì đi đâu?",
        "Một phần vẫn nằm trong mô chưa bị ăn hoặc đi vào chất thải. Phần dùng cho hô hấp cuối cùng tỏa ra môi trường dưới dạng nhiệt.")
    yield "osmosis", "water_balance", (
        f"Một túi đại diện cho tế bào thực vật ban đầu nặng {n*3} g. Sau khi ngâm, lau khô mặt ngoài và cân lại được {n*3+r} g. Màng chỉ cho nước đi qua. Nước dịch chuyển ròng bao nhiêu?",
        f"Chỉ nước mới làm khối lượng túi thay đổi trong mô hình này. Túi tăng khối lượng nên nhận ròng {r} g nước.",
        "Có thể khẳng định suốt lúc ngâm không phân tử nước nào đi ra không?",
        "Nước có thể qua màng theo cả hai chiều. Cân chỉ cho biết lượng vào nhiều hơn lượng ra bao nhiêu.")
    yield "surface_volume", "cell_cube", (
        f"Mô hình tế bào hình lập phương có cạnh {n} đơn vị. Tính tỉ số diện tích bề mặt trên thể tích để so khả năng trao đổi chất.",
        f"Diện tích được tính trên sáu mặt, còn thể tích tính trên cả khối. Chia diện tích cho thể tích, ta được {Fraction(6,n)} trên mỗi đơn vị chiều dài.",
        "Nếu cạnh tăng gấp đôi mà hình vẫn như cũ?",
        "Diện tích tăng chậm hơn thể tích nên tỉ số ấy giảm một nửa. Mỗi đơn vị thể tích có ít bề mặt trao đổi hơn.")


def econ_cases(i):
    n,k = 5+i, 2+i%6
    p,q = 18+i, 45+3*i
    yield "equilibrium", "market", (
        f"Ở một chợ cà phê giả định, nếu giá là p nghìn đồng một ly thì khách muốn mua {q+2*p} − 2p ly, các quầy muốn bán {q-p} + p ly. Giá nào làm hai bên vừa khớp?",
        f"Đặt lượng muốn mua bằng lượng muốn bán rồi gom các hạng chứa p. Giá cân bằng là {p} nghìn đồng một ly, khi đó hai bên cùng giao dịch {q} ly.",
        "Nếu quầy giữ giá cao hơn mức ấy thì sao?",
        "Ở giá cao hơn, các quầy muốn bán nhiều thêm còn khách muốn mua ít đi. Một phần cà phê chào bán sẽ thiếu người mua.")
    e = k+1+i
    yield "elasticity", "elastic", (
        f"Quanh mức giá đang bán, giá gạo tăng khoảng {k}% khiến lượng khách muốn mua giảm khoảng {e}%, các yếu tố khác giữ nguyên. So hai mức thay đổi phần trăm ấy, lượng mua nhạy gấp mấy lần giá?",
        f"So phần trăm lượng thay đổi với phần trăm giá thay đổi. Độ lớn của hệ số xấp xỉ {Fraction(e,k)}, nên lượng mua phản ứng mạnh hơn giá khi tính theo phần trăm.",
        "Dấu âm biến đi đâu khi mình báo độ lớn?",
        "Giá và lượng mua đổi theo hai hướng ngược nhau nên hệ số có dấu âm. Lấy trị tuyệt đối giữ lại mức phản ứng của lượng mua.")
    yield "opportunity_cost", "alternative", (
        f"Chiều nay Thu chỉ làm được một việc: nhận may lãi {n*7} nghìn, giao hàng lãi {n*5} nghìn hoặc đi học. Nếu đi học thì phần thu nhập bỏ lỡ tính ra sao?",
        f"Hai việc có trả tiền loại trừ nhau. Chi phí cơ hội về thu nhập là khoản lãi cao nhất Thu bỏ qua, tức {n*7} nghìn đồng.",
        f"Nếu ca may lãi {n*7} nghìn đã có người khác nhận trước lúc Thu quyết định?",
        f"Lúc ấy ca may không còn khả thi. Phần thu nhập tốt nhất Thu có thể chọn thay cho việc đi học chỉ còn {n*5} nghìn đồng.")
    yield "sunk_cost", "sunk", (
        f"Chủ quán phở đã trả {n*8} nghìn tiền in tờ rơi, không lấy lại được. Bán thêm buổi tối dự kiến thu {n*13} nghìn và tốn thêm {n*k} nghìn. Mở tối đó đem lại thêm bao nhiêu tiền?",
        f"Tiền in đã mất dù quán mở hay đóng. Chỉ trừ khoản chi còn tránh được khỏi khoản thu buổi tối, còn thêm {n*(13-k)} nghìn đồng.",
        "Nếu được hoàn tiền in với điều kiện hủy buổi bán thì sao?",
        "Khoản hoàn lại trở thành lợi ích của việc đóng cửa. Khi so hai lựa chọn, chủ quán phải tính cả khoản đó.")
    yield "gdp", "real", (
        f"Một nền kinh tế nhỏ chỉ làm ra {n*10} chiếc giỏ thành phẩm năm nay. Giá năm nay {k+9} nghìn một chiếc, giá năm gốc {k+4} nghìn. GDP thực năm nay theo giá gốc là bao nhiêu?",
        f"Giữ nguyên lượng giỏ của năm nay và định giá bằng giá năm gốc. GDP thực là {n*10*(k+4)} nghìn đồng.",
        f"Vẫn {n*10} chiếc giỏ ấy, nếu tính GDP danh nghĩa thì ghi bao nhiêu?",
        f"Đem lượng giỏ đó nhân với giá bán của chính năm nay. GDP danh nghĩa là {n*10*(k+9)} nghìn đồng.")
    yield "price_index", "cpi", (
        f"Giỏ hàng cố định ở chợ có giá {n*100} nghìn đồng năm gốc, nay phải trả {n*(100+k)} nghìn. Với CPI năm gốc bằng 100, chỉ số hiện tại là bao nhiêu?",
        f"Định giá cùng một giỏ để so chi phí mua sắm. Chia chi phí hiện tại cho chi phí gốc rồi nhân một trăm, được CPI bằng {100+k}.",
        f"Nếu giỏ giá {n*100} nghìn ấy là giỏ năm ngoái, mức lạm phát đến năm nay bằng bao nhiêu?",
        f"Giỏ hàng đã đắt thêm so với năm ngoái. Tỉ lệ lạm phát theo chỉ số này là {k}%.")
    yield "labor_force", "jobless", (
        f"Khảo sát ở một phường ghi nhận {n*(100-k)} người có việc, {n*k} người chưa có việc nhưng sẵn sàng làm và đang tìm việc. Những người còn lại đều ngoài lực lượng lao động. Tỉ lệ thất nghiệp là bao nhiêu?",
        f"Mẫu số gồm cả người đang làm lẫn người thất nghiệp, tổng cộng {n*100} người. Chia số đang tìm việc cho tổng ấy được {k}%.",
        "Một người đang tìm việc nay ngừng tìm và chuyển hẳn sang học toàn thời gian thì sao?",
        "Theo cách phân loại của khảo sát này, người ấy rời lực lượng lao động. Cả tử số lẫn mẫu số của tỉ lệ đều giảm.")
    yield "bank_reserves", "reserve", (
        f"Giả sử toàn bộ {n*100} triệu đồng tiền gửi ở ngân hàng thuộc diện dự trữ bắt buộc với tỉ lệ {k}%. Khoản phải dự trữ là bao nhiêu?",
        f"Mỗi phần tiền gửi thuộc diện tính dự trữ đều chịu cùng tỉ lệ. Nhân số tiền gửi với tỉ lệ ấy được {n*k} triệu đồng.",
        f"Nếu ngân hàng đang giữ {n*k+k} triệu làm dự trữ thì vượt mức bắt buộc bao nhiêu?",
        f"Lấy số đang giữ trừ mức tối thiểu, còn vượt {k} triệu đồng. Ngân hàng có thể giữ phần dư để phòng nhu cầu rút tiền.")
    yield "comparative_advantage", "tradeoff", (
        f"Với cùng công lao động, tổ Sen làm được {n*k} giỏ tre hoặc {n} chiếu, tổ Trúc làm được {n*(k+1)} giỏ hoặc {n} chiếu. Giả sử đánh đổi đều, tổ nào có lợi thế so sánh về chiếu?",
        f"Mỗi chiếu khiến tổ Sen bớt {k} giỏ, tổ Trúc bớt {k+1} giỏ. Tổ Sen có lợi thế so sánh về chiếu vì phải hy sinh ít giỏ hơn.",
        "Hai tổ làm được số chiếu như nhau mà vẫn có lợi thế so sánh sao?",
        "Số chiếu cho biết năng suất riêng ở việc dệt chiếu. Để xét lợi thế so sánh còn phải tính công ấy làm được bao nhiêu giỏ.")
    yield "break_even", "break_even", (
        f"Gánh xôi tốn cố định {n*k} nghìn mỗi buổi. Mỗi gói bán được {k+8} nghìn, nguyên liệu và bao gói hết 8 nghìn. Phải bán bao nhiêu gói mới vừa hòa vốn?",
        f"Mỗi gói góp {k} nghìn đồng để bù khoản cố định. Chia khoản cố định cho phần góp của một gói, được {n} gói.",
        "Nếu tiền thuê chỗ tăng còn các chi phí mỗi gói giữ nguyên?",
        "Phần góp từ một gói vẫn vậy. Phải bán nhiều gói hơn mới bù đủ tiền cố định.")


def computer_cases(i):
    n,k = 19+7*i, 2+i%7
    yield "numeral_systems", "binary", (
        f"Bộ đếm đang hiện {n:b} ở hệ nhị phân. Nếu ghi ra sổ theo hệ thập phân thì ghi số nào?",
        f"Cộng trọng số của những vị trí có bit bật, tính vị trí thấp nhất từ bên phải. Giá trị là {n}.",
        f"Nếu viết thêm chữ số 0 vào bên phải dãy {n:b} thì giá trị mới bằng bao nhiêu?",
        f"Các bit cũ dịch lên một hàng có trọng số gấp đôi. Số mới bằng {2*n}.")
    yield "numeral_systems", "hex", (
        f"Một thanh ghi chứa số nguyên không dấu {n+8}. Hãy viết giá trị ấy ở hệ thập lục phân, không kèm tiền tố.",
        f"Chia liên tiếp cho mười sáu rồi đọc các chữ số dư từ cuối về đầu. Dạng hex là {n+8:X}.",
        f"Vậy muốn ghi {n+8:X} ở hệ hex thành một dãy bit thì viết thế nào?",
        f"Tách từng chữ số hex thành nhóm bốn bit, rồi bỏ các số không thừa ở đầu. Ta được {n+8:b}.")
    yield "storage_units", "kib", (
        f"Tệp ảnh chưa nén chiếm đúng {n} KiB. Đường truyền đếm theo bit, vậy riêng dữ liệu ảnh có bao nhiêu bit?",
        f"Đổi KiB sang byte được {n*1024} byte. Mỗi byte gồm tám bit, nên có tất cả {n*8192} bit.",
        "Nếu nhà mạng tính cả phần đầu gói thì số bit thực truyền thế nào?",
        "Phần đầu gói chiếm thêm chỗ trên đường truyền. Khi đó số bit gửi đi sẽ lớn hơn riêng phần ảnh.")
    yield "storage_units", "mib", (
        f"Bộ đệm chia {k+n} MiB thành các khối đúng một KiB. Có bao nhiêu khối?",
        f"Mỗi MiB chứa một nghìn không trăm hai mươi tư KiB. Vậy bộ đệm chia được {(k+n)*1024} khối.",
        "Vì sao lấy số byte chia cho một nghìn sẽ lệch?",
        "Một nghìn byte là một kB theo hệ thập phân. Khối trong bài dùng KiB, đơn vị được định nghĩa theo lũy thừa của hai.")
    yield "memory_hierarchy", "cache", (
        f"Quan sát {n} lần đọc: có {k} lần phải xuống RAM, các lần còn lại tìm thấy ngay trong cache. Có bao nhiêu lần trúng cache?",
        f"Mỗi lần đọc trong thống kê thuộc một trong hai nhóm. Trừ số lần phải xuống RAM, còn {n-k} lần trúng cache.",
        "Đưa hết dữ liệu lên thanh ghi thay cache có được không?",
        "Lệnh dùng trực tiếp được các toán hạng trong thanh ghi, nhưng số thanh ghi rất ít. Cache giữ được nhiều dữ liệu hơn để bớt lần CPU phải chờ RAM.")
    yield "complexity", "scan", (
        f"Sổ điểm có {n} tên xếp lộn xộn. Dò từng dòng để khẳng định một bạn vắng tên thì phải xem mấy dòng?",
        f"Chừng nào còn dòng chưa xem, tên cần tìm vẫn có thể nằm ở đó. Phải đọc đủ {n} dòng, nên thời gian trong trường hợp này là O(n).",
        "Nếu lưu điểm trong mảng và đã biết chính xác chỉ số phần tử?",
        "Với mảng truy cập ngẫu nhiên, có thể đến thẳng phần tử ấy. Chi phí truy cập theo chỉ số là O(1).")
    yield "complexity", "halves", (
        f"Danh sách đã sắp có {2**(i+2)} vị trí. Nếu mỗi bước loại đúng một nửa số vị trí còn xét, sau mấy bước chỉ còn một vị trí?",
        f"Chia đôi liên tiếp cho tới khi kích thước còn một. Cần {i+2} bước, nên kiểu thu hẹp này có số bước cỡ O(log n).",
        "Nếu chưa sắp, so với phần tử ở giữa có bỏ được nửa danh sách không?",
        "Chưa có thứ tự thì phần tử cần tìm có thể nằm ở bất cứ phía nào. Một phép so sánh ở giữa chưa đủ căn cứ để bỏ nguyên nửa.")
    yield "complexity", "pairs", (
        f"Chương trình so từng cặp khác nhau trong {k+n} bài nộp, mỗi cặp chỉ so một lần. Đếm số lần gọi hàm so sánh.",
        f"Ghép từng bài với các bài đứng sau nó để tránh lặp. Tổng cộng có {comb(k+n,2)} lượt so, tăng theo O(n²) nếu n là số bài.",
        "Vì chỉ lấy một nửa số cặp có thứ tự nên có hạ xuống bậc tuyến tính không?",
        "Hệ số cố định không đổi bậc tăng trưởng. Khi số bài lớn, số cặp vẫn tăng theo bình phương số bài.")
    yield "page_mapping", "page", (
        f"Bộ nhớ đánh địa chỉ theo byte, mỗi trang dài {2**k} byte. Nếu trang đầu mang số 0 thì địa chỉ {n*2**k+i%4} nằm ở trang nào, lệch bao nhiêu byte từ đầu trang?",
        f"Chia địa chỉ cho kích thước trang. Thương là số trang {n}, số dư là độ lệch {i%4} byte.",
        "Vì sao byte đầu trang có độ lệch bằng không?",
        "Độ lệch đo khoảng cách tính từ đầu trang. Byte nằm ngay tại mốc nên chưa phải tiến thêm byte nào.")
    yield "sampling_audio", "audio", (
        f"Đoạn âm thanh một kênh dài {k} giây, mỗi giây lấy {n*100} mẫu và mỗi mẫu chiếm hai byte. Bỏ qua phần đầu tệp, dữ liệu thô chiếm bao nhiêu byte?",
        f"Nhân thời lượng với tần số lấy mẫu, ta có {k*n*100} mẫu. Nhân tiếp với kích thước mẫu được {k*n*200} byte.",
        "Nếu thu hai kênh với cùng cách lấy mẫu?",
        "Mỗi thời điểm phải lưu riêng mẫu của cả hai kênh. Dung lượng dữ liệu thô tăng gấp đôi.")


def extra_math(i):
    n,k = 5+i, 2+i%5
    yield "median", "middle", (
        f"Năm tổ thu gom lần lượt {n+k}, {n-1}, {n+2*k}, {n}, {n+3*k} kg giấy. Trung vị của năm số cân là bao nhiêu?",
        f"Xếp các số cân từ nhỏ đến lớn rồi lấy số đứng giữa. Hai số ở mỗi bên, nên trung vị là {n+k} kg.",
        "Nếu tổ thu nhiều nhất kiếm thêm một bao lớn thì trung vị có đổi không?",
        "Tổ ấy vẫn đứng cuối dãy đã sắp. Số ở giữa giữ nguyên.")
    yield "gcd", "bundle", (
        f"Có {3*n} nhãn tròn và {5*n} nhãn vuông. Muốn chia hết thành nhiều phần giống hệt nhau cả về số nhãn từng loại. Nhiều nhất được mấy phần?",
        f"Cả hai lượng nhãn đều phải chia hết cho số phần. Ước chung lớn nhất là {gcd(3*n,5*n)}, cũng là số phần nhiều nhất.",
        "Mỗi phần lúc đó có mấy nhãn mỗi loại?",
        "Lấy lượng nhãn từng loại chia cho số phần. Mỗi phần có 3 nhãn tròn và 5 nhãn vuông.")
    yield "sets", "intersection", (
        f"Danh sách tập hát có {n+k} tên. Trong đó {n} bạn chỉ tập hát chứ không tập múa. Có mấy bạn thuộc giao của hai nhóm?",
        f"Giao chỉ giữ những bạn có tên ở cả hai danh sách. Từ nhóm tập hát bỏ những bạn chỉ hát, còn {k} bạn.",
        "Bạn chỉ tập múa có cần lấy ra khỏi danh sách hát nữa không?",
        "Bạn ấy vốn đã nằm ngoài danh sách hát. Bỏ thêm sẽ trừ nhầm một người.")
    yield "congruence", "divides", (
        f"Xưởng đã ép {n*k+1} chiếc lá vào sổ, mỗi sổ vừa {k} lá. Cần ép thêm ít nhất mấy lá để cuốn cuối cũng đầy?",
        f"Cuốn cuối mới có một lá. Thêm {k-1} lá nữa thì tổng số lá chia hết cho số lá mỗi sổ.",
        "Nếu bỏ bớt lá thay vì ép thêm thì ít nhất phải bỏ mấy lá?",
        "Chỉ cần bỏ chiếc lá lẻ. Khi đó các cuốn còn lại đều đầy.")


def extra_chem(i):
    n,k = 2+i, 2+i%5
    yield "isotope_average", "isotopes", (
        f"Mô hình một nguyên tố có hai đồng vị khối lượng {n*2} u và {n*2+2} u. Cứ bốn nguyên tử thì có một nguyên tử nặng. Khối lượng trung bình bằng bao nhiêu?",
        f"Tính cả ba nguyên tử nhẹ và một nguyên tử nặng rồi chia đều cho bốn. Trung bình là {vi(n*2+0.5)} u.",
        "Có cần tìm một nguyên tử mang đúng khối lượng trung bình ấy không?",
        "Giá trị trung bình mô tả cả mẫu. Từng nguyên tử trong mô hình chỉ có một trong hai khối lượng đã cho.")
    yield "calorimetry", "heat", (
        f"Có {n*10} g nước tăng nhiệt độ thêm {k} °C. Lấy nhiệt dung riêng bằng 4,2 J trên mỗi gam cho mỗi độ. Nước thu bao nhiêu nhiệt nếu chưa chuyển thể?",
        f"Tính nhiệt cần cho từng gam rồi nhân với khối lượng nước. Mẫu đã thu {42*n*k} J.",
        "Cùng khối lượng và cùng độ tăng nhiệt, thay nước bằng chất khác có giữ nguyên kết quả được không?",
        "Phải biết nhiệt dung riêng của chất mới. Đại lượng ấy cho biết một gam chất cần bao nhiêu nhiệt để tăng một độ.")
    yield "molarity", "dilution", (
        f"Lấy {25*n} mL dung dịch muối có nồng độ {vi(k/10)} mol/L rồi thêm nước đến đúng {25*n*k} mL. Nồng độ cuối bằng bao nhiêu?",
        f"Số mol muối được giữ lại trong thể tích lớn gấp {k} lần. Nồng độ sau pha loãng là 0,1 mol/L.",
        "Có thể hiểu con số thể tích cuối là lượng nước phải rót vào không?",
        "Đó là thể tích của cả dung dịch sau khi pha. Phần dung dịch ban đầu cũng chiếm chỗ trong bình.")
    yield "mass_fraction", "mix", (
        f"Trộn {10*n} g nước đường {k}% với đúng {10*n} g nước đường {k+4}%. Không có hao hụt. Đường chiếm bao nhiêu phần trăm hỗn hợp?",
        f"Hai phần dung dịch nặng bằng nhau nên mỗi phần góp cùng một trọng số. Nồng độ phần trăm sau trộn bằng trung bình hai nồng độ, tức {k+2}%.",
        "Nếu một phần nặng gấp đôi phần kia thì còn lấy trung bình cộng đơn giản được không?",
        "Phần nặng hơn đóng góp nhiều khối lượng hơn. Phải cộng khối lượng đường của từng phần rồi chia cho tổng khối lượng hỗn hợp.")
    yield "stoichiometry", "limiting", (
        f"Trong bài tính về quá trình tạo nước, có {2*n} mol H₂ và {n+k} mol O₂. Theo phương trình 2H₂ + O₂ → 2H₂O, sau phản ứng hoàn toàn còn dư bao nhiêu mol O₂?",
        f"Lượng hiđro có mặt chỉ kết hợp được với {n} mol O₂. Lấy lượng oxi ban đầu trừ phần đã phản ứng thì dư {k} mol O₂.",
        "Nếu lấy toàn bộ oxi ban đầu để tính lượng nước thì vướng ở đâu?",
        "Một phần oxi không có đủ hiđro để phản ứng. Lượng sản phẩm bị giới hạn bởi hiđro.")


def extra_bio(i):
    n,k = 4+i, 2+i%5
    yield "population_density", "density", (
        f"Trong ô khảo sát rộng {n} m² có {n*k} cây cói. Nếu báo mật độ theo mét vuông, nên ghi thế nào?",
        f"Chia số cá thể đếm được cho diện tích đã khảo sát. Mật độ ở ô này là {k} cây/m².",
        "Từ một ô mọc dày có suy ra cả bãi cũng dày như vậy được không?",
        "Cói có thể mọc thành từng đám. Cần lấy thêm ô ở các vị trí đại diện trước khi ước tính cho cả bãi.")
    yield "enzyme_rate", "rate", (
        f"Trong {n} phút đầu của một phép đo enzim, lượng sản phẩm tăng từ {k} lên {k+n*(k+1)} micromol. Tốc độ tạo sản phẩm trung bình là bao nhiêu?",
        f"Chỉ phần sản phẩm tăng thêm mới do quãng thời gian đang xét đóng góp. Chia phần tăng ấy cho số phút, được {k+1} micromol/phút.",
        "Có thể nhân tốc độ đó với thời gian bất kỳ để dự báo lượng sản phẩm không?",
        "Cơ chất có thể vơi dần và tốc độ có thể đổi. Phép đo chỉ cho tốc độ trung bình trong khoảng đã quan sát.")
    yield "meiosis", "chromatids", (
        f"Một tế bào có {2*n} nhiễm sắc thể ở đầu kì giữa I. Mỗi nhiễm sắc thể gồm hai crômatit chị em. Trong tế bào có mấy crômatit?",
        f"Mỗi nhiễm sắc thể đã nhân đôi nhưng các crômatit chị em còn gắn nhau. Tổng số crômatit là {4*n}.",
        "Ở lần phân bào đầu, cái gì tách về hai cực?",
        "Hai nhiễm sắc thể tương đồng của mỗi cặp phân li. Các crômatit chị em thường còn đi cùng nhau đến lần phân bào sau.")
    yield "dna_copy", "base_pairs", (
        f"Một đoạn ADN hai mạch có {n*10} cặp bazơ, trong đó {n+k} cặp là G với X. Có bao nhiêu nuclêôtit loại A trên cả đoạn?",
        f"Mọi cặp còn lại đều là A với T và mỗi cặp như vậy góp đúng một A. Trên cả đoạn có {n*10-n-k} nuclêôtit loại A.",
        f"Biết cả đoạn có {n*10-n-k} A rồi, có thể bảo riêng mạch bên trái chứa đúng từng ấy A không?",
        "Mỗi A có thể nằm trên một trong hai mạch. Số liệu về các cặp chưa cho biết A nằm ở phía nào.")


def extra_econ(i):
    n,k = 5+i, 2+i%5
    yield "productivity", "productivity", (
        f"Tổ sấy chuối làm được {n*k*4} kg hàng đạt chuẩn trong {n*4} giờ công. Năng suất tính theo một giờ công bằng bao nhiêu?",
        f"Lấy lượng hàng đạt chuẩn chia cho tổng thời gian lao động của cả tổ. Mỗi giờ công tạo ra trung bình {k} kg.",
        "Nếu tuyển thêm người và sản lượng tăng đúng cùng tỉ lệ với giờ công?",
        "Tử số và mẫu số tăng cùng tỉ lệ. Năng suất theo giờ công vẫn như cũ.")
    yield "simple_interest", "interest", (
        f"Chị Liên gửi {n*10} triệu đồng đúng một năm với lãi đơn cố định {k}% một năm. Giả sử không thu phí, khoản lãi là bao nhiêu?",
        f"Tiền gốc được hưởng lãi trong trọn một năm. Nhân vốn ban đầu với lãi suất, được {vi(n*k/10)} triệu đồng tiền lãi.",
        "Vì sao số dư khi nhận về lại lớn hơn khoản vừa tính?",
        "Khoản vừa tính chỉ là tiền lãi. Số dư cuối kì còn có cả phần vốn chị Liên gửi ban đầu.")
    yield "fiscal_policy", "budget", (
        f"Trong mô hình ngân sách chỉ có thuế và chi tiêu, huyện dự kiến thu {n*10} tỉ và chi {n*10+k} tỉ. Khoản thâm hụt là bao nhiêu?",
        f"Chi lớn hơn thu nên phải tìm nguồn bù phần chênh. Mức thâm hụt trong kì này là {k} tỉ đồng.",
        "Có thể đọc số đó thành tổng nợ mà huyện đang có không?",
        "Thâm hụt tính phần thiếu trong một kì. Nợ đang có còn phụ thuộc số đã vay và đã trả qua các kì trước.")
    yield "price_index", "inflation", (
        f"CPI của thị trấn đang ở mức {n*20}, sang năm thành {n*(20+k)}. Với cùng năm gốc, mức tăng giá theo CPI giữa hai năm là mấy phần trăm?",
        f"So phần chỉ số tăng thêm với chỉ số ở đầu kì. Tỉ lệ lạm phát của quãng này là {k*5}%.",
        "Nếu đổi năm gốc và nhân cả hai chỉ số với cùng hệ số thì sao?",
        "Tỉ số giữa hai mức giá không đổi. Tốc độ tăng tính từ hai chỉ số vì thế vẫn vậy.")


def extra_computer(i):
    n,k = 5+i, 2+i%5
    yield "parity", "parity", (
        f"Dãy dữ liệu {n*7:08b} cần thêm một bit kiểm tra chẵn. Phải thêm bit nào để tổng số bit bật là số chẵn?",
        f"Trong phần dữ liệu có {(n*7).bit_count()} bit bật. Bit kiểm tra phải là {(n*7).bit_count()%2} để tổng cuối cùng chẵn.",
        "Nếu hai bit khác nhau cùng bị lật thì phép kiểm tra có nhận ra không?",
        "Lật hai bit vẫn giữ tính chẵn lẻ của tổng. Lỗi kiểu đó có thể lọt qua phép kiểm tra này.")
    yield "compression", "compress", (
        f"Tệp bản đồ trước khi nén dài {n*k} MiB, sau khi nén còn {n} MiB. Nếu lấy kích thước gốc chia cho kích thước nén thì được bao nhiêu?",
        f"Dùng cùng đơn vị cho hai kích thước rồi chia. Tệp ban đầu lớn gấp {k} lần bản nén.",
        "Con số ấy có đủ để biết nén xong có mất nét hay không?",
        "Nó chỉ so kích thước hai tệp. Muốn biết có khôi phục chính xác dữ liệu gốc phải xem cách nén.")
    yield "cpu", "cycles", (
        f"Đo một đoạn lệnh chạy hết {n*k} chu kì trên CPU giả định có xung nhịp {k} MHz ổn định. Đoạn lệnh mất mấy microgiây?",
        f"Trong mỗi microgiây có {k} chu kì. Lấy số chu kì đã đếm chia cho tốc độ ấy, được {n} microgiây.",
        "Hai CPU cùng xung nhịp có chắc chạy đoạn lệnh nhanh như nhau không?",
        "Hai CPU có thể cần số chu kì khác nhau cho cùng công việc. Còn phải tính cả những chu kì chờ dữ liệu.")
    yield "relational_keys", "join", (
        f"Bảng bạn đọc có {n} người, mỗi người có đúng {k} phiếu mượn. Mỗi phiếu tham chiếu đến một mã bạn đọc hợp lệ. Nối hai bảng theo mã rồi đếm dòng thì được bao nhiêu?",
        f"Mỗi phiếu tìm thấy đúng một bạn đọc nhờ khóa chính bên bảng bạn đọc. Kết quả có {n*k} dòng.",
        f"Trong ví dụ này mỗi mã bạn đọc xuất hiện {k} lần trong bảng phiếu. Thế có vi phạm quy tắc về khóa không?",
        "Một người có thể mượn nhiều lần nên khóa ngoại được phép lặp. Mỗi phiếu vẫn cần mã riêng để nhận diện lần mượn.")


def mechanism_cases(i):
    traits = (("vỏ tím","vỏ nhạt"), ("hạt tròn","hạt dài"), ("lá rộng","lá hẹp"),
              ("hoa đỏ","hoa kem"), ("cuống dài","cuống ngắn"), ("quả trơn","quả nhám"))
    dominant, recessive = traits[i%len(traits)]
    p,q = (("Aa","Aa"), ("Aa","aa"), ("AA","Aa"))[i//len(traits)%3]
    p_dom = Fraction(1) - Fraction(p.count("a")*q.count("a"),4)
    yield "mendel_one", "dominance", (
        f"Ở một giống cây giả định, {dominant} trội hoàn toàn so với {recessive}. Lai {p} với {q}, hai alen phân li đều. Xác suất cây con có {dominant} là bao nhiêu?",
        f"Chỉ cây mang hai alen lặn mới có {recessive}. Gộp các tổ hợp có ít nhất một alen trội, xác suất có {dominant} là {p_dom}.",
        f"Nếu nhìn thấy cây con có {recessive}, có đoán được kiểu gen không?" if p_dom<1 else f"Cây con có {dominant} có chắc mang hai alen trội?",
        "Trong mô hình trội hoàn toàn này, kiểu hình lặn chỉ ứng với kiểu gen aa. Cây nhận một alen lặn từ mỗi bên." if p_dom<1 else "Cây dị hợp cũng biểu hiện tính trạng trội. Chỉ nhìn kiểu hình chưa phân biệt được AA với Aa.")
    n,k = 2+i, 1+i%4
    yield "photosynthesis", "net_oxygen", (
        f"Khi chiếu sáng, một mẫu tảo tạo {3*n+k} micromol oxi mỗi phút và hô hấp tiêu thụ {k} micromol mỗi phút. Nếu chỉ có hai quá trình đó, lượng oxi trong bình tăng mỗi phút bao nhiêu?",
        f"Máy đo chỉ thấy phần oxi còn lại sau khi trừ lượng tảo đã dùng. Bình tăng ròng {3*n} micromol mỗi phút.",
        "Nếu chỉ đọc mức tăng ròng rồi gọi đó là toàn bộ oxi do quang hợp tạo ra?",
        "Sẽ bỏ sót phần oxi vừa tạo ra đã bị hô hấp tiêu thụ. Phải cộng phần tiêu thụ trở lại mới ước tính được lượng tạo ra.")
    yield "food_web", "web", (
        f"Trong lưới thức ăn giả định, một loài chim ăn sâu thuộc {n} loài và quả của {k} loài cây. Nếu vẽ mỗi loài thành một nút, có bao nhiêu mũi tên thức ăn đi vào nút chim?",
        f"Mỗi loại nguồn thức ăn thuộc một loài riêng nên góp một mũi tên tới chim. Có cả thảy {n+k} mũi tên đi vào.",
        "Có cần biết mỗi loài sâu có bao nhiêu con trước khi vẽ không?",
        "Mỗi nút ở đây biểu diễn cả một loài. Số cá thể ảnh hưởng lượng thức ăn chứ không tự tạo thêm một liên kết giữa hai loài.")


def transfer_cases(domain, i):
    n,k = i+3, 2+i%4
    if domain == "math":
        yield "progressions", "steps_back", (
            f"Hàng ghế thứ {n} ở rạp có {n*k+8} chỗ. Mỗi hàng sau hơn hàng liền trước {k} chỗ. Hàng đầu có bao nhiêu chỗ?",
            f"Lùi về hàng đầu phải bớt chỗ qua {n-1} khoảng. Hàng đầu có {8+k} chỗ.",
            "Nếu hai hàng kề nhau có khi hơn, khi kém thì còn lùi theo cách đó không?",
            "Phải biết từng lần thay đổi. Không thể dùng cùng một bước trừ khi khoảng chênh không cố định.")
        yield "pigeonhole", "guarantee", (
            f"Có {n} màu chỉ. Cần rút ít nhất mấy cuộn để dù các màu xuất hiện thế nào cũng có một màu xuất hiện ít nhất {k} lần? Trong kho mỗi màu đều có nhiều cuộn.",
            f"Ta vẫn có thể rút {n*(k-1)} cuộn mà từng màu còn thiếu một cuộn mới đạt mức yêu cầu. Cuộn tiếp theo buộc một màu chạm mức ấy, nên cần {n*(k-1)+1} cuộn.",
            "Nếu được nhìn màu và tự tay chọn thì có cần rút nhiều đến thế không?",
            "Mức vừa tính dành cho tình huống bất lợi nhất khi không kiểm soát màu. Được chọn thì có thể lấy ngay các cuộn cùng màu.")
    elif domain == "chem":
        yield "gas_volume", "gas_temp", (
            f"Khí lí tưởng trong xilanh có pít-tông tự do chiếm {n*2} L ở 300 K. Giữ nguyên áp suất và lượng khí, làm nhiệt độ lên 450 K. Khí chiếm thể tích nào?",
            f"Thể tích tăng theo cùng tỉ lệ với nhiệt độ tuyệt đối. Nhân thể tích cũ với tỉ số nhiệt độ cuối trên nhiệt độ đầu, được {n*3} L.",
            "Vì sao phải giữ được áp suất trong lúc thay đổi nhiệt độ?",
            "Nếu áp suất cũng đổi, thể tích phụ thuộc cả áp suất mới. Chỉ tỉ số nhiệt độ khi ấy chưa đủ.")
        yield "isotope_average", "heavy_share", (
            f"Hai đồng vị giả định có khối lượng {2*n} u và {2*n+4} u. Khối lượng trung bình trong mẫu là {2*n+1} u. Đồng vị nặng chiếm bao nhiêu phần trăm số nguyên tử?",
            f"Trung bình chỉ nhích lên một phần tư khoảng cách từ đồng vị nhẹ đến đồng vị nặng. Vì vậy đồng vị nặng chiếm 25%.",
            "Đó có phải cũng là phần trăm khối lượng do đồng vị nặng đóng góp?",
            "Tỉ lệ vừa tính đếm nguyên tử. Mỗi nguyên tử nặng góp nhiều khối lượng hơn nên phần khối lượng của nó lớn hơn phần số lượng.")
    elif domain == "bio":
        yield "osmosis", "loss", (
            f"Túi màng chỉ cho nước đi qua nặng {n*10} g lúc đầu. Sau khi ngâm và thấm khô mặt ngoài, túi nhẹ đi {k} g. Khối lượng cuối là bao nhiêu và nước đi ròng theo chiều nào?",
            f"Túi còn {n*10-k} g. Phần giảm là nước thoát ròng từ trong túi ra ngoài.",
            "Nếu cân cả nước còn bám ngoài túi thì phép đo lệch thế nào?",
            "Nước bám ngoài làm số chỉ cuối lớn hơn khối lượng thực của túi đã thấm khô. Mức mất nước bị đánh giá thấp.")
        yield "population_density", "frame", (
            f"Trong {k} ô vuông bằng nhau, mỗi ô rộng {n} m², nhóm khảo sát đếm được cả thảy {k*n*(k+1)} cây mạ. Mật độ trung bình trên phần ruộng đã đo là bao nhiêu?",
            f"Tổng diện tích đã đếm là {n*k} m². Chia số cây cho phần diện tích đó, có trung bình {k+1} cây/m².",
            "Mật độ trung bình có đòi các ô chứa đúng số cây bằng nhau không?",
            "Các ô có thể thưa dày khác nhau. Giá trị trung bình chỉ chia tổng số cây cho toàn bộ diện tích đã khảo sát.")
    elif domain == "econ":
        yield "comparative_advantage", "exchange", (
            f"Để dệt một chiếu, tổ Bờ Tre bỏ lỡ {n} giỏ còn tổ Bờ Dừa bỏ lỡ {n+k} giỏ. Hai tổ đang cân nhắc đổi một chiếu lấy {n+1} giỏ. Tổ nào nên dệt để đem đổi?",
            f"Bờ Tre hy sinh ít giỏ hơn nên có lợi thế so sánh về chiếu. Đổi theo giá đã nêu giúp Bờ Tre lời 1 giỏ so với tự đan, còn Bờ Dừa bớt tốn {k-1} giỏ so với tự dệt.",
            "Nếu giá đổi đúng bằng số giỏ Bờ Tre phải bỏ lỡ thì sao?",
            "Bờ Tre chỉ vừa bù đủ chi phí cơ hội. Khi bỏ qua chi phí giao dịch, tổ này không được lợi thêm từ việc đổi.")
        yield "simple_interest", "months", (
            f"Một sổ tiết kiệm giả định có vốn {n*10} triệu, lãi đơn 6% một năm. Tính theo tháng tròn, giữ sổ {k} tháng được bao nhiêu tiền lãi?",
            f"Chỉ hưởng phần lãi tương ứng với số tháng thực gửi. Tiền lãi là {vi(n*k/20)} triệu đồng.",
            "Nếu cộng lãi vào vốn sau từng tháng thì phép tính ấy còn chính xác không?",
            "Khi ấy tiền lãi các tháng trước cũng có thể sinh lãi. Phải biết lãi suất theo tháng và cách nhập lãi vào vốn.")
    elif domain == "computer":
        yield "sampling_audio", "channels", (
            f"Bản ghi hai kênh có {n*1000} khung mẫu mỗi giây. Mỗi khung lưu một mẫu hai byte cho từng kênh. Phần âm thanh thô của {k} giây cần mấy byte?",
            f"Mỗi khung mẫu chứa 4 byte vì phải ghi cả hai kênh. Nhân với số khung trong cả đoạn thu, được {n*4000*k} byte.",
            f"Nếu vẫn thu {k} giây trên hai kênh nhưng giảm một nửa số khung mẫu mỗi giây?",
            "Kích thước một khung giữ nguyên còn số khung trong cùng thời lượng giảm một nửa. Phần dữ liệu thô cũng giảm một nửa.")
        yield "compression", "saving", (
            f"Tệp sơ đồ có {n*10} MiB, nén xong còn {n*(10-k)} MiB. Phần dung lượng tiết kiệm chiếm mấy phần trăm kích thước ban đầu?",
            f"Phần bớt đi là {n*k} MiB. Chia phần bớt cho kích thước ban đầu rồi đổi ra phần trăm, tiết kiệm được {k*10}%.",
            "Nếu lấy kích thước sau nén làm mẫu số thì đang so điều gì?",
            "Đó là so phần bớt được với bản nén. Muốn biết đã giảm bao nhiêu phần trăm của tệp gốc, phải dùng bản gốc làm mốc.")


def logic_cases(i):
    situations = (
        ("phiếu mượn", "có dấu đỏ", "có chữ ký"),
        ("thùng hàng", "chứa đồ dễ vỡ", "có lớp đệm"),
        ("áo diễn", "gắn chuông", "có dây buộc"),
        ("xe đạp", "được đem cho mượn", "có khóa"),
        ("bức tranh", "được treo ngoài hiên", "có khung"),
        ("chậu cây", "đặt trong lớp", "có đĩa hứng nước"),
        ("phần quà", "gửi đi xa", "có giấy bọc"),
        ("bản nhạc", "được chọn để diễn", "có bản sao"),
        ("cuốn vở", "đã chấm", "có lời nhận xét"),
        ("lô vải", "đạt yêu cầu", "có nhãn xanh"),
        ("túi đồ", "được gửi qua đêm", "có thẻ tên"),
        ("phiếu cân", "đã đối chiếu", "có dấu xác nhận"),
    )
    if i >= len(situations):
        return
    obj,p,q = situations[i]
    yield "logic", "conditional", (
        f"Xét quy ước “mọi {obj} {p} đều {q}”. Em cần gặp một {obj} như thế nào để chỉ ra quy ước bị vi phạm?",
        f"Phải gặp {obj} {p} nhưng lại không {q}. Vế điều kiện đã đúng mà điều quy ước đòi hỏi lại sai.",
        f"Nếu gặp {obj} {q} thì có chắc nó {p} không?",
        f"Chưa chắc. Quy ước chỉ bắt buộc {q} khi đã {p}, còn chiều ngược lại cần thêm căn cứ.")


def more_biology(i):
    cross = (("AaBb","AaBb"),("AaBb","Aabb"),("AaBb","aaBb"),
             ("AaBb","aabb"),("AABb","AaBb"),("AaBB","AaBb"))
    left,right = cross[i%len(cross)]
    loci = (("Aa","Bb"),("aa","bb"),("AA","Bb"))[i//len(cross)%3]
    frequencies = []
    for locus, wanted in enumerate(loci):
        start = 2*locus
        matches = sum("".join(sorted((x,y)))==wanted for x in left[start:start+2] for y in right[start:start+2])
        frequencies.append(Fraction(matches,4))
    yield "mendel_two", "two_genotypes", (
        f"Ở phép lai {left} với {right}, các alen phân li đều và hai gen phân li độc lập. Trong số cây con, kiểu gen {''.join(loci)} chiếm tỉ lệ lí thuyết bao nhiêu?",
        f"Riêng cặp alen đầu, cơ hội có {loci[0]} là {frequencies[0]}. Ở cặp sau, cơ hội có {loci[1]} là {frequencies[1]}. Ghép hai điều kiện độc lập, tỉ lệ cần tìm là {frequencies[0]*frequencies[1]}.",
        "Phải biết alen nào trội mới tính được tỉ lệ này chứ?",
        "Đây là tỉ lệ kiểu gen nên chỉ cần biết alen được truyền thế nào. Quan hệ trội lặn cần đến khi chuyển từ kiểu gen sang kiểu hình.")
    if i < len(cross):
        # Category order is stated in the question: dominant/dominant through recessive/recessive.
        prob_a = Fraction(left[:2].count("a")*right[:2].count("a"), 4)
        prob_b = Fraction(left[2:].count("b")*right[2:].count("b"), 4)
        fractions = ((1-prob_a)*(1-prob_b), (1-prob_a)*prob_b, prob_a*(1-prob_b), prob_a*prob_b)
        counts = [int(p*16) for p in fractions]
        ratio = " : ".join(str(x//gcd(*counts)) for x in counts)
        yield "mendel_two", "phenotype_ratio", (
            f"Xét phép lai {left} với {right}, phân li độc lập và trội hoàn toàn. Hãy viết tỉ lệ bốn kiểu hình theo thứ tự trội cả hai, chỉ trội A, chỉ trội B, lặn cả hai.",
            f"Xét riêng mỗi gen rồi nhân xác suất của hai kiểu hình thành phần. Rút gọn bốn phần theo đúng thứ tự đã nêu, ta được {ratio}.",
            "Nếu đổi thứ tự hai cột kiểu hình ở giữa thì cần sửa gì?",
            "Phải đổi chỗ hai số tương ứng khi ghi tỉ lệ. Tên kiểu hình đi kèm mỗi số mới xác định đúng ý nghĩa của nó.")
    if i < 4:
        p,q = (("Aa","Aa"),("Aa","aa"),("Aa","AA"),("AA","aa"))[i]
        tallies = [sum("".join(sorted((x,y)))==g for x in p for y in q) for g in ("AA","Aa","aa")]
        unit = gcd(*tallies)
        yield "mendel_one", "ratio", (
            f"Cho lai {p} với {q}, sự phân li và thụ tinh đều ngẫu nhiên. Viết tỉ lệ kiểu gen theo thứ tự đồng hợp trội, dị hợp, đồng hợp lặn, kể cả nhóm vắng mặt.",
            f"Mỗi bên truyền một alen, nên phải đếm cả các đường ghép khác nhau dẫn đến cùng kiểu gen. Theo thứ tự AA, Aa, aa, tỉ lệ tối giản là {' : '.join(str(v//unit) for v in tallies)}.",
            "Nếu trội hoàn toàn thì nhóm nào sẽ được gộp khi đếm kiểu hình?",
            "AA và Aa cùng biểu hiện tính trạng trội. Kiểu hình lặn chỉ do aa tạo ra.")


def more_chemistry(i):
    h = 2+i%5
    if i < 10:
        exponent = h if i<5 else 8+i%5
        yield "acidity", "ph_value", (
            f"Trong một dung dịch ở 25 °C, hoạt độ H⁺ bằng 10 mũ âm {exponent}. pH bằng bao nhiêu và mẫu nghiêng về axit hay bazơ?",
            f"pH lấy dấu âm của lôgarit thập phân của hoạt độ H⁺, nên bằng {exponent}. Ở nhiệt độ đã cho, đây là dung dịch có tính {'axit' if exponent<7 else 'bazơ'}.",
            "Nếu hoạt độ H⁺ giảm mười lần thì pH mới bằng bao nhiêu?",
            f"Giảm hoạt độ mười lần ứng với tăng một nấc pH. Giá trị mới là {exponent+1}.")
    n = 3+i
    yield "amount", "mass_from_mol", (
        f"Sổ kho ghi còn {vi(n/4)} mol NaCl tinh khiết. Dùng khối lượng mol 58,5 g/mol để đổi lượng ghi sổ sang gam thế nào?",
        f"Khối lượng bằng lượng chất nhân với số gam trong một mol. Phần muối còn lại nặng {vi(n*58.5/4)} g.",
        "Nếu đây là lượng NaCl đã hòa trong nước, kết quả cân cả dung dịch có bằng con số vừa đổi không?",
        "Con số vừa đổi chỉ tính riêng muối. Khối lượng dung dịch còn bao gồm cả nước.")


def more_computing(i):
    n = 9+3*i
    yield "numeral_systems", "unhex", (
        f"Màn hình chẩn đoán ghi giá trị hex {16*n+10:X}. Muốn đọc ra số thập phân mà không đổi qua nhị phân thì làm sao?",
        f"Đọc từ trái sang phải, mỗi khi sang chữ số mới thì nhân phần đã đọc với mười sáu rồi cộng chữ số ấy. Giá trị thu được là {16*n+10}.",
        "Chữ A ở hàng cuối đóng góp bao nhiêu đơn vị?",
        "Ở hàng đơn vị, chữ A mang giá trị 10. Chữ số này không cần nhân thêm với trọng số lớn hơn.")
    yield "complexity", "merge_levels", (
        f"Giả sử sắp xếp trộn {2**(i+2)} thẻ, mỗi tầng trộn ghi lại mỗi thẻ đúng một lần. Nếu bắt đầu từ các dãy một thẻ, qua các tầng trộn có tất cả bao nhiêu lượt ghi thẻ?",
        f"Cứ ghép đôi thì độ dài dãy tăng gấp đôi, nên cần {i+2} tầng trộn. Nhân với số thẻ mỗi tầng được {(i+2)*2**(i+2)} lượt ghi.",
        "Con số này có phải luôn bằng số lần so sánh trong sắp xếp trộn không?",
        "Đây là số lượt ghi theo giả thiết của bài. Số phép so còn tùy thứ tự thẻ trong hai dãy đang trộn.")


def more_economics(i):
    n,k = 4+i, 2+i%5
    yield "market_structure", "price_taker", (
        f"Xem hộ trồng cà phê là người chấp nhận giá. Giá chợ cố định {n*5} nghìn một kg, hộ cân thêm được {k} kg để bán. Doanh thu tăng bao nhiêu?",
        f"Riêng số cà phê bán thêm của hộ không làm giá chợ đổi trong mô hình này. Nhân lượng tăng thêm với giá ấy, doanh thu tăng {n*k*5} nghìn đồng.",
        "Nếu là người bán duy nhất và phải giảm giá trên toàn bộ lượng bán thì sao?",
        "Phải tính cả phần doanh thu mất đi trên lượng hàng trước đó. Không thể chỉ nhân số bán thêm với giá cũ.")
    yield "supply_demand", "shortage", (
        f"Ở mức giá vé đang giữ cố định, chuyến đò còn {n*5} chỗ mà có {n*5+k} khách muốn đi. Cần thêm bao nhiêu chỗ mới vừa đủ?",
        f"So lượng chỗ được cung ứng với lượng khách muốn mua ở cùng giá. Chuyến đò thiếu {k} chỗ.",
        "Nếu tăng giá vé và một số khách bỏ đi, đó có phải đò đã cung ứng thêm chỗ không?",
        "Sức chứa của chuyến đò vẫn như cũ. Phần thiếu có thể giảm vì lượng khách muốn đi ở giá mới đã giảm.")


def more_math(i):
    n,k = 5+i, 2+i%5
    yield "geometry", "perimeter", (
        f"Viền một tấm biển hình chữ nhật dài {n+k} dm, rộng {n} dm. Đã chừa một đoạn {k} dm để gắn bản lề. Phần còn lại cần mấy đề-xi-mét nẹp?",
        f"Tổng chiều dài bốn cạnh là {2*(2*n+k)} dm. Trừ đoạn để trống cho bản lề, cần {4*n+k} dm nẹp.",
        "Nếu chỉ lấy chiều dài nhân chiều rộng thì đang đo cái gì?",
        "Tích hai kích thước đo diện tích mặt biển. Nẹp chạy theo đường bao nên phải tính chiều dài các cạnh.")
    yield "shortest_path", "detour", (
        f"Đi chợ qua bưu điện mất {n} phút rồi thêm {k+3} phút, còn qua sân bóng mất {n+2} phút rồi thêm {k} phút. Nên chọn lối nào nếu chỉ xét thời gian?",
        f"Qua bưu điện hết {n+k+3} phút, qua sân bóng hết {n+k+2} phút. Lối qua sân bóng nhanh hơn dù chặng đầu dài hơn.",
        "Vậy cứ chọn chặng đầu ngắn nhất có bảo đảm toàn đường nhanh nhất không?",
        "Chặng đầu chỉ là một phần của hành trình. Phải tính cả chi phí những chặng còn lại để so các đường hoàn chỉnh.")

