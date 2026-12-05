"""Independent oracles for the serialized Vietnamese question/answer pairs.

Read the operands from the learner's text. Compare every printed numeric field, including
intermediate values and follow-ups. No generators, seeds or stored answer keys are used.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import ceil, gcd, prod
import re
from statistics import median

NUMBER = re.compile(r"[−-]?[0-9]+(?:[,/][0-9]+)?")
ROLES = ("user", "assistant")


def numbers(s):
    return [F(t.replace(",", ".").replace("−", "-")) for t in NUMBER.findall(s)]


def ensure(condition, context):
    if not condition:
        raise ValueError(f"Concept verification failed: {context}")


def ordered_pairs(n):
    return list(permutations(range(int(n)), 2))


def genotype_counts(p, q):
    return Counter("".join(sorted(pair)) for pair in product(p,q))


def mendel(kind, question):
    if kind == "ratio":
        p,q = re.findall(r'\b[Aa]{2}\b', question)
        counts = genotype_counts(p,q)
        g = gcd(*counts.values())
        return [counts[t]//g for t in ('AA','Aa','aa')]
    if kind == "two_genotypes":
        p,q,want = re.findall(r'\b[Aa]{2}[Bb]{2}\b', question)
        gametes = lambda g: list(product(g[:2],g[2:]))
        children = [(''.join(sorted((a,c))), ''.join(sorted((b,d)))) for (a,b),(c,d) in product(gametes(p),gametes(q))]
        first = F(sum(a==want[:2] for a,b in children),len(children))
        second = F(sum(b==want[2:] for a,b in children),len(children))
        return [first,second,F(children.count((want[:2],want[2:])),len(children))]
    if kind in ("phenotype","phenotype_ratio"):
        left,right = re.findall(r"\b[Aa]{2}[Bb]{2}\b", question)
        gametes = lambda g: list(product(g[:2],g[2:]))
        children = [("trội" if "A" in (x[0],y[0]) else "lặn", "trội" if "B" in (x[1],y[1]) else "lặn")
                    for x,y in product(gametes(left), gametes(right))]
        if kind == "phenotype_ratio":
            counts = [children.count(pair) for pair in product(("trội","lặn"), repeat=2)]
            return [n//gcd(*counts) for n in counts]
        want = re.findall(r"tính trạng (trội|lặn) ở gen A và (trội|lặn) ở gen B", question)[0]
        return [F(sum(c[col] == target for c in children), len(children)) for col,target in enumerate(want)] + [
            F(children.count(want),len(children))]
    p,q,*target = re.findall(r"\b[Aa]{2}\b", question)
    children = genotype_counts(p,q)
    good = children[target[0]] if kind == "genotype" else sum(v for g,v in children.items() if "A" in g)
    return [F(good, sum(children.values()))]


def atoms(side):
    result = Counter()
    for term in side.split(" + "):
        factor, formula = re.fullmatch(r"(\d*)([A-Za-z₀-₉]+)", term).groups()
        for elem, sub in re.findall(r"([A-Z][a-z]?)([₀-₉]*)", formula):
            result[elem] += int(factor or 1)*int(sub.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉","0123456789")) or 1)
    return result


def verify_equations(texts):
    formula = r"(?:[0-9]*[A-Z][a-zA-Z₀-₉]*)"
    side = rf"{formula}(?: \+ {formula})*"
    equations = [pair for t in texts for pair in re.findall(rf"({side}) → ({side})", t)]
    # An exercise may present an unbalanced skeleton in the user's turn.
    for left,right in equations:
        ensure(atoms(left) == atoms(right), (left,right))
    return len(equations)


def check_logic(question, answer, follow):
    # Enumerate possible worlds. Read the actual predicates from the quoted rule.
    objp,q = re.search(r"“mọi (.+?) đều (.+?)”",question).groups()
    obj = re.search(r"gặp một (.+?) như thế nào",question)[1]
    p = objp.removeprefix(obj+" ")
    worlds = list(product((False,True),repeat=2))
    failures = [(x,y) for x,y in worlds if not (not x or y)]
    ensure(failures == [(True,False)] and f"{obj} {p} nhưng lại không {q}." in answer, answer)
    if follow:
        ensure(any(y and not x for x,y in worlds) and "Chưa chắc." in follow, follow)


def static_logic(question, answer):
    T = list(product((False,True),repeat=2))
    implies = lambda p,q: (not p) or q
    if "phiếu có dấu" in question:
        valid, claim = [(p,q) for p,q in T if not implies(p,q)] == [(True,False)], "có dấu thư viện mà vẫn không hợp lệ"
    elif "đến trễ" in question:
        valid, claim = any(implies(p,q) and q and not p for p,q in T), "người đến đúng giờ cũng có thể ký"
    elif "chuông hỏng" in question or "kính lúp" in question:
        valid = all(implies(p,q)==implies(not q,not p) for p,q in T)
        claim = "Chuông không hỏng" if "chuông" in question else "không ghi tên thì không mượn"
    elif "cửa sổ" in question:
        valid, claim = all((not (p and q))==(not p or not q) for p,q in T), "ít nhất một cửa chưa khóa"
    elif "xe buýt" in question:
        valid, claim = all((not (p or q))==(not p and not q) for p,q in T), "không đi xe buýt và cũng không đi bộ"
    elif "luống rau" in question:
        valid, claim = any(any(t) and not all(t) for t in T), "dù những luống khác đã tưới"
    elif "bìa xanh" in question:
        valid, claim = all([True]) and not all([True,False]), "đặt nó lên bàn"
    else:
        raise ValueError(question)
    ensure(valid and claim in answer, answer)


def numeric_expected(kind, v, u, q):
    # v = numbers in the opening question, u = numbers in the follow-up question.
    # Where the lesson shows working, include those intermediate values in display order.
    second = []
    if kind == "union":
        a,b,k = map(int,v)
        left,right = set(range(a)),set(range(a-k,a-k+b))
        first = [a,b,k,len(left|right)]
        second = [len(left-right)]
    elif kind == "complement":
        n,a = map(int,v)
        first = [n,a,len(set(range(n))-set(range(a)))]
    elif kind == "intersection":
        n,a = v
        first = [n-a]
    elif kind == "team":
        n, = v
        first,second = [len(list(combinations(range(int(n)),2)))], [len(ordered_pairs(n))]
    elif kind == "order":
        n = int(v[0])
        # Insert the next distinct picture into any gap; recurrence counts all orders.
        counts = [1]
        for gaps in range(1,n+1):
            counts.append(counts[-1]*gaps)
        first,second = [n,counts[n]],[counts[n-1]]
    elif kind == "draw":
        red,blue = v
        first,second = [red/(red+blue)],[(red-1)/(red+blue-1)]
    elif kind == "degree":
        e, = v
        first = [e,2,sum(2 for _ in range(int(e)))]
        second = [2*u[0],2*(e+u[0])] if u else []
    elif kind == "tree":
        first = [len(range(1,int(v[0])))]
    elif kind == "route":
        direct,leg1,leg2 = v
        first = [min(direct,leg1+leg2),abs(direct-leg1-leg2)]
    elif kind == "mod":
        modulus,start,clicks,origin = map(int,v)
        ensure(start == origin == 0,q)
        first = [list(range(modulus))[clicks%modulus]]
        if u:
            ensure(u == [modulus],q)
    elif kind == "linear":
        base,unit,total = v
        solution, = [x for x in range(int(total)+1) if base+unit*x==total]
        first = [solution*unit,solution]
        second = [u[0]*unit] if u else []
    elif kind == "roots":
        s,p = v
        candidates = [(x,int(s)-x) for x in range(1,int(s)//2+1) if x*(s-x)==p]
        (small,large), = candidates
        first = [s,p,0,small,large]
    elif kind == "triangle":
        base,h = v
        first = [base,h,2,base*h/2]
    elif kind == "middle":
        first = [median(v)]
    elif kind == "bundle":
        a,b = map(int,v)
        d = max(j for j in range(1,min(a,b)+1) if a%j==b%j==0)
        first,second = [d],[a//d,b//d]
    elif kind == "divides":
        n,k = v
        first = [(-n)%k]
    elif kind == "steps":
        a,k,n = v
        first = [n-1,list(range(int(a),int(a+k*n),int(k)))[-1]]
    elif kind == "steps_back":
        n,last,k = v
        first = [n-1,last-(n-1)*k]
    elif kind == "pockets":
        total,pockets = v
        first = [int(total//pockets),ceil(total/pockets)]
    elif kind == "guarantee":
        colors,limit = v
        first = [colors*(limit-1),colors*(limit-1)+1]
    elif kind == "nucleus":
        z,a = v
        first,second = [a-z],[z]
    elif kind == "mol":
        mass,m = v
        first = [m,mass/m]
        second = [u[0]/m] if u else []
    elif kind == "molar":
        n,ml = v
        first = [ml/1000,1000*n/ml]
        second = [1000*n/u[0]] if u else []
    elif kind == "percent":
        total,solute = v
        first,second = [100*solute/total],[solute,total-solute]
    elif kind == "ph_value":
        temperature,base,exponent = map(int,v)
        ensure((temperature,base) == (25,10),q)
        first,second = [exponent],[exponent+1]
    elif kind == "mass_from_mol":
        first = [prod(v)]
    elif kind == "ph":
        a,b = map(int,v)
        first = [b-a,F(1,10**a)/F(1,10**b)]
    elif kind in ("water","limiting"):
        if kind == "water":
            c_h,c_w,water = v
            ensure(c_h == c_w == 2,q)
            first = [water/c_w]
        else:
            hydrogen,oxygen,c_h,c_w = v
            ensure(c_h == c_w == 2,q)
            used = min(hydrogen/c_h,oxygen)
            first = [used,oxygen-used]
    elif kind == "alkane":
        c, = v
        # Count unused valence ends after a chain or ring is formed.
        first,second = [4*c-2*(c-1)], [4*c-2*c] if c>=3 else []
    elif kind == "crystals":
        water,capacity,total,actual_water = v
        dissolved = min(total,capacity*actual_water/water)
        first = [dissolved,total-dissolved]
    elif kind == "gas":
        vol,p1,p2 = v
        first = [p1*vol/p2]
    elif kind == "gas_temp":
        vol,t1,t2 = v
        first = [vol*t2/t1]
    elif kind == "isotopes":
        light,heavy = v
        first = [sum([light]*3+[heavy])/4]
    elif kind == "heavy_share":
        lo,hi,avg = v
        first = [100*(avg-lo)/(hi-lo)]
    elif kind == "heat":
        first = [prod(v)]
    elif kind == "dilution":
        start,c,end = v
        first = [end/start,start*c/end]
    elif kind == "mix":
        a,x,b,y = v
        first = [(a*x+b*y)/(a+b)]
    elif kind == "mitosis":
        n,r = map(int,v)
        for _ in range(r):
            n += n
        first = [n]
    elif kind == "haploid":
        first,second = [v[0]/2],[4*u[0]] if u else []
    elif kind in ("genotype","dominance","phenotype","ratio","two_genotypes","phenotype_ratio"):
        first = mendel(kind,q)
    elif kind in ("net_oxygen","base_pairs","cache","loss"):
        first = [v[0]-v[1]]
    elif kind == "energy":
        energy,percent = v
        first = [energy*percent/100]
    elif kind == "water_balance":
        first = [v[1]-v[0]]
    elif kind == "cell_cube":
        a, = v
        first = [6*a*a/(a*a*a)]
    elif kind in ("density","frame"):
        *dimensions,total = v
        area = prod(dimensions)
        first = ([area] if kind=="frame" else []) + [total/area]
    elif kind == "rate":
        duration,start,end = v
        first = [(end-start)/duration]
    elif kind == "chromatids":
        first = [2*v[0]]
    elif kind == "web":
        first = [sum(v)]
    elif kind == "market":
        demand,slope,supply = v
        price, = [p for p in range(int(demand)+1) if demand-slope*p == supply+p]
        first = [price,supply+price]
    elif kind == "elastic":
        price,demand = v
        first = [demand/price]
    elif kind == "alternative":
        first,second = [max(v)], [v[1]]
    elif kind == "sunk":
        sunk,revenue,avoidable = v
        first = [revenue-avoidable]
    elif kind == "real":
        qty,current,base = v
        first,second = [qty*base], [qty*current]
    elif kind == "cpi":
        base,current,index = v
        first,second = [current/base*index], [(current-base)*100/base]
    elif kind == "jobless":
        employed,unemployed = v
        first = [sum(v),100*unemployed/(employed+unemployed)]
    elif kind in ("reserve","interest"):
        first = [prod(v)/100]
        if kind == "reserve" and u:
            second = [u[0]-first[0]]
    elif kind == "months":
        first = [prod(v)/1200]
    elif kind == "tradeoff":
        a,b,c,d = v
        first = [a/b,c/d]
    elif kind == "exchange":
        low,high,offered = v
        first = [offered-low,high-offered]
    elif kind == "break_even":
        fixed,price,unit = v
        first = [price-unit,fixed/(price-unit)]
    elif kind == "productivity":
        first = [v[0]/v[1]]
    elif kind == "budget":
        first = [v[1]-v[0]]
    elif kind == "inflation":
        first = [(v[1]/v[0]-1)*100]
    elif kind == "binary":
        bits = re.search(r"hiện ([01]+) ở",q)[1]
        value = sum(2**pos for pos,bit in enumerate(bits[::-1]) if bit=="1")
        first,second = [value],[value<<1]
    elif kind == "kib":
        byte_count = int(v[0]) << 10
        first = [byte_count, byte_count << 3]
    elif kind == "mib":
        first = [int(v[0]) << 10]
    elif kind == "scan":
        first,second = v,[1]
    elif kind == "halves":
        n, = map(int,v)
        first = [len(bin(n))-3]
    elif kind == "pairs":
        first = [len(list(combinations(range(int(v[0])),2)))]
    elif kind == "page":
        size,start,address = v
        ensure(start==0,q)
        first = list(divmod(address,size))
    elif kind == "audio":
        samples = prod(v)
        first = [samples,samples*2]
    elif kind == "channels":
        first = [4,prod(v)*4]
    elif kind == "parity":
        on = q.split("dữ liệu ")[1].split()[0].count("1")
        first = [on,next(bit for bit in (0,1) if (bit+on)%2==0)]
    elif kind == "compress":
        first = [v[0]/v[1]]
    elif kind == "saving":
        original,zipped = v
        first = [original-zipped,100*(1-zipped/original)]
    elif kind == "cycles":
        cycles,mhz = v
        first = [mhz,cycles/mhz]
    elif kind == "unhex":
        code = re.search(r"giá trị hex ([0-9A-F]+)",q)[1]
        first,second = [int(code,16)], [10]
    elif kind == "merge_levels":
        size = int(v[0])
        width = 1
        written = 0
        layers = 0
        while width < size:
            written += size
            width *= 2
            layers += 1
        first = [layers,written]
    elif kind == "price_taker":
        first = [prod(v)]
    elif kind == "shortage":
        first = [v[1]-v[0]]
    elif kind == "perimeter":
        length,width,gap = v
        boundary = sum((length,width,length,width))
        first = [boundary,boundary-gap]
    elif kind == "detour":
        first = [sum(v[:2]),sum(v[2:])]
    elif kind == "join":
        parents,per_parent = map(int,v)
        first = [sum(per_parent for _ in range(parents))]
    else:
        raise ValueError(f"Missing independent oracle: {kind}")
    return first,second


def check_row(row):
    q,a,*rest = [m["content"] for m in row["messages"]]
    more,reply = rest or ("","")
    family = row["family_id"].rsplit("/",1)[-1]
    kind = row["lesson"]
    if kind == "dialogue":
        if family == "logic":
            static_logic(q,a)
            return ["truth_table"]
        if family == "balance":
            # The Mg exercise is the only explicit unbalanced skeleton.
            equations = verify_equations([a] if q.startswith("Khi cân bằng Mg") else [q,a])
            if equations:
                return ["atom_balance"]
        return []
    if kind == "conditional":
        check_logic(q,a,reply)
        return ["truth_table"]*(1+bool(reply))
    if kind in ("anticodon","rna","dna"):
        orientation = r"([35])′-([ATUGX]+)-([35])′"
        (start,bases,end), = re.findall(orientation,q)
        (head,answer,tail), = re.findall(orientation,a)
        pairs = {"A":"T" if kind=="dna" else "U","T":"A","U":"A","G":"X","X":"G"}
        ensure(head==end and tail==start and len(bases)==len(answer) and
               all(pairs[x]==y for x,y in zip(bases,answer)),(q,a))
        return ["base_pairing"]
    if kind == "hex":
        n, = numbers(q)
        code = re.search(r"Dạng hex là ([A-F0-9]+)\.$",a)
        ensure(code is not None and int(code[1],16)==n,(q,a))
        if reply:
            bits = re.search(r"Ta được ([01]+)\.$",reply)
            ensure(bits is not None and int(bits[1],2)==n,(q,reply))
        return ["base_conversion"]*(1+bool(reply))
    if kind in ("limiting","water"):
        ensure(verify_equations([q])==1,q)
    first,second = numeric_expected(kind,numbers(q),numbers(more),q)
    ensure(numbers(a)==first,(kind,q,a,first))
    if kind == "ph_value":
        ensure(a.endswith("tính axit." if first[0]<7 else "tính bazơ."),a)
    if kind == "tradeoff":
        ensure(first[0]<first[1] and "Tổ Sen có lợi thế" in a,a)
    if kind == "exchange":
        ensure(first[0]>0 and first[1]>0 and "Bờ Tre hy sinh ít giỏ hơn" in a,a)
    if reply:
        ensure(numbers(reply)==second,(kind,more,reply,second))
    return ["numeric_reply"]*(1+bool(reply and second))

