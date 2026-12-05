"""Re-solve printed questions. This module does not import the authoring tables."""
import ast
from fractions import Fraction
from itertools import permutations
import operator
import re

from meiiie.verifiers_vn import verify_math_numeric

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
EQUALITY = re.compile(r"(?<!\w)([\d(][\d() :×+−]*?)\s*=\s*(\d+)")


def evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
    raise ValueError(f"Unexpected arithmetic in working: {ast.dump(node)}")


def solve_numeric(kind, prompt):
    n = list(map(Fraction, re.findall(r"[0-9]+", prompt)))
    if kind in {"leg_difference", "elapsed"}:
        d, u, v = n
        out, back = d/u, d/v
        return [out, back, out-back if kind == "leg_difference" else out+back+1]
    if kind in {"meet_slow", "meet_fast", "chase_slow", "chase_fast"}:
        d, u, v = n
        speed = u if kind.endswith("slow") else v
        closure = u+v if kind.startswith("meet") else v-u
        return [closure, d/closure, d*speed/closure]
    if kind in {"other_share", "share_gap"}:
        t, a, b = n
        part = t/(a+b)
        return [part, t-a*part if kind == "other_share" else abs(t-2*a*part)]
    if kind in {"mixture_total", "half_mix", "scale_less", "scale_both"}:
        t, a, b = n
        rate = t/a
        if kind in {"mixture_total", "half_mix"}:
            return [rate*b, t*(1+b/a) if kind == "mixture_total" else t/2*b/a]
        return [rate, (b-1)*rate if kind == "scale_less" else t+b*rate]
    if kind in {"reverse_first", "reverse_second"}:
        one, a, other, b, t = n
        after = t/(1-other/b)
        return [after, after/(1-one/a)-after if kind == "reverse_first" else after-t]
    if kind in {"both_used", "half_second"}:
        t, one, a, other, b = n
        first = t*one/a
        second = (t-first)*other/b
        if kind == "both_used":
            return [first, second, first+second]
        return [t-first, second, t-first-second/2]
    if kind in {"mean_gain", "mean_to_high"}:
        a, p, b, q, comparison = n
        if comparison != (p if kind == "mean_gain" else q):
            raise ValueError(prompt)
        mean = p+(q-p)*b/(a+b)
        return [mean, abs(mean-comparison)]
    if kind in {"gain_cash", "loss_cash", "net_fee"}:
        price, fee, revenue, *pct = n
        capital = price+fee
        if kind == "net_fee":
            extra = revenue*pct[0]/100
            return [capital, extra, abs(revenue-extra-capital)]
        return [capital, abs(revenue-capital)]
    if kind in {"round", "meet", "chase"}:
        dist, slow, fast = n
        if kind == "round":
            out, back = dist/slow, dist/fast
            return [out, back, (dist*2)/(out+back)]
        approach = slow+fast if kind == "meet" else fast-slow
        return [approach, dist/approach]
    if kind in {"share", "dilute", "scale"}:
        total, a, b = n
        if kind == "share":
            share = total * a / (a+b)
            return [share/a, share]
        scaled = b/a * total
        return [scaled/b, scaled]
    if kind in {"left", "second", "reverse"}:
        if kind == "reverse":
            one, a, other, b, remainder = n
            start = remainder / ((1-one/a)*(1-other/b))
            return [start*(1-one/a), start]
        start, one, a, other, b = n
        rest = start*(1-one/a)
        return [rest, rest * (other/b if kind == "second" else 1-other/b)]
    if kind == "mean":
        a, p, b, q = n
        mean = p + (q-p)*b/(a+b)
        return [mean*(a+b), mean]
    if kind in {"gain", "loss"}:
        price, fee, revenue = n
        cost = price+fee
        change = revenue-cost if kind == "gain" else cost-revenue
        if change <= 0:
            raise ValueError("Profit/loss sign contradicts the question")
        return [cost, change, change/cost*100]
    raise ValueError(kind)


def check_grid(kind, q, reply):
    if kind == "jobs":
        match = re.fullmatch(r"(?:(?:Trong bếp|Ở thư viện|Ngoài vườn ươm|Trước buổi hội làng|Ở xưởng may), )?(.+?) (?:chia nhau ba việc|làm ba nghề khác nhau): (.+?)\. (?:Mỗi người làm đúng một việc\. )?(.+)\. (.+)[?.]", q)
        if not match:
            raise ValueError(q)
        names, jobs, clues, ask = match.groups()
        names, jobs = names.split(", "), jobs.split(", ")
        barred = [line.split(" không ") for line in clues.split(". ")]
        solutions = [dict(zip(names, perm)) for perm in permutations(jobs)
                     if all(dict(zip(names, perm))[name] != job for name, job in barred)]
        if len(barred) != 3 or len(solutions) != 1:
            raise ValueError(f"Ambiguous job clues: {q}")
        solution, = solutions
        match = re.fullmatch(r"Loại (.+?) và (.+?) thì (\w+) chỉ còn (.+?)\. Việc (.+?) phải giao cho (\w+) vì (\w+) không làm việc ấy, còn (\w+) (.+?)\.", reply)
        if match:
            y, z, a, x, job, c, b, last, remaining = match.groups()
            consistent = (job == z and last == b and remaining == y)
        elif match := re.fullmatch(r"(\w+) đã loại hai việc (.+?) và (.+?), vậy (\w+) (.+?)\. Cả (\w+) lẫn (\w+) đều không (.+?) nên (\w+) (.+?), còn (\w+) (.+?)\.", reply):
            a, y, z, a2, x, a3, b, z2, c, z3, b2, y2 = match.groups()
            consistent = a == a2 == a3 and z == z2 == z3 and b == b2 and y == y2
        elif match := re.fullmatch(r"Chỉ (\w+) có thể (.+?) vì (\w+) và (\w+) đều không nhận việc này\. Trong hai việc còn lại, (\w+) không (.+?) nên (\w+) (.+?) và (\w+) (.+?)\.", reply):
            c, z, a, b, a2, y, a3, x, b2, y2 = match.groups()
            consistent = a == a2 == a3 and b == b2 and y == y2
        else:
            raise ValueError(reply)
        if (not consistent or {a: x, b: y, c: z} != solution or
                any(list(pair) not in barred for pair in ((a,y), (a,z), (b,z)))):
            raise ValueError(f"Job explanation contradicts clues: {reply}")
        if ask not in {"Mỗi người nhận việc gì", "Phân công thế nào mới khớp cả ba lời trên", "Hãy ghép từng người với việc của họ", "Ai làm việc nào", "Mỗi người làm nghề gì"}:
            raise ValueError(ask)
        return
    names, rest = q.split("có bốn người: ")[1].split(". ", 1)
    clues, target = rest.rsplit(". Xếp đủ bốn người từ trái qua phải rồi cho biết ai ngồi ", 1)
    target = target.removesuffix(".")
    def obey(order, clue):
        name, cond = clue.split(" ngồi ", 1)
        pos = order.index(name)
        if cond == "ở đầu bên phải":
            return pos == 3
        if cond == "ở đầu bên trái":
            return pos == 0
        if cond.startswith("cách "):
            return abs(pos - order.index(cond.split()[1])) == 2
        immediate = cond.startswith("ngay ")
        direction, other = cond.removeprefix("ngay ").removeprefix("bên ").split(" ", 1)
        which = other.split()[0]
        distance = order.index(which) - pos
        if direction == "phải":
            distance = -distance
        return distance == 2 if "một ghế ở giữa" in other else distance == 1 if immediate else distance > 0

    solutions = [o for o in permutations(names.split(", ")) if all(obey(o, c) for c in clues.split(". "))]
    if len(clues.split(". ")) != 3 or len(solutions) != 1:
        raise ValueError(f"Ambiguous seating: {q}")
    order, = solutions
    if target.startswith("ngoài cùng"):
        expected = order[0 if target.endswith("trái") else -1]
    else:
        expected = order[order.index(target.split()[-1]) + (-1 if "trái" in target else 1)]
    if not reply.endswith(f"thứ tự từ trái qua phải là {', '.join(order)}. Người ngồi {target} là {expected}."):
        raise ValueError(f"Wrong seat or order: {reply}")


def check_math(row):
    q, reply = (m["content"] for m in row["messages"])
    kind = row["task"]
    if kind in {"jobs", "seats"}:
        check_grid(kind, q, reply)
        return
    expected = solve_numeric(kind, q)
    eqs = EQUALITY.findall(reply)
    if len(eqs) != len(expected) or reply.count("=") != len(eqs):
        raise ValueError(f"Unaccounted arithmetic: {reply}")
    for (expr, printed), value in zip(eqs, expected):
        calc = expr.translate(str.maketrans({"×": "*", "−": "-", ":": "/"})).strip()
        if evaluate(ast.parse(calc, mode="eval").body) != value or Fraction(printed) != value:
            raise ValueError(f"Incorrect step {expr} = {printed} for {q}")
    if kind == "net_fee":
        c, fee, revenue, pct = map(Fraction, re.findall(r"[0-9]+", q))
        net = revenue*(1-pct/100)-c-fee
        required = "thì lãi" if net > 0 else "thì lỗ" if net < 0 else "vừa hòa vốn"
        if required not in reply:
            raise ValueError(f"Wrong net profit sign: {reply}")
    unit = row["unit"]
    ending = re.search(r"=\s*(\d+)\s*" + re.escape(unit) + r"\.$", reply)
    if ending is None or verify_math_numeric(ending[1], expected=int(expected[-1]), tol=0) != 1:
        raise ValueError(f"Wrong final quantity or unit: {reply}")

