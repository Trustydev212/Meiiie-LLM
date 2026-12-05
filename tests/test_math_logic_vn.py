"""Re-solve the shipped GD1 conversations from the users' words, without generator state."""

from fractions import Fraction
import json
import operator
import re

import pytest

from meiiie.build_math_logic_vn import FILES, NAMES, OUT
from meiiie.verifiers_vn import verify_math_numeric


def integers(text):
    return tuple(map(int, re.findall(r"[0-9]+", text)))


def expression(text):
    # The curriculum prints integer sums/differences of products and exact quotients.
    terms = re.split(r" ([+−]) ", text)
    total = Fraction(0)
    for sign, term in zip(["+", *terms[1::2]], terms[::2]):
        parts = term.split()
        value = Fraction(parts[0])
        for symbol, operand in zip(parts[1::2], parts[2::2]):
            value = {"×": operator.mul, "/": operator.truediv}[symbol](value, int(operand))
        total += value if sign == "+" else -value
    return total


def check_equations(working):
    expr = r"[0-9]+(?: [×/+−] [0-9]+)*"
    chains = re.findall(rf"{expr}(?: = {expr})+", working)
    assert sum(chain.count("=") for chain in chains) == working.count("=")
    for chain in chains:
        assert len({expression(side) for side in chain.split(" = ")}) == 1, chain


def spans(text):
    """Parse both times of day and durations in minutes."""
    return [60 * int(h or 0) + int(m or minutes or 0)
            for h, m, minutes in re.findall(r"(\d+) giờ(?: (\d+) phút)?|(\d+) phút", text)]


def check_time(kind, questions, working, final):
    given, change = spans(questions[0])
    if kind == "schedule" and "bao nhiêu phút?" in questions[0]:
        assert integers(final) == (change - given,)
        if working.startswith("Từ "):
            stamps = spans(working)
            start, middle, duration = stamps[:3]
            assert start == given and middle - start == duration
            rest = stamps[3:]
            if "tức" in working:
                assert rest.pop(0) == duration
            assert (rest == [change - middle, change] if change != middle else not rest)
        else:
            assert integers(working) == (change % 60, given % 60, change - given)
        return
    backward = "nhanh hơn" in questions[0] or ", đúng" in questions[0]
    expected = given - change if backward else given + change
    if len(questions) == 2:
        given, expected = expected, expected + spans(questions[1])[0]
        backward = False
    path = spans(working)
    assert path[0] == given and path[-1] == expected and spans(final) == [expected]
    for origin, duration, end in zip(path[::2], path[1::2], path[2::2]):
        assert end == origin + (-duration if backward else duration)
    assert ("lùi" in working) == backward


NAMES_RE = re.compile(r"\b(?:" + "|".join(NAMES) + r")\b")
HIGH = re.compile("cao|nhiều|sớm|trước|đầu tiên")


def check_order(questions, working, final):
    edges = []
    for clause in questions[0].split(". ")[:3]:
        names = NAMES_RE.findall(clause)
        if names:
            a, b = names
            edges.append((b, a) if HIGH.search(clause) else (a, b))
    low, high = map(set, zip(*edges))
    ascending = [next(iter(low - high)), next(iter(low & high)), next(iter(high - low))]
    query = questions[-1].split(". ")[-1]
    if "Xếp tên" in query:
        descending = HIGH.search(query.split("từ ")[-1].split(" đến ")[0])
        expected = ascending[::-1] if descending else ascending
        assert NAMES_RE.findall(working) == [ascending[1], ascending[0], ascending[2]]
    else:
        extreme = ascending[-1] if HIGH.search(query) else ascending[0]
        expected = [extreme]
        chain = ascending[::-1] if extreme == ascending[-1] else ascending
        assert NAMES_RE.findall(working) == [chain[0], chain[1], chain[1], chain[2]]
    assert NAMES_RE.findall(final) == expected


def solve_numeric(kind, scene, questions):
    question = questions[-1]
    values = integers(" ".join(questions))
    a = values[0]
    if kind == "digits":
        kind = {"gach": "mul", "to_lich": "mul", "tui_bi": "div", "ve_xem": "sub", "dem_thia": "add"}[scene]
    operations = {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
                  "div": operator.floordiv, "rem": divmod}
    if kind in operations:
        return operations[kind](a, values[1])
    if kind in {"square", "rect", "triangle"}:
        if "chu vi" in question.split(". ")[-1].lower():
            return {"square": 4 * a, "rect": 2 * sum(values), "triangle": sum(values)}[kind]
        if kind == "square":
            return a**2
        return a * values[1] // (2 if kind == "triangle" else 1)
    if kind in {"change", "share"}:
        b = values[1]
        subtotal = a * b if kind == "change" else a - b
        if len(values) == 2:
            return subtotal
        return values[2] - subtotal if kind == "change" else subtotal // values[2]
    if kind in {"discount", "increase"}:
        delta = Fraction(a * values[1], 100)
        if "Phần tăng thêm" in question or "được bớt bao nhiêu" in question:
            return delta
        return a - delta if kind == "discount" else a + delta
    factor = {"road": 1000, "length": 100, "duration": 60, "mass": 1000, "volume": 1000}[kind]
    if "Đổi ra" in question:
        return a * factor + sum(values[1:])
    quotient, remainder = divmod(a, factor)
    return (quotient, remainder) if remainder else quotient


@pytest.mark.parametrize("split", ["train", "eval"])
def test_resolve_every_shipped_turn(split):
    rows = [json.loads(line) for line in (OUT / FILES[split]).read_text(encoding="utf8").splitlines()]
    for row in rows:
        questions = []
        family = row["family_id"]
        kind, scene = family.split("/")[-2:]
        for user, assistant in zip(row["messages"][::2], row["messages"][1::2]):
            question, answer = user["content"], assistant["content"]
            questions.append(question)
            working, _, final = answer.rpartition(". ")
            strict = kind in {"digits", "yes_no", "list"}
            assert bool(working) != strict, (family, answer)
            check_equations(working)
            if kind in {"clock", "schedule"}:
                check_time(kind, questions, working, final)
            elif kind in {"arrival", "height", "quantity"}:
                check_order(questions, working, final)
            elif kind == "yes_no":
                a, b, _ = integers(question)
                assert final == ("Có" if a >= b else "Không")
            elif kind == "list":
                items = question.split(": ")[1].split(". ")[0].split(", ")
                count, = integers(question)
                assert final == ", ".join(items[:count] if "đầu tiên" in question else items[-count:])
            else:
                expected = solve_numeric(kind, scene, questions)
                assert integers(final) == (expected if isinstance(expected, tuple) else (expected,)), (questions, answer)
                if kind == "digits":
                    assert final == str(expected)
                if "chia cho" in working and "dư" in working:
                    total, factor, quotient, remainder = integers(working)[-4:]
                    assert divmod(total, factor) == (quotient, remainder)
            assert verify_math_numeric(question, final, answer, family)
            assert verify_math_numeric(question, answer, final, family)
            if integers(final):
                wrong = re.sub(r"[0-9]+", lambda m: str(int(m[0]) + 1), final, count=1)
            elif kind == "yes_no":
                wrong = "Không" if final == "Có" else "Có"
            elif kind == "list":
                wrong = ", ".join(final.split(", ")[::-1])
            else:
                wrong = NAMES_RE.sub(lambda m: next(n for n in NAMES if n not in final), final, count=1)
            # Keep all correct intermediate numbers in place and corrupt only the conclusion.
            assert not verify_math_numeric(question, answer.removesuffix(final) + wrong, answer, family)
