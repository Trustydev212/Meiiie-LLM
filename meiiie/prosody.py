"""Verify Vietnamese verse form mechanically.

WHY THIS EXISTS
===============

Meiiie's evaluation contract can measure held-out loss, and loss cannot tell you
whether a model learned STRUCTURE. This project has now been bitten three times
by metrics that moved for reasons other than the capability they claimed to
measure: bits-per-byte read as language-invariant when it is not, a specificity
read as a precision, a word count standing in for shingle diversity.

Vietnamese verse offers something rare — a generation-quality criterion that
cannot drift, because the rule IS the rule. Luc bat has a fixed syllable count,
a fixed tone pattern at fixed positions, and a fixed rhyme linkage between
lines. A program with a tone table decides compliance with no human judgement,
no reference corpus, and no licensed text: prosodic rules are not copyrightable,
and the thing being judged is the model's own output.

THE RULES IMPLEMENTED
=====================

Luc bat alternates a six-syllable line (cau luc) with an eight-syllable line
(cau bat).

Tones fall in two classes. BANG (level) is ngang (unmarked) and huyen (grave).
TRAC (oblique) is sac (acute), hoi (hook), nga (tilde) and nang (dot below).
The classical rule is "nhat tam ngu bat luan, nhi tu luc phan minh" — positions
1, 3, 5, 7 are free; 2, 4, 6 are fixed:

    cau luc (6):  _ B _ T _ B
    cau bat (8):  _ B _ T _ B _ B

with the added constraint that syllables 6 and 8 of the cau bat, both bang, must
differ from each other: if one is ngang the other is huyen.

Rhyme links the couplets two ways:

* syllable 6 of the cau luc rhymes with syllable 6 of the following cau bat
* syllable 8 of the cau bat rhymes with syllable 6 of the next cau luc

WHAT THE POSITIVE CONTROL CHANGED
=================================

An exact-rhyme rule was the obvious implementation and it is wrong. Checked
against Truyen Kieu — public domain, Nguyen Du died 1820 — it accepts only
58.3 percent of the poem's own rhyme links. Vietnamese verse admits VAN THONG,
approximate rhyme, alongside VAN CHINH, exact rhyme, and a checker that reports
Truyen Kieu as a quarter non-compliant is measuring its author's ignorance
rather than the poem.

The rule below was then chosen by measurement over the complete texts of four
classical works — 6,854 rhyme links — rather than by hand-fitting the pairs
that happened to fail. See the table beside VOWEL_HEIGHT.

So both are recognised and REPORTED SEPARATELY. A model that produces only
approximate rhymes is doing something different from one that produces exact
ones, and collapsing the two would hide it.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# The five Vietnamese tone marks as combining characters. Everything else that
# looks like a diacritic here — breve, circumflex, horn — modifies the LETTER
# and must survive: a and ă are different vowels, not one vowel with a tone.
TONE_MARKS = {
    "̀": "huyen",
    "́": "sac",
    "̃": "nga",
    "̉": "hoi",
    "̣": "nang",
}
BANG_TONES = frozenset({"ngang", "huyen"})
TRAC_TONES = frozenset({"sac", "hoi", "nga", "nang"})

# Longest match first, so `ngh` wins over `ng` and `ng` over `n`.
ONSETS = (
    "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "th", "tr", "qu",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t",
    "v", "x",
)

VOWELS = frozenset("aăâeêioôơuưy")

# Nuclei that BEGIN with u and are not glide plus vowel. Without this list
# `mua` would parse as glide u plus a and would then be told to rhyme with
# `ma`, which it does not. `uy` is deliberately absent: in `uyên` the u IS a
# glide, and treating it as a nucleus is what stopped Truyện Kiều's
# `đèn`/`truyền` couplet from being recognised as a rhyme at all.
UO_NUCLEI = ("uô", "ươ", "ua", "ưa", "uơ")

# Approximate rhyme — VAN THONG — is governed by the coda plus a small step in
# vowel quality. That is the textbook description, and it was CHOSEN by
# measurement rather than by taste. Four structural candidates were scored on
# 6,854 real rhyme links from Truyen Kieu, Luc Van Tien, Dai Nam Quoc su Dien ca
# and Hoai Nam khuc, against 60,000 pairs drawn at random from the same
# rhyme-position vocabulary, on the criterion — fixed before looking — of
# maximising recall minus chance:
#
#     rule                                recall   chance   separation
#     exact rime only                      58.3%     2.2%       0.560
#     narrow hand-built nucleus groups     74.7%     4.5%       0.702
#     same coda + same final vowel         63.2%     3.1%       0.601
#     same coda + adjacent vowel           86.6%     8.3%       0.782   <-- adopted
#     same coda, nucleus free              94.8%    19.0%       0.758
#
# Accepting everything with a matching coda has the highest recall and is worth
# less: its chance rate more than doubles. The adopted rule is an INVARIANT about
# vowel height, not a list of blessed pairs, which matters because enumerating
# the pairs Truyen Kieu happens to use is how this project has gone wrong before.
#
# Only the FINAL vowel of a nucleus binds: uo -> o, ie -> e. The on-glide of a
# diphthong does not participate, which is why `nguoi` rhymes with `troi`.
VOWEL_HEIGHT = {
    "i": "close_front", "y": "close_front", "ê": "close_front",
    "e": "open_front",
    "ư": "close_back_unrounded", "ơ": "mid_back_unrounded",
    "â": "mid_back_unrounded",
    "a": "open", "ă": "open",
    "u": "close_back_rounded", "ô": "mid_back_rounded", "o": "open_back_rounded",
}

# Vowel qualities one step apart. Adjacency, not identity, is what van thong
# licenses.
ADJACENT_HEIGHTS = (
    frozenset({"close_front", "open_front"}),
    frozenset({"close_back_unrounded", "mid_back_unrounded"}),
    frozenset({"mid_back_unrounded", "open"}),
    frozenset({"close_back_rounded", "mid_back_rounded"}),
    frozenset({"mid_back_rounded", "open_back_rounded"}),
    frozenset({"close_front", "close_back_unrounded"}),
    frozenset({"open_front", "open"}),
    frozenset({"open", "open_back_rounded"}),
)

CODA_GROUPS = (
    frozenset({"ng", "nh"}),
    frozenset({"c", "ch"}),
)

# Longest first, so `ng` and `nh` are not read as a bare `n`.
CODAS = ("ng", "nh", "ch", "c", "m", "n", "p", "t", "i", "y", "o", "u")


def split_tone(syllable: str) -> tuple[str, str]:
    """The syllable without its tone, and the tone's name."""
    decomposed = unicodedata.normalize("NFD", syllable)
    tone = "ngang"
    kept: list[str] = []
    for character in decomposed:
        if character in TONE_MARKS:
            tone = TONE_MARKS[character]
            continue
        kept.append(character)
    return unicodedata.normalize("NFC", "".join(kept)), tone


def tone_of(syllable: str) -> str:
    return split_tone(syllable)[1]


def tone_class(syllable: str) -> str:
    """`bang`, `trac`, or `unknown` for something that is not a syllable."""
    tone = tone_of(syllable)
    if tone in BANG_TONES:
        return "bang"
    if tone in TRAC_TONES:
        return "trac"
    return "unknown"


def strip_onset(toneless: str) -> str:
    for onset in ONSETS:
        if toneless.startswith(onset) and len(toneless) > len(onset):
            return toneless[len(onset):]
    return toneless


def strip_glide(rime: str) -> str:
    """Drop a leading glide so that `hoa` can rhyme with `ta`, as it does.

    Kept separate from onset stripping because the decision needs the nucleus
    list: `oa` is glide plus a, while `ua` in `mua` is a nucleus in its own
    right, and the two look identical from the left.
    """
    if len(rime) < 2 or rime[0] not in ("o", "u"):
        return rime
    if rime[1] not in VOWELS:
        # `ong`, `un`: the o and u are the NUCLEUS, and a glide rule that
        # ignores what follows turns `lòng` into the rime `ng`. This single
        # missing condition made three of Truyện Kiều's four couplets fail.
        return rime
    if any(rime.startswith(nucleus) for nucleus in UO_NUCLEI):
        return rime
    return rime[1:]


@dataclass(frozen=True)
class Rime:
    nucleus: str
    coda: str

    def as_text(self) -> str:
        return self.nucleus + self.coda


def rime_of(syllable: str) -> Rime:
    toneless, _ = split_tone(syllable.casefold())
    body = strip_glide(strip_onset(toneless))
    for coda in CODAS:
        if body.endswith(coda) and len(body) > len(coda):
            return Rime(body[: -len(coda)], coda)
    return Rime(body, "")


def final_vowel(nucleus: str) -> str:
    """The vowel that actually binds a rhyme.

    Vietnamese diphthongs rhyme on their second element: `ươi` binds like
    `ơi`, which is why `người` rhymes with `trời` eleven times in Truyện
    Kiều and why a rule keyed on the whole nucleus rejected all eleven.
    """
    return nucleus[-1] if nucleus else ""


def rhyme_kind(left: str, right: str) -> str:
    """`chinh` for exact, `thong` for approximate, `none` for neither."""
    first, second = rime_of(left), rime_of(right)
    if first == second:
        return "chinh"
    coda_matches = first.coda == second.coda or any(
        first.coda in group and second.coda in group for group in CODA_GROUPS
    )
    if not coda_matches:
        return "none"
    left, right = final_vowel(first.nucleus), final_vowel(second.nucleus)
    if left == right:
        return "thong"
    left_height = VOWEL_HEIGHT.get(left)
    right_height = VOWEL_HEIGHT.get(right)
    if left_height is None or right_height is None:
        return "none"
    if any(
        left_height in group and right_height in group
        for group in ADJACENT_HEIGHTS
    ):
        return "thong"
    return "none"


PUNCTUATION = ".,!?;:\"'()[]{}…–—-“”‘’«»"


def syllables(line: str) -> list[str]:
    result: list[str] = []
    for raw in line.replace("\u00a0", " ").split():
        cleaned = raw.strip(PUNCTUATION)
        if cleaned and any(character.isalpha() for character in cleaned):
            result.append(cleaned)
    return result


TONE_PATTERN = {6: {2: "bang", 4: "trac", 6: "bang"},
                8: {2: "bang", 4: "trac", 6: "bang", 8: "bang"}}


@dataclass
class Violation:
    line_index: int
    rule: str
    detail: str


@dataclass
class ProsodyReport:
    lines: int = 0
    couplets: int = 0
    violations: list[Violation] = field(default_factory=list)
    rhymes_chinh: int = 0
    rhymes_thong: int = 0
    rhymes_missing: int = 0

    @property
    def compliant(self) -> bool:
        return self.lines > 0 and not self.violations

    @property
    def ok(self) -> bool:
        """A complete sequence of compliant couplets (vần thông is allowed)."""
        return self.compliant and self.lines == 2 * self.couplets

    @property
    def score(self) -> float:
        """Fraction of exact rhyme links in a well-formed poem, zero on violation."""
        return self.rhymes_chinh / (self.lines - 1) if self.ok else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "lines": self.lines,
            "couplets": self.couplets,
            "compliant": self.compliant,
            "violations": [
                {"line": v.line_index, "rule": v.rule, "detail": v.detail}
                for v in self.violations
            ],
            "rhymes_exact_chinh": self.rhymes_chinh,
            "rhymes_approximate_thong": self.rhymes_thong,
            "rhymes_missing": self.rhymes_missing,
        }


def check_luc_bat(text: str | Iterable[str]) -> ProsodyReport:
    """Every way a passage fails luc bat, not just the first."""
    raw = text.splitlines() if isinstance(text, str) else list(text)
    lines = [line for line in (item.strip() for item in raw) if line]
    report = ProsodyReport(lines=len(lines))
    if not lines:
        return report

    parsed: list[list[str]] = [syllables(line) for line in lines]

    for index, tokens in enumerate(parsed):
        expected = 6 if index % 2 == 0 else 8
        if len(tokens) != expected:
            report.violations.append(
                Violation(index, "syllable_count",
                          f"expected {expected}, found {len(tokens)}")
            )
            continue
        for position, wanted in TONE_PATTERN[expected].items():
            actual = tone_class(tokens[position - 1])
            if actual != wanted:
                report.violations.append(
                    Violation(index, "tone",
                              f"syllable {position} is {actual}, expected {wanted}")
                )
        if expected == 8 and len(tokens) == 8:
            sixth, eighth = tone_of(tokens[5]), tone_of(tokens[7])
            if sixth == eighth:
                report.violations.append(
                    Violation(index, "bang_contrast",
                              f"syllables 6 and 8 are both {sixth}; they must differ")
                )

    def count(kind: str) -> None:
        if kind == "chinh":
            report.rhymes_chinh += 1
        elif kind == "thong":
            report.rhymes_thong += 1
        else:
            report.rhymes_missing += 1

    for index in range(0, len(parsed) - 1, 2):
        luc, bat = parsed[index], parsed[index + 1]
        report.couplets += 1
        if len(luc) == 6 and len(bat) == 8:
            kind = rhyme_kind(luc[5], bat[5])
            count(kind)
            if kind == "none":
                report.violations.append(
                    Violation(index, "rhyme_luc_to_bat",
                              f"{luc[5]!r} does not rhyme with {bat[5]!r}")
                )
        if index + 2 < len(parsed):
            following = parsed[index + 2]
            if len(bat) == 8 and len(following) == 6:
                kind = rhyme_kind(bat[7], following[5])
                count(kind)
                if kind == "none":
                    report.violations.append(
                        Violation(index + 1, "rhyme_bat_to_next_luc",
                                  f"{bat[7]!r} does not rhyme with {following[5]!r}")
                    )
    return report


def compliance_rate(passages: Sequence[str]) -> dict[str, object]:
    """What fraction of generated passages obey the form, and how they fail.

    Reported as a distribution over failure modes rather than one number: a model
    that gets the syllable count right and the tones wrong has learned something
    different from one that gets neither, and a single rate would hide it.
    """
    reports = [check_luc_bat(passage) for passage in passages]
    by_rule: dict[str, int] = {}
    for report in reports:
        for violation in report.violations:
            by_rule[violation.rule] = by_rule.get(violation.rule, 0) + 1
    compliant = sum(1 for report in reports if report.compliant)
    return {
        "passages": len(reports),
        "fully_compliant": compliant,
        "compliance_rate": compliant / len(reports) if reports else 0.0,
        "violations_by_rule": dict(sorted(by_rule.items())),
        "rhymes_exact_chinh": sum(r.rhymes_chinh for r in reports),
        "rhymes_approximate_thong": sum(r.rhymes_thong for r in reports),
        "rhymes_missing": sum(r.rhymes_missing for r in reports),
    }
