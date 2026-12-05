"""Build conversations from original, individually written Vietnamese pieces (CPU)."""
from collections import Counter
from pathlib import Path
import re

from meiiie.prosody import check_luc_bat
from meiiie.sft_v65_audit import OUT, grams, rank, style, words, write_pack

NAME = "vn_creative_craft_v3"
BANK = Path(__file__).with_name("creative_craft_v3.txt")
TAGS = dict(advice="<|hoithoai|>", scene="<|vanhoc|>", dialogue="<|hoithoai|>", poem="<|tho|>")
TARGET = dict(advice=9, scene=7, dialogue=7, poem=7)


def materialize():
    groups = {}
    seen_lines, seen_prompts, seen_replies = set(), set(), set()
    poem_triples = set()
    for line in BANK.read_text("utf8").splitlines():
        if not line:
            continue
        if line.startswith("@"):
            family = line[1:]
            if family in groups:
                raise ValueError(family)
            group = groups[family] = []
            continue
        code, prompt, reply = line.split("|")
        pillar = {"A":"advice", "S":"scene", "D":"dialogue", "P":"poem"}[code]
        reply = reply.replace(" / ", "\n")
        if prompt in seen_prompts or reply in seen_replies:
            raise ValueError(prompt)
        seen_prompts.add(prompt)
        seen_replies.add(reply)
        if pillar in ("scene", "advice"):
            sentences = re.findall(r"[^.!?…]+[.!?…]+[”’]?", reply)
            if not 3 <= len(sentences) <= (4 if pillar == "scene" else 5):
                raise ValueError(("sentences", prompt))
        if pillar == "dialogue" and (len(reply.splitlines()) != 4 or
                                     not all(s.startswith("– ") for s in reply.splitlines())):
            raise ValueError(("dialogue", prompt))
        if pillar == "poem":
            meter = check_luc_bat(reply)
            triples = list(grams(words(reply), 3))
            lines = {" ".join(words(s)) for s in reply.splitlines()}
            if (meter.lines not in (2, 4) or not meter.compliant or meter.score != 1 or
                    len(triples) != len(set(triples)) or poem_triples.intersection(triples)
                    or len(lines) != meter.lines or lines & seen_lines):
                raise ValueError(("poem", prompt, meter.as_dict()))
            seen_lines.update(lines)
            poem_triples.update(triples)
        row = dict(source=NAME, family_id=f"{NAME}/{family}", pillar=pillar,
                   domain_tag=TAGS[pillar], messages=[dict(role="user", content=prompt),
                                                       dict(role="assistant", content=reply)])
        style(row)
        group.append(row)
    if len(groups) != 22:
        raise ValueError(f"Expected 22 setting families, got {len(groups)}")
    held = set(sorted(groups, key=lambda f: rank(NAME+"/"+f))[:2])
    splits = {"train": [], "eval": []}
    for f, rows in groups.items():
        if Counter(r["pillar"] for r in rows) != TARGET:
            raise ValueError(("family quotas", f))
        split = "eval" if f in held else "train"
        splits[split].extend(dict(r, split=split) for r in rows)
    for rows in splits.values():
        rows.sort(key=lambda r: rank(r["messages"][0]["content"]))
    return splits


def build(directory=OUT):
    return write_pack(NAME, materialize(), directory)


if __name__ == "__main__":
    print(build()["splits"])
