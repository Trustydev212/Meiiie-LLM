"""Mine verified live mistakes from training conversations for Stage 4 SimPO."""
import argparse
from collections import Counter
from contextlib import nullcontext
from itertools import islice
import json
from pathlib import Path
import re
import unicodedata

import torch
from tokenizers import Tokenizer

from meiiie.bench_vn import load_model
from meiiie.build_multitask_rlvr import ASTRA, frozen_fields, overlap_checker
from meiiie.chat_format import END_TOKEN, format_messages_prompt, get_stop_token_ids
from meiiie.eval_suite_v2 import DEFAULT_TOKENIZER
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.post_train import _encode_pair, rlvr_passed, rlvr_reward
from meiiie.semantic_eval import has_self_contradiction, is_prompt_echo
from meiiie.verifiers_vn import math_reference_final, verify_format_constraints, verify_math_numeric


DEFAULT_NAMES = ("math_logic_vn_v1", "vn_wiki_fact_qa_v1", "vn_geo_2025_2026_v1")
DATA = Path(__file__).resolve().parents[1] / "data"
REGIONS = ("bắc bộ", "trung bộ", "nam bộ")


def norm(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def read_rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def history_and_gold(row):
    messages = row.get("messages")
    if messages is None:
        messages = [{"role": "user", "content": row["prompt"]}]
    if not messages or any(m["role"] != ("assistant" if i % 2 else "user")
                           or not m["content"].strip() for i, m in enumerate(messages)):
        raise ValueError("Expected nonempty alternating chat turns")
    if messages[-1]["role"] == "assistant":
        return messages[:-1], messages[-1]["content"].strip()
    gold = row.get("chosen", row.get("reference"))
    if not isinstance(gold, str):
        raise ValueError("Missing chosen/reference answer")
    passage = row.get("spec", {}).get("passage")
    if passage and not any(passage in m["content"] for m in messages):
        messages = [*messages[:-1], dict(role="user", content=passage + "\n\n" + messages[-1]["content"])]
    return messages, gold.strip()


def conflict(row, prompt, gold, reply):
    """Closed answer domains only. Missing words in open-ended prose prove nothing."""
    evidence = row.get("verification", {})
    if evidence.get("bindings"):
        expected = norm(evidence["bindings"][-1])
        actor = re.sub(r"^(?:người đó là |là )", "", reply.rstrip(".!"))
        alternatives = {norm(name) for name in evidence["actors"]} - {expected}
        if expected in gold and actor in alternatives:
            return "wrong_actor"
    if evidence.get("latest") and evidence.get("replaced"):
        current, stale = (norm(evidence[k]) for k in ("latest", "replaced"))
        if current in gold and stale not in gold and reply.rstrip(".!") in {
            stale, gold.replace(current, stale).rstrip(".!")
        }:
            return "stale_entity"
    if "miền nào" in prompt and sum(r in gold for r in REGIONS) == 1:
        region = re.fullmatch(r"(?:(?:miền|ở|thuộc|nằm ở) )*(bắc bộ|trung bộ|nam bộ)[.!]?", reply)
        if region and region[1] not in gold:
            return "wrong_region"
    code = re.search(r"\bcó mã (\d+)\.$", gold)
    if code and re.fullmatch(r"(?:mã (?:là )?)?\d+[.!]?", reply):
        if int(re.search(r"\d+", reply)[0]) != int(code[1]):
            return "wrong_code"
    if row.get("task_type") == "grounded" and not row["spec"].get("unanswerable"):
        if reply.rstrip(".") in {"không đủ thông tin", "không đủ dữ kiện"}:
            return "false_abstention"
    return None


def failure_reason(row, prompt, gold, reply):
    answer, reference, question = map(norm, (reply, gold, prompt))
    if answer == reference:
        return None
    if not re.search(r"\w", answer):
        return "empty_answer"
    if vietnamese_ai_slop_hits(reply):
        return "ai_slop"
    task = row.get("task_type")
    contract = dict(row, prompt=prompt)
    if task in {"format", "grounded", "math", "luc_bat"}:
        # A declarative answer can share most of the question's vocabulary.
        # Score its explicit format independently of the suite's broad echo veto.
        reward = (verify_format_constraints(reply, row["spec"]) if task == "format"
                  else rlvr_reward(contract, reply))
        passed = rlvr_passed(contract, reply, reward)
        if passed and task != "format":
            return None
        if not passed and task in {"format", "luc_bat"}:
            return task + "_constraint"
        if task == "math" and reward == -0.5:
            return "numeric_mismatch"
    if (re.fullmatch(r"(?:mình|tôi|tớ) (?:tên |tên gọi )?là meiiie[.! ]*", answer)
            and "meiiie" not in reference and not re.search(r"bạn (?:là ai|tên (?:là )?gì)|giới thiệu bản thân", question)):
        return "identity_hijack"
    if has_self_contradiction(reply):
        return "self_contradiction"
    # The suite's broad echo metric also fires on correct declarative restatements.
    if is_prompt_echo(prompt, reply) and (answer.rstrip("?.! ") == question.rstrip("?.! ")
                                          or (answer.endswith("?") and question.endswith(answer))):
        return "prompt_echo"
    family = row.get("family_id", "")
    if family.startswith("math_logic_vn_v1/"):
        if verify_math_numeric(prompt, reply, gold, family):
            return None
        kind = family.split("/")[-2]
        final = math_reference_final(reference)
        if kind == "clock":
            clock = r"(\d{1,2}) giờ (\d{1,2}) phút"
            actual = re.fullmatch(r"(?:đúng |bây giờ là |khi ấy là )?" + clock + r"[.]?", answer)
            target = re.search(clock, final)
            if target and actual and (int(actual[1]) % 12, int(actual[2])) != (int(target[1]) % 12, int(target[2])):
                return "numeric_mismatch"
        if kind in {"digits", "list", "yes_no"}:
            if kind == "digits" and verify_math_numeric(answer, expected=reference) == 1:
                return None
            actual_items = [s.strip() for s in answer.rstrip(".!").split(",")]
            expected_items = [s.strip() for s in reference.rstrip(".!").split(",")]
            if actual_items != expected_items:
                return "answer_contract"
        # Certify a wrong integer only for an unambiguous single-quantity result.
        values = re.findall(r"\d+", final)
        if len(values) == 1:
            unit = final.split(values[0], 1)[1].strip()
            match = re.fullmatch(r"(?:đáp (?:án|số) (?:là )?)?(\d+)(?: " + re.escape(unit) + r")?[.]?", answer)
            if match and int(match[1]) != int(values[0]):
                return "numeric_mismatch"
            # Same assertion and unit with a different value. Restrict decimal
            # fractions to two places to avoid ambiguous thousands separators.
            statement = final.replace(" của ", " ")
            before, _, after = statement.partition(values[0])
            match = re.fullmatch(re.escape(before) + r"(\d+(?:[.,]\d{1,2})?)" + re.escape(after),
                                 answer.rstrip(".").replace(" của ", " "))
            if match and verify_math_numeric(match[1], expected=values[0]) == -0.5:
                return "numeric_mismatch"
    return conflict(row, question, reference, answer)


def prompt_text(row):
    if "messages" in row:
        return format_messages_prompt(row["messages"], row.get("domain_tag", "<|hoithoai|>"))
    return row["prompt_text"]


def fits(tok, row, reply):
    if "messages" in row and not reply.endswith(END_TOKEN):
        reply += END_TOKEN
    return _encode_pair(tok, prompt_text(row), reply, tok.token_to_id("<eos>") or 3, 768) is not None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--sources", help="Comma-separated training JSONL paths")
    parser.add_argument("--max-prompts-per-source", type=int, default=150)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--merge-base-simpo", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--allow-eval-sources", action="store_true", help="Override the filename guard only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    sources = [ASTRA / (name + ".jsonl") for name in DEFAULT_NAMES]
    optional = ASTRA / "vn_multiturn_constraints_v1.jsonl"
    if optional.exists():
        sources.append(optional)
    if args.sources is not None:
        sources = [Path(s.strip()) for s in args.sources.split(",")]
    inputs = sources + ([args.merge_base_simpo] if args.merge_base_simpo else [])
    for path in inputs:
        if not args.allow_eval_sources and any(re.search(r"eval_|_eval\b|heldout|_valid\b|blind_ab", name.casefold())
                                              for name in (path.name, path.resolve().name)):
            parser.error(f"Refusing evaluation source: {path}")
    sidecar = args.out.with_suffix(".manifest.json")
    if args.max_prompts_per_source < 1 or args.max_new_tokens < 1 or args.out == sidecar:
        parser.error("Require positive budgets and a distinct output JSONL")
    protected = {p.resolve() for p in [*inputs, args.checkpoint, args.tokenizer]}
    for dest in (args.out, sidecar):
        if dest.resolve().is_relative_to(DATA) or dest.resolve() in protected:
            parser.error(f"Protected output path: {dest}")

    has_cuda = args.device != "cpu" and torch.cuda.is_available()
    native_bf16 = has_cuda and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    if args.device == "cuda" and not has_cuda:
        parser.error("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device("cuda" if has_cuda else "cpu")
    tok = Tokenizer.from_file(str(args.tokenizer))
    model, params, step = load_model(args.checkpoint, torch.device("cpu"))
    if model.cfg.num_loops != 1 or model.cfg.vocab_size != tok.get_vocab_size():
        parser.error("Require KV-cache support and matching tokenizer vocabulary")
    model.to(device)
    suites = frozen_fields()
    check = overlap_checker(suites)
    pairs, seen = [], set()
    skips, reasons, sampled = Counter(), Counter(), Counter()

    def isolated(row, pair):
        history = pair.get("messages", [])
        audit = dict(row, spec=row.get("spec", {}), prompt=prompt_text(pair))
        audit["messages"] = [*history, {"content": pair["chosen"]}]
        if "rejected" in pair:
            audit["messages"].append({"content": pair["rejected"]})
        return not check(audit)

    def add(pair):
        key = (norm(prompt_text(pair)), norm(pair["rejected"]))
        if key in seen:
            skips["duplicate"] += 1
            return False
        pairs.append(pair)
        seen.add(key)
        return True

    if args.merge_base_simpo:
        for pair in read_rows(args.merge_base_simpo):
            if (pair.get("split", "train") == "train" and isolated(pair, pair)
                and all(s.strip() and fits(tok, pair, s) for s in (pair["chosen"], pair["rejected"]))
                and norm(pair["chosen"]) != norm(pair["rejected"]) and not vietnamese_ai_slop_hits(pair["chosen"])):
                add(pair)
            else:
                skips["invalid_base"] += 1
    base_count = len(pairs)
    with torch.inference_mode(), (torch.autocast("cuda", torch.bfloat16) if native_bf16 else nullcontext()):
        for path in sources:
            for row in islice(read_rows(path), args.max_prompts_per_source):
                sampled[str(path)] += 1
                if row.get("split", "train") != "train":
                    skips["non_train"] += 1
                    continue
                history, gold = history_and_gold(row)
                specs = row.get("verification", {}).get("format_specs")
                if specs:
                    row = dict(row, task_type="format", spec=specs[-1])
                prompt = history[-1]["content"]
                pair = dict(messages=history, chosen=gold, domain_tag=row.get("domain_tag", "<|hoithoai|>"))
                task = row.get("task_type")
                contract = dict(row, prompt=prompt)
                if (not gold or vietnamese_ai_slop_hits(gold) or has_self_contradiction(gold)
                    or (task in {"math", "grounded", "format", "luc_bat"}
                        and not rlvr_passed(contract, gold, rlvr_reward(contract, gold)))):
                    skips["invalid_gold"] += 1
                    continue
                if not isolated(row, pair):
                    skips["frozen_overlap"] += 1
                    continue
                ids = tok.encode(prompt_text(pair), add_special_tokens=False).ids
                if not fits(tok, pair, gold) or len(ids) + args.max_new_tokens > model.cfg.max_seq_len:
                    skips["length"] += 1
                    continue
                seq = model.generate(torch.tensor([ids], device=device), max_new_tokens=args.max_new_tokens,
                                     temperature=0, stop_token_ids=get_stop_token_ids(tok), use_cache=True)
                tokens = seq[0, len(ids):].tolist()
                stopped = tokens[-1] in get_stop_token_ids(tok)
                reply = tok.decode(tokens[:-1] if stopped else tokens, skip_special_tokens=False).strip()
                if not stopped or not reply:
                    skips["unfinished" if not stopped else "empty"] += 1
                    continue
                reason = failure_reason(row, prompt, gold, reply)
                if not reason:
                    skips["no_proven_failure"] += 1
                    continue
                pair.update(rejected=reply, metadata=dict(failure_reason=reason, source=str(path),
                            family_id=row.get("family_id"), checkpoint=str(args.checkpoint)))
                if not fits(tok, pair, reply):
                    skips["length"] += 1
                elif not isolated(row, pair):
                    skips["frozen_overlap"] += 1
                elif add(pair):
                    reasons[reason] += 1
    manifest = dict(checkpoint=str(args.checkpoint), step=step, parameters=params, tokenizer=str(args.tokenizer),
                    device=str(device), precision="BF16" if native_bf16 else "FP32", max_len=768,
                    max_new_tokens=args.max_new_tokens, max_prompts_per_source=args.max_prompts_per_source,
                    sampled=sampled, base_kept=base_count, mined=sum(reasons.values()), total=len(pairs),
                    failure_reasons=reasons, skipped=skips, frozen_suites=sorted(suites))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    sidecar.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=True))
    return manifest


if __name__ == "__main__":
    main()
