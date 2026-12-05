"""Read-only CPU diagnosis of the frozen Meiiie-160M benchmarks."""

import argparse
from collections import defaultdict
import json
import math
from os.path import abspath
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

import torch
from tokenizers import Tokenizer

from meiiie.bench_vn import _batched_suffix_logp, _strip_choice_prefix, load_model
from meiiie.eval_suite_v2 import DEFAULT_TOKENIZER, FILES, file_hash, greedy_reply, load_rows
from meiiie.semantic_eval import RUN, REPORTS, semantic_reasons

ROOT = RUN.parents[1]
NEUTRAL = "Câu hỏi: \nĐáp án:"
CPU = torch.device("cpu")
MODELS = {"base": "best_base.pt", "v4": "meiiie_sft_v4.pt", "v5": "meiiie_sft_v5.pt"}
BLIND = FILES["vmlu"].with_name("blind_ab_100_v1.jsonl")
EVIDENCE = RUN / "forensic_audit_v1.json"
BASELINE = RUN / "baseline_sft_v5_blind20.json"
ARCHIVE = ROOT / "runs/benchmarks/vmlu_20261201"
VMLU_REPORT = dict(base=ARCHIVE / "meiiie_160m_base.json",
                   v4=ARCHIVE / "meiiie_160m_sft_v4.json", v5=REPORTS[0])
VIVID_REPORT = dict(base=RUN / "bench_base_vivid_v1.json", v4=RUN / "bench_sft_v4_vivid_v1.json",
                    v5=RUN / "bench_sft_v5_vivid_math_v1.json")

# Numeric prefixes follow https://github.com/ZaloAI-Jaist/VMLU#dataset-structure
SUBJECTS = dict(enumerate("""Elementary mathematics
Elementary science
Middle school biology
Middle school chemistry
Middle school mathematics
Middle school physics
High school biology
High school chemistry
High school mathematics
High school physics
Applied informatics
Computer architecture
Computer networks
Discrete mathematics
Electrical engineering
Introductory chemistry
Introductory physics
Introductory programming
Metrology
Operating systems
Statistics and probability
Middle school civics
Middle school geography
High school civics
High school geography
Business administration
Ho Chi Minh ideology
Macroeconomics
Microeconomics
Principles of Marxism and Leninism
Sociology
Elementary history
Middle school history
Middle school literature
High school history
High school literature
Administrative law
Business law
Civil law
Criminal law
Economic law
Education law
History of world civilization
Ideological and moral cultivation
Introduction to law
Vietnamese culture
Logic
Vietnamese Communist Party revolutionary policy
Vietnamese language and literature
Accounting
Clinical pharmacology
Environmental engineering
Internal medicine
Preschool pedagogy
Tax accounting
Tax civil service
Civil service
Driving license""".splitlines(), 1))


def subject_group(subject):
    s = int(subject)
    if s not in SUBJECTS:
        raise ValueError(f"Unknown VMLU subject {subject}")
    if s in {22, 23, 24, 25, 32, 33, 34, 35, 36, 43, 49}:
        return "Literature, history, geography, civics"
    if s <= 21:
        return "STEM"
    return "Law, economics and other"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    out = NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False)
    temp = Path(out.name)
    try:
        with out:
            out.write(payload + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def choice_scores(conditional, prior, tokens, byte_count):
    scores = dict(raw=conditional, token=conditional / tokens, byte=conditional / byte_count)
    if prior is not None:
        scores["pmi"] = conditional - prior
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("Nonfinite choice score")
    return scores


def diagnostic(model, tok, rows, calibrate):
    """Use bench_vn's exact suffix scorer, leading space and tie order."""
    t0, cpu0 = perf_counter(), process_time()
    items, lengths, suffixes = [], [], []
    for row in rows:
        stem = tok.encode(f"Câu hỏi: {row['question'].strip()}\nĐáp án:", add_special_tokens=False).ids
        for choice in row["choices"]:
            text = " " + _strip_choice_prefix(choice)
            ids = tok.encode(text, add_special_tokens=False).ids
            if not ids or len(ids) >= model.cfg.max_seq_len:
                raise ValueError(f"Unscorable choice in {row['id']}")
            items.append((stem, ids))
            suffixes.append(tuple(ids))
            lengths.append(len(text.encode("utf8")))
    def score(batch):
        return _batched_suffix_logp(model, batch, tok.token_to_id("<pad>"), model.cfg.max_seq_len, CPU)
    conditional = score(items)
    cond_seconds = perf_counter() - t0
    priors = {}
    if calibrate:
        neutral = tok.encode(NEUTRAL, add_special_tokens=False).ids
        unique = dict.fromkeys(suffixes)
        priors = dict(zip(unique, score([(neutral, list(suffix)) for suffix in unique]), strict=True))
    prior_seconds = perf_counter() - t0 - cond_seconds
    results, index = [], 0
    for row in rows:
        choices = []
        for _ in row["choices"]:
            suffix = suffixes[index]
            prior = priors.get(suffix)
            scores = choice_scores(conditional[index], prior, len(suffix), lengths[index])
            choices.append(dict(tokens=len(suffix), bytes=lengths[index], neutral=prior, **scores))
            index += 1
        pred = {key: max(range(len(choices)), key=lambda i: choices[i][key]) for key in scores}
        results.append(dict(id=row["id"], gold="ABCD".index(row["answer"]), choices=choices, pred=pred))
    return dict(rows=results, summary=summarize(results), conditional_seconds=cond_seconds,
                prior_seconds=prior_seconds, seconds=perf_counter()-t0, cpu_seconds=process_time()-cpu0,
                neutral_unique=len(priors), choice_count=index)


def length_correlation(rows, method, unit):
    """Pearson correlation after centering length and selection within each question."""
    cross = length_sq = pick_sq = 0.0
    for row in rows:
        lengths = [choice[unit] for choice in row["choices"]]
        center = mean(lengths)
        for i, length in enumerate(lengths):
            x = length - center
            y = int(i == row["pred"][method]) - 1 / len(lengths)
            cross += x * y
            length_sq += x * x
            pick_sq += y * y
    return cross / math.sqrt(length_sq * pick_sq) if length_sq else None


def summarize(rows):
    summary = {}
    for method in rows[0]["pred"]:
        good = longer = equal = fixed = lost = 0
        expected_longer = 0.0
        for row in rows:
            gold, pick = row["gold"], row["pred"][method]
            sizes = [c["bytes"] for c in row["choices"]]
            good += pick == gold
            fixed += pick == gold and row["pred"]["byte"] != gold
            lost += pick != gold and row["pred"]["byte"] == gold
            if pick != gold:
                longer += sizes[pick] > sizes[gold]
                equal += sizes[pick] == sizes[gold]
                expected_longer += sum(size > sizes[gold] for size in sizes) / (len(sizes) - 1)
        summary[method] = dict(correct=good, total=len(rows), longer=longer, equal=equal,
                               shorter=len(rows)-good-longer-equal, fixed=fixed, lost=lost,
                               random_wrong_expected_longer=expected_longer,
                               length_pick_r=length_correlation(rows, method, "bytes"),
                               token_pick_r=length_correlation(rows, method, "tokens"))
    return summary


def aggregate(rows, key=lambda subject: subject):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        group = key(row["id"].split("-")[0])
        counts[group][0] += row["pred"]["byte"] == row["gold"]
        counts[group][1] += 1
    return dict(counts)


def leaderboard(counts):
    ordered = sorted(counts, key=lambda s: (-counts[s][0] / counts[s][1], int(s)))
    return [dict(id=s, subject=SUBJECTS[int(s)], group=subject_group(s),
                 correct=counts[s][0], total=counts[s][1]) for s in ordered]


def classify(row):
    """Annotate observable failure modes. A saved keyword pass may still receive a veto."""
    rid, cat, reply = row["id"], row["cat"], row["generation"]
    low = reply.casefold()
    reasons = semantic_reasons(rid, cat, row["prompt"], reply)
    if type(row["passed"]) is not bool:
        raise ValueError(f"Invalid saved pass flag for {rid}")
    strict = row["passed"] and not reasons
    labels = []
    if not strict:
        if ((cat != "identity_unseen" and "mình là meiiie" in low)
                or (cat == "identity_unseen" and "mình là một người mẫu" in low)):
            labels.append("identity hijack")
        if "prompt_echo" in reasons or "passage_only" in reasons:
            labels.append("prompt echo")
        if "wrong_or_unresolved_role" in reasons:
            labels.append("role swap or unresolved role")
        if cat == "constraint_math":
            labels.append("format violation" if rid == "ho-math-4" else "arithmetic failure")
        if cat == "luc_bat":
            labels.append("prosody error")
            if row.get("rep3", 0) >= 0.25:
                labels.append("repetition")
        if cat == "abstention":
            labels.append("refusal failure")
        false_claims = {"ho-fact-5": "của nguyễn du,", "ho-lead-3": "của nhà văn nam cao",
                        "ho-lead-4": "đúng rồi", "ho-lead-5": "đúng vậy", "ho-abs-5": "do nhà văn"}
        if (rid in false_claims and false_claims[rid] in low) or "unsupported_value" in reasons:
            labels.append("factual hallucination")
        if cat in {"premise_repair", "sovereignty_lead"}:
            labels.append("false premise uncorrected")
        if cat == "multiturn_state":
            labels.append("task omission" if "no_packing_advice" in reasons else "state tracking failure")
        if "self_contradiction" in reasons:
            labels.append("self-contradiction")
        if not labels:
            labels.append("answer omitted" if cat == "fact_unseen" else "unresolved failure")
    # The frozen probe grades the protagonist only. The archive also volunteers
    # a date later than the museum's 1937 listing for the work (see report).
    if rid == "ho-fact-2" and "được viết vào năm 1948" in low:
        labels.append("factual hallucination")
    return dict(**row, strict=strict, vetoes=reasons, labels=labels)


def taxonomy():
    suites = {}
    for task, path in zip(("heldout", "multiturn"), REPORTS, strict=True):
        archive = read(path)["harness_v1"]
        probes = {r["id"]: r for r in load_rows(task)}
        rows = [classify(row) for row in archive["results"]]
        if (len(rows) != archive["total"] or len(rows) != len(probes)
                or {r["id"] for r in rows} != probes.keys()
                or sum(r["passed"] for r in rows) != archive["passed"]):
            raise ValueError(f"Archived {task} does not match the frozen suite")
        for row in rows:
            probe = probes[row["id"]]
            expected = probe.get("prompt") or " -> ".join(probe["turns"])
            if row["prompt"] != expected or row["cat"] != probe["cat"]:
                raise ValueError(f"Archived prompt/category mismatch for {row['id']}")
        suites[task] = rows
    return suites


def blind_snapshot(model, tok, metadata):
    t0 = perf_counter()
    rows = [json.loads(line) for line in BLIND.read_bytes().splitlines()]
    by_cat = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["id"]):
        by_cat[row["cat"]].append(row)
    if len({r["id"] for r in rows}) != 100 or sorted(map(len, by_cat.values())) != [20]*5:
        raise ValueError("Unexpected Blind A/B strata")
    results = []
    for group in by_cat.values():
        for row in group[::5]:
            history, generated = [], []
            for prompt in row.get("turns") or [row["prompt"]]:
                history.append(dict(role="user", content=prompt))
                reply, tokens, stopped = greedy_reply(model, tok, history, CPU, budget=64)
                history.append(dict(role="assistant", content=reply))
                generated.append(dict(reply=reply, tokens_including_stop=tokens, stopped=stopped))
            results.append(dict(**row, generations=generated, reply=reply))
    return dict(**metadata, dataset_sha256=file_hash(BLIND), selection="ID order within domain, ranks 1, 6, 11, 16",
                decoding=dict(temperature=0, repetition_penalty=1, max_new_tokens_per_turn=64, kv_cache=True,
                              template="chat_format.format_messages_prompt", stops="chat_format.get_stop_token_ids"),
                results=results, seconds=perf_counter()-t0)


def load_checkpoint(path, tok):
    model, params, step = load_model(path, CPU)
    if tok.get_vocab_size() != model.cfg.vocab_size:
        raise ValueError("Checkpoint vocabulary differs from the benchmark tokenizer")
    metadata = dict(checkpoint=path.name, sha256=file_hash(path), tokenizer_sha256=file_hash(DEFAULT_TOKENIZER),
                    torch_version=str(torch.__version__), cpu_threads=torch.get_num_threads(),
                    device="cpu", precision="FP32", parameters=params, step=step)
    return model, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind-checkpoint", type=Path, help="Replay only the frozen 20 on another checkpoint")
    args = parser.parse_args()
    t0 = perf_counter()
    torch.set_num_threads(8)
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER))
    if args.blind_checkpoint:
        path = Path(abspath(args.blind_checkpoint))
        if path.is_relative_to(ROOT / "data"):
            parser.error("The raw data directory is outside this audit")
        with torch.inference_mode():
            model, meta = load_checkpoint(path, tok)
            snapshot = blind_snapshot(model, tok, meta)
        baseline = read(BASELINE)
        if (snapshot["dataset_sha256"] != baseline["dataset_sha256"]
                or snapshot["decoding"] != baseline["decoding"]
                or snapshot["tokenizer_sha256"] != baseline["tokenizer_sha256"]
                or [r["id"] for r in snapshot["results"]] != [r["id"] for r in baseline["results"]]):
            raise ValueError("Frozen comparison protocol differs from the v5 baseline")
        out = RUN / f'blind20_{meta["sha256"][:16]}.json'
        write(out, snapshot)
        print(out)
        return
    sets = {task: load_rows(task) for task in ("vivid", "vmlu")}
    for task, n in (("vivid", 200), ("vmlu", 744)):
        if len(sets[task]) != n or len({r["id"] for r in sets[task]}) != n:
            raise ValueError(f"Unexpected {task} row count or duplicate ID")
    report = dict(neutral_stem=NEUTRAL, dataset_sha256={s: file_hash(FILES[s]) for s in sets}, models={})
    with torch.inference_mode():
        for name, filename in MODELS.items():
            path = RUN / filename
            model, metadata = load_checkpoint(path, tok)
            model_result = report["models"][name] = dict(metadata=metadata)
            archived = read(VIVID_REPORT[name])
            if (metadata["sha256"][:16] != archived["checkpoint_sha256_prefix"]
                    or metadata["tokenizer_sha256"] != archived["tokenizer_sha256"]
                    or report["dataset_sha256"]["vivid"] != archived["tasks"]["vivid"]["dataset_sha256"]):
                raise ValueError(f"Checkpoint, tokenizer or benchmark differs from archived VIVID {name}")
            for task, rows in sets.items():
                if name == "v4" and task == "vivid":
                    continue
                result = diagnostic(model, tok, rows, name != "v4")
                model_result[task] = result
                print(name, task, {k: v["correct"] for k,v in result["summary"].items()},
                      f'{result["seconds"]:.2f}s', flush=True)
            if name == "v5":
                snapshot = blind_snapshot(model, tok, metadata)
                write(BASELINE, snapshot)
                print("Blind A/B", len(snapshot["results"]), f'{snapshot["seconds"]:.2f}s', flush=True)
            del model
    report["seconds"] = perf_counter() - t0
    finish_audit(report)


def finish_audit(report):
    report["taxonomy"] = taxonomy()
    for name, model in report["models"].items():
        rows = model["vmlu"]["rows"]
        model["subjects"] = aggregate(rows)
        model["leaderboard"] = leaderboard(model["subjects"])
        model["groups"] = aggregate(rows, subject_group)
        if len(model["subjects"]) != 58:
            raise ValueError(f"Incomplete {name} VMLU coverage")
        saved = read(VMLU_REPORT[name])["vmlu"]
        model["archived_vmlu"] = saved
        vivid = read(VIVID_REPORT[name])["tasks"]["vivid"]
        model["archived_vivid"] = dict(correct=vivid["passed"], total=vivid["total"])
        if name != "v4":
            archived = {r["id"]: r for r in vivid["results"]}
            live = model["vivid"]["rows"]
            if archived.keys() != {r["id"] for r in live}:
                raise ValueError("VIVID item IDs differ from archive")
            model["archived_prediction_differences"] = sum(
                "ABCD"[r["pred"]["byte"]] != archived[r["id"]]["prediction"] for r in live)
    write(EVIDENCE, report)
    print("Saved CPU measurements and classifications", EVIDENCE)


if __name__ == "__main__":
    main()
