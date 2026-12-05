"""Frozen Vietnamese evaluation suite. Run with python -m meiiie.eval_suite_v2.

VIVID scores unlabeled choice text in nats per UTF-8 byte (larger is better).
Math counts each frozen conversation once, grading its last reply. Earlier turns
use the model's own generations and have separate grades in the report. The
primary scores are deterministic answer-contract scores, including ordered
lists and yes/no tasks. Held-Out and Multi-Turn use 64-token native chat and the
Layer-1 raw checks plus semantic vetoes. Rate fields are fractions in [0, 1].
VMLU retains bench_vn's named accuracy percentages. Wall times are elapsed
seconds from setup through scoring, excluding report serialization.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from tokenizers import Tokenizer

from meiiie.bench_vn import cloze_scores, eval_harness_v1, eval_vmlu, load_model
from meiiie.chat_format import format_messages_prompt, get_stop_token_ids
from meiiie.verifiers_vn import verify_math_numeric


ASSETS = Path(__file__).resolve().parents[1] / "assets"
FILES = {
    "vivid": ASSETS / "benchmarks/vivid_idioms_eval_v1.jsonl",
    "math": ASSETS / "astra_curriculum/eval_math_logic_vn_v1.jsonl",
    "heldout": ASSETS / "benchmarks/harness_heldout_v2.jsonl",
    "multiturn": ASSETS / "benchmarks/multiturn_eval_v1.jsonl",
    "vmlu": ASSETS / "benchmarks/vmlu_valid.jsonl",
}
DEFAULT_TOKENIZER = ASSETS / "tokenizers/vn-bpe-32768-v2/tokenizer.json"


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(task, math_limit=0):
    rows = [json.loads(line) for line in FILES[task].read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError(f"Empty benchmark: {FILES[task]}")
    if task in {"vivid", "vmlu"}:
        for row in rows:
            n = len(row["choices"])
            if not 2 <= n <= 4 or row["answer"] not in tuple("ABCD"[:n]):
                raise ValueError(f"Invalid choices or answer: {row['id']}")
    if task == "math":
        for i, row in enumerate(rows, 1):
            row["id"] = f"math-v1-{i:03d}"
            roles = [msg["role"] for msg in row["messages"]]
            if not roles or roles != ["user", "assistant"] * (len(roles) // 2):
                raise ValueError(f"Invalid conversation: {row['id']}")
        if math_limit < 0:
            raise ValueError("math_limit must be nonnegative")
        if 0 < math_limit < len(rows):
            # Round-robin across the eight equally sized source strata, keeping
            # frozen file order within each stratum and in the resulting sample.
            groups = defaultdict(list)
            for row in rows:
                groups[row["source"]].append(row["id"])
            ranked = sorted((i, source, rid) for source, ids in groups.items()
                            for i, rid in enumerate(ids))
            keep = {rid for _, _, rid in ranked[:math_limit]}
            rows = [row for row in rows if row["id"] in keep]
    return rows


def counts(passes):
    return {"passed": sum(passes), "total": len(passes), "pass_rate": sum(passes) / len(passes)}


def eval_vivid(model, tok, rows, device):
    scores = cloze_scores(model, tok, rows, device)
    results = []
    categories = defaultdict(list)
    for i, row in enumerate(rows):
        choices = scores[i]
        if not all(math.isfinite(score) for score in choices.values()):
            raise ValueError(f"Nonfinite choice likelihood: {row['id']}")
        pred = max(choices, key=choices.get)
        passed = pred == row["answer"]
        results.append(dict(id=row["id"], gold=row["answer"], prediction=pred, passed=passed,
                            logp_per_byte=choices))
        category = row.get("category", row.get("cat"))
        if category is not None:
            categories[category].append(passed)
    dist = Counter(row["prediction"] for row in results)
    return dict(**counts([r["passed"] for r in results]),
                choice_distribution={letter: dist[letter] for letter in "ABCD"},
                by_category={cat: counts(passes) for cat, passes in categories.items()},
                results=results)


def greedy_reply(model, tok, history, device, budget=96):
    prompt = format_messages_prompt(history)
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if len(ids) + budget > model.cfg.max_seq_len or model.cfg.num_loops != 1:
        raise ValueError("Conversation exceeds KV-cache support for this checkpoint")
    x = torch.tensor([ids], device=device)
    stops = get_stop_token_ids(tok)
    out = model.generate(x, max_new_tokens=budget, temperature=0.0, repetition_penalty=1.0,
                         eos_token_id=tok.token_to_id("<eos>"), stop_token_ids=stops, use_cache=True)
    generated = out[0, len(ids):].tolist()
    stopped = generated[-1] in stops
    reply = tok.decode(generated[:-1] if stopped else generated, skip_special_tokens=False)
    return reply.strip(), len(generated), stopped


def eval_math(model, tok, rows, device):
    results = []
    families = defaultdict(list)
    sources = defaultdict(list)
    start = perf_counter()
    tokens = 0
    for i, row in enumerate(rows, 1):
        history, turns = [], []
        messages = row["messages"]
        for user, reference in zip(messages[::2], messages[1::2]):
            history.append(user)
            reply, n, stopped = greedy_reply(model, tok, history, device)
            tokens += n
            history.append(dict(role="assistant", content=reply))
            passed = verify_math_numeric(user["content"], reply, reference["content"], row["family_id"])
            turns.append(dict(prompt=user["content"], generation=reply, reference=reference["content"],
                              passed=passed, generated_tokens=n, stopped=stopped))
        passed = turns[-1]["passed"]
        results.append(dict(id=row["id"], family_id=row["family_id"], passed=passed, turns=turns))
        families[row["family_id"]].append(passed)
        sources[row["source"]].append(passed)
        if i == 5 or i % 20 == 0:
            print(f"math {i}/{len(rows)}, {tokens} sampled tokens, {perf_counter()-start:.2f}s", flush=True)
    return dict(**counts([r["passed"] for r in results]),
                all_turns_correct=counts([all(t["passed"] for t in r["turns"]) for r in results]),
                by_family={k: counts(v) for k, v in families.items()},
                by_source={k: counts(v) for k, v in sources.items()},
                failure_examples=[r for r in results if not r["passed"]][:5],
                generated_tokens_including_stops=tokens, results=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--tasks", default="vivid,math,heldout,multiturn")
    parser.add_argument("--math-limit", type=int, default=0, help="Source-stratified records, 0 for all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    tasks = [t.strip() for t in args.tasks.split(",")]
    if set(tasks) - FILES.keys() or len(tasks) != len(set(tasks)) or args.math_limit < 0:
        parser.error(f"Select unique tasks from {', '.join(FILES)} and a nonnegative math limit")
    start = perf_counter()
    device = args.device
    has_cuda = device != "cpu" and torch.cuda.is_available()
    native_bf16 = has_cuda and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    if device == "auto":
        device = "cuda" if has_cuda else "cpu"
    if device == "cuda" and not has_cuda:
        parser.error("CUDA requested but torch.cuda.is_available() is False")
    dev = torch.device(device)
    tok = Tokenizer.from_file(str(args.tokenizer))
    model, params, step = load_model(args.checkpoint, torch.device("cpu"))
    model = model.to(dev)
    if tok.get_vocab_size() != model.cfg.vocab_size:
        parser.error("Tokenizer vocabulary size differs from checkpoint")
    results = {}
    precision = "BF16 autocast" if (device == "cuda" and native_bf16) else "FP32"
    report = dict(suite_version=2, checkpoint=str(args.checkpoint), checkpoint_sha256_prefix=file_hash(args.checkpoint)[:16],
                  tokenizer=str(args.tokenizer), tokenizer_sha256=file_hash(args.tokenizer),
                  parameters=params, step=step, device=device, precision=precision,
                  torch_version=str(torch.__version__), cpu_threads=torch.get_num_threads(), math_limit=args.math_limit,
                  tasks=results)
    with torch.inference_mode(), (torch.autocast("cuda", torch.bfloat16) if (device == "cuda" and native_bf16) else nullcontext()):
        for task in tasks:
            t0 = perf_counter()
            rows = load_rows(task, args.math_limit)
            if task == "vivid":
                result = eval_vivid(model, tok, rows, dev)
            elif task == "math":
                result = eval_math(model, tok, rows, dev)
            elif task == "vmlu":
                result = eval_vmlu(model, tok, rows, dev)
            else:
                result = eval_harness_v1(model, tok, dev, probes=rows, repetition_penalty=1.0,
                                         native_chat_only=True)
                result["strict_pass_rate"] = result["strict_passed"] / len(rows)
                result["raw_pass_rate"] = result["passed"] / len(rows)
                del result["pass_rate"]  # Legacy harness returns a rounded percentage.
            if device == "cuda":
                torch.cuda.synchronize()
            result.update(sample_count=len(rows), dataset_sha256=file_hash(FILES[task]),
                          wall_seconds=perf_counter()-t0)
            results[task] = result
            print(f"{task}: {result.get('passed', result.get('cloze_correct'))}/{len(rows)} "
                  f"in {result['wall_seconds']:.3f}s", flush=True)
    report["wall_seconds"] = perf_counter() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
