"""CPU-only experiments for the OPT-3 report. Run from the repository root."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from meiiie.chat_format import format_messages_prompt, get_stop_token_ids
from meiiie.config import MeiiieConfig
from meiiie.eval_vn import evaluate_bpc
from meiiie.model import MeiiieV2, expand_engram_state_dict
from meiiie.verifiers_vn import best_of_n_rerank, verify_format_constraint


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/meiiie_160m_v2_a100/best_base.pt"
PACK = ROOT / "runs/midtrain_pilot_v1"
TOKENIZER = ROOT / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"


def prose_windows(split, count, length, seed, tok):
    """Unbiased random offsets conditional on contiguous, decodable prose tokens."""
    ids = np.memmap(PACK / f"midtrain_{split}.bin", dtype="<u2", mode="r")
    rng = np.random.default_rng(seed)
    rows, occupied = [], set()
    for _ in range(100 * count):
        start = int(rng.integers(len(ids) - length + 1))
        row = ids[start:start + length]
        if np.any(row < 14) or not occupied.isdisjoint(range(start, start + length)):
            continue
        if "\ufffd" in tok.decode(row.tolist()) or "\ufffd" in tok.decode(row[1:].tolist()):
            continue
        occupied.update(range(start, start + length))
        rows.append(row)
        if len(rows) == count:
            return torch.from_numpy(np.stack(rows).astype(np.int64))
    raise ValueError(f"Only {len(rows)} nonoverlapping prose windows found in {split}")


def load_checkpoint():
    return torch.load(BASE, map_location="cpu", weights_only=True, mmap=True)


def profile_ops(operation):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        operation()
    events = profile.key_averages()
    total = sum(e.self_cpu_time_total for e in events)
    return {e.key: round(100 * e.self_cpu_time_total / total, 2)
            for e in sorted(events, key=lambda e: -e.self_cpu_time_total)[:6]}


def bigram_occupancy(ids, vocab_size, sizes):
    """Count ordinary adjacent token pairs and distinct hash rows on one packed split."""
    ids = np.asarray(ids, dtype=np.int64)
    a, b = ids[:-1], ids[1:]
    valid = (a >= 14) & (b >= 14)
    pairs = np.unique(a[valid] * vocab_size + b[valid])
    a, b = np.divmod(pairs, vocab_size)
    hashed = (a * 1000003) ^ (b * 9176)
    occupied = {size: np.unique(hashed % size).size for size in sizes}
    return dict(bigrams=int(valid.sum()), distinct_bigrams=pairs.size, occupied=occupied)


@torch.inference_mode()
def engram():
    ckpt = load_checkpoint()
    cfg = MeiiieConfig(**ckpt["config"])
    model = MeiiieV2(cfg).eval()
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer.from_file(str(TOKENIZER))
    windows = prose_windows("eval", 9, 64, 310, tok)
    tables, results = {}, {}
    for size in (16384, 32768, 65536):
        state = ckpt["model"]
        if size != cfg.engram_buckets:
            state = expand_engram_state_dict(state, cfg.engram_buckets, size)
        tables[size] = nn.Embedding.from_pretrained(state["engram.table.weight"], freeze=False)

    def select(size):
        model.cfg = replace(cfg, engram_buckets=size)
        model.engram.buckets = size
        model.engram.table = tables[size]

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "weights.pt"
        for size in tables:
            select(size)
            torch.save(dict(model=model.state_dict(), config=model.cfg.to_dict()), path)
            results[size] = dict(parameters=model.count_parameters(), file_bytes=path.stat().st_size,
                                 ms=[], max_abs_diff=0.)
            model(windows[:1])

    select(cfg.engram_buckets)
    reference = [model(row[None])["logits"] for row in windows]
    for i, row in enumerate(windows):
        order = list(tables)
        for size in order[i % 3:] + order[:i % 3]:
            select(size)
            start = perf_counter()
            logits = model(row[None])["logits"]
            results[size]["ms"].append((perf_counter() - start) * 1000)
            diff = (logits - reference[i]).abs().max().item()
            if not np.isfinite(diff):
                raise ValueError("nonfinite logit comparison")
            results[size]["max_abs_diff"] = max(results[size]["max_abs_diff"], diff)
    select(cfg.engram_buckets)
    top = reference[0][0, -1].argmax().item()
    ids = np.memmap(PACK / "midtrain_eval.bin", dtype="<u2", mode="r")
    return dict(results=results, source_bytes=BASE.stat().st_size, step=ckpt["step"],
                **bigram_occupancy(ids, cfg.vocab_size, (*tables, 131072)),
                example=tok.decode(windows[0].tolist()), next_token=tok.decode([top]),
                profile_pct=profile_ops(lambda: model(windows[:1])))


def lookahead_views(rows):
    """x, next-token target and two-ahead target with the same number of positions."""
    return rows[:, :-2], rows[:, 1:-1].contiguous(), rows[:, 2:].contiguous()


def auxiliary_ce(hidden, target, adapter, output_weight):
    logits = F.linear(adapter(hidden), output_weight)
    return F.cross_entropy(logits.flatten(0, 1), target.flatten())


def prose_step(arm, x, y, z):
    model, adapter, _, hidden, opt = arm
    opt.zero_grad(set_to_none=True)
    loss = model(x, targets=y, return_logits=False)["loss"]
    if adapter is not None:
        loss = loss + 0.2 * auxiliary_ce(hidden.pop(), z, adapter, model.embed.weight)
    loss.backward()
    opt.step()
    return loss.item()


def mtp():
    cfg = replace(MeiiieConfig(**load_checkpoint()["config"]), n_layers=6, d_model=256,
                  n_heads=4, n_kv_heads=2, ffn_hidden=704, engram_dim=32,
                  engram_buckets=1024, max_seq_len=32)
    tok = Tokenizer.from_file(str(TOKENIZER))
    eval_rows = prose_windows("eval", 96, 33, 600, tok)
    batches = [(a[:, :-1], a[:, 1:].contiguous()) for a in eval_rows.split(2)]
    texts = [tok.decode(r[1:].tolist()) for r in eval_rows]
    chars = sum(map(len, texts))
    byte_count = sum(len(s.encode()) for s in texts)
    results = []
    for seed in (41, 42):
        train = prose_windows("train", 240, 34, seed, tok).reshape(120, 2, 34)
        arms = {}
        for enabled in (False, True):
            torch.manual_seed(seed)
            model = MeiiieV2(cfg)
            hidden = []
            adapter = nn.Linear(cfg.d_model, cfg.d_model, bias=False) if enabled else None
            hook = None
            params = list(model.parameters())
            if enabled:
                hook = model.final_norm.register_forward_hook(
                    lambda module, inputs, output, slot=hidden: slot.append(output))
                params.extend(adapter.parameters())
            arms[enabled] = (model, adapter, hook, hidden, torch.optim.AdamW(params, lr=0.0006))
        timings, losses = defaultdict(list), defaultdict(list)
        for step, rows in enumerate(train):
            x, y, z = lookahead_views(rows)
            for enabled in ((False, True) if (step + seed) % 2 else (True, False)):
                start = perf_counter()
                losses[enabled].append(prose_step(arms[enabled], x, y, z))
                timings[enabled].append(perf_counter() - start)
        for enabled, (model, adapter, hook, hidden, opt) in arms.items():
            if not np.isfinite(losses[enabled]).all():
                raise ValueError("nonfinite training loss")
            if hook:
                hook.remove()
            metrics = evaluate_bpc(model, batches, chars, byte_count, torch.device("cpu"))
            results.append(dict(seed=seed, mtp=enabled, params=sum(p.numel() for p in model.parameters())
                                + (adapter.weight.numel() if enabled else 0), **metrics,
                                train_s=sum(timings[enabled]), step_ms_quantiles=(
                                    1000 * np.quantile(timings[enabled], [.1, .5, .9])).tolist(),
                                first_loss=losses[enabled][0], last_loss=losses[enabled][-1]))
            if seed == 42:
                if enabled:
                    hook = model.final_norm.register_forward_hook(
                        lambda module, inputs, output: hidden.append(output))
                results[-1]["profile_pct"] = profile_ops(lambda: prose_step(arms[enabled], x, y, z))
                if hook:
                    hook.remove()
    return dict(results=results, eval_chars=chars, eval_bytes=byte_count, eval_example=texts[0],
                train_example=tok.decode(train[0, 0].tolist()))


# Invented station inventory. Each answer is one word in this diagnostic.
GOODS = "gạo muối vải ngô chè quế mía đậu sắn bông gừng nghệ cói tre nứa sáp đay hồi mây tiêu".split()
FORMS = (
    "Mặt hàng của trạm {} là",
    "Trạm {} giao hàng gì? Đó là",
    "Muốn nhận hàng từ trạm {}, hãy ghi lên phiếu chữ",
    "Còn chuyến hàng sắp tới của trạm {}? Họ vẫn giao",
)
QUESTION = "Trạm {} giao mặt hàng gì? Mặt hàng đó là"
ARMS = ("once", "repeat", "diverse")


def fact_records(arm, seed):
    """Swap station IDs between fixed slots. Every arm sees identical template counts."""
    if arm not in ARMS:
        raise ValueError(arm)
    rng = np.random.default_rng(seed)
    answers = list(rng.permutation(GOODS))
    filler_answers = list(rng.permutation(GOODS)) * 2
    records = []
    for i in range(20):
        records.append((i, 0))
        for form in range(1, 4):
            records.append((i if arm == "repeat" else i + 20, 0))
            records.append((i if arm == "diverse" else i + 40, form))
    for _ in range(960 - len(records)):
        records.append((int(rng.integers(20, 60)), int(rng.integers(4))))
    rng.shuffle(records)
    return records, answers + filler_answers


def fact_tokens(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def facts():
    results = []
    for seed in (41, 42, 43):
        for arm in ((*ARMS, "calibration") if seed == 41 else ARMS):
            records, answers = fact_records("diverse" if arm == "calibration" else arm, seed)
            if arm == "calibration":
                # Positive control only. Test probe sensitivity well above the low-exposure regime.
                records += [(i, f) for i in range(20) for f in range(4)] * 32
                np.random.default_rng(310).shuffle(records)
            texts = [FORMS[f].format(i + 10) + " " + answers[i] + "." for i, f in records]
            questions = [QUESTION.format(i + 10) for i in range(20)]
            # Identical vocabulary in all arms. Hold out the question wording for all stations.
            words = sorted(set(word for s in texts + questions for word in fact_tokens(s)))
            ids = {word: i + 4 for i, word in enumerate(words)}
            width = max(len(fact_tokens(s)) + 2 for s in texts)
            batch = torch.zeros(len(texts), width, dtype=torch.long)
            for j, text in enumerate(texts):
                row = [2] + [ids[w] for w in fact_tokens(text)] + [3]
                batch[j, :len(row)] = torch.tensor(row)
            torch.manual_seed(seed)
            cfg = MeiiieConfig(vocab_size=len(words) + 4, d_model=96, n_layers=2, n_heads=4,
                               n_kv_heads=2, ffn_hidden=256, engram_dim=16, engram_buckets=256,
                               max_seq_len=32)
            model = MeiiieV2(cfg)
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            losses = []
            start = perf_counter()
            for rows in batch.split(8):
                opt.zero_grad(set_to_none=True)
                target = rows[:, 1:].masked_fill(rows[:, 1:] == 0, -100)
                loss = model(rows[:, :-1], targets=target, return_logits=False)["loss"]
                loss.backward()
                opt.step()
                losses.append(loss.item())
            train_s = perf_counter() - start
            if not np.isfinite(losses).all():
                raise ValueError("nonfinite fact loss")
            model.eval()
            with torch.no_grad():
                scores = {}
                examples = []
                for label, prompts in (("heldout", questions),
                                       ("seen_form", [FORMS[0].format(i + 10) for i in range(20)]),
                                       ("filler_seen_form", [FORMS[0].format(i + 30) for i in range(40)])):
                    x = torch.tensor([[2] + [ids[w] for w in fact_tokens(s)] for s in prompts])
                    logits = model(x, last_token_only=True)["logits"][:, 0]
                    pred = logits.argmax(-1).tolist()
                    gold = answers[20:] if label == "filler_seen_form" else answers[:20]
                    expected = [ids[a] for a in gold]
                    scores[label] = sum(a == b for a, b in zip(pred, expected))
                    if label == "heldout":
                        vocab = ["<pad>", "<unk>", "<bos>", "<eos>"] + words
                        examples = [[p, vocab[k], a] for p, k, a in zip(prompts, pred, answers)]
            results.append(dict(seed=seed, arm=arm, **scores, train_s=train_s, examples=examples,
                                train_targets=int((batch[:, 1:] != 0).sum()), vocab=cfg.vocab_size,
                                params=model.count_parameters()["total"],
                                first_loss=losses[0], last_loss=losses[-1]))
    return dict(results=results)


@torch.inference_mode()
def rerank():
    """Serving check with ordinary cached sampling and a reference-free format verifier."""
    ckpt = torch.load(BASE.with_name("meiiie_sft_v5.pt"), map_location="cpu",
                      mmap=True, weights_only=True)
    model = MeiiieV2(MeiiieConfig(**ckpt["config"])).eval()
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer.from_file(str(TOKENIZER))
    prompt = "Có bốn rổ cam, mỗi rổ ba quả. Có tất cả bao nhiêu quả cam? Chỉ viết một số."
    chat = format_messages_prompt([dict(role="user", content=prompt)])
    x = torch.tensor([tok.encode(chat).ids])
    stops = get_stop_token_ids(tok)
    results = []
    for i in range(7):  # First pair warms both paths.
        for n in ((1, 4) if i % 2 else (4, 1)):
            start = perf_counter()
            out = model.generate_kv_batch(x, n, row_seeds=list(range(10 * i, 10 * i + n)),
                                          temperature=.8, top_p=.9, max_new_tokens=12,
                                          stop_token_ids=stops)
            replies = []
            lengths = []
            for row in out[:, x.size(1):].tolist():
                length = next((j for j, t in enumerate(row) if t in stops), len(row))
                replies.append(tok.decode(row[:length]))
                lengths.append(length)
            best = best_of_n_rerank(replies, lambda s: verify_format_constraint(prompt, s, "single_number"))
            if i:
                results.append(dict(seed=10*i, n=n, seconds=perf_counter()-start, replies=replies,
                                    content_tokens=lengths, selected=best))
    return dict(prompt=prompt, prompt_tokens=x.size(1), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    experiments = {"engram": engram, "mtp": mtp, "facts": facts, "rerank": rerank}
    parser.add_argument("experiment", choices=experiments)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    start = perf_counter()
    result = experiments[args.experiment]()
    print(json.dumps(dict(experiment=args.experiment, torch=str(torch.__version__),
                          threads=args.threads, wall_s=perf_counter() - start, **result), indent=2))


if __name__ == "__main__":
    main()
