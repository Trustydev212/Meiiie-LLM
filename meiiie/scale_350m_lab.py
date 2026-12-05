"""CPU experiments for DEEP-6. Run python -m meiiie.scale_350m_lab {blueprint,growth,selector}."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer

from meiiie.build_fact_bank_vn import CHECKPOINT, ROOT, TOKENIZER
from meiiie.compression_lab import profile_ops, prose_windows
from meiiie.config import MeiiieConfig, get_preset
from meiiie.fact_edit_layer import sha256
from meiiie.model import MeiiieV2, expand_engram_state_dict


def growth_groups(cfg, depth):
    """Assign old layers first in each new group so the next group's first input stays intact."""
    if cfg.num_loops != 1 or depth <= cfg.n_layers:
        raise ValueError("Growth requires a deeper, single-pass stack")
    width = cfg.attnres_block_size
    if not cfg.use_attnres:
        return width, list(range(cfg.n_layers)) + [None] * (depth - cfg.n_layers)
    groups = math.ceil(cfg.n_layers / width)
    new_width = max(width, math.ceil(depth / groups))
    layout = []
    for start in range(0, cfg.n_layers, width):
        old = list(range(start, min(start + width, cfg.n_layers)))
        capacity = min(new_width, depth - len(layout))
        if capacity < len(old):
            raise ValueError("Target depth cannot preserve these uniform AttnRes groups")
        layout.extend(old + [None] * (capacity - len(old)))
    return new_width, layout


@torch.no_grad()
def grow_depth_preserving(src_model, target_n_layers, *, engram_buckets=None):
    cfg = src_model.cfg
    width, layout = growth_groups(cfg, target_n_layers)
    buckets = cfg.engram_buckets if engram_buckets is None else engram_buckets
    state = src_model.state_dict()
    if buckets != cfg.engram_buckets:
        state = expand_engram_state_dict(state, cfg.engram_buckets, buckets)
    grown = MeiiieV2(replace(cfg, n_layers=target_n_layers, attnres_block_size=width,
                             engram_buckets=buckets)).to(src_model.embed.weight)
    for name, module in grown.named_children():
        if name != "layers":
            prefix = name + "."
            module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    for layer, old in zip(grown.layers, layout):
        if old is not None:
            layer.load_state_dict(src_model.layers[old].state_dict())
            continue
        layer.attn.o_proj.weight.zero_()
        layer.mlp.down_proj.weight.zero_()
        # Canon's residual taps/bias and both AttnRes queries are zero at construction.
    grown.checkpoint_blocks = src_model.checkpoint_blocks
    return grown.train(src_model.training)


SHAPES = (
    (24, 1024, 16, 4, 3328, 65536, 4),
    (32, 896, 14, 2, 2944, 65536, 4),
    (36, 768, 12, 4, 2176, 16384, 6),
    (48, 768, 12, 4, 2176, 65536, 8),
)


def blueprint(shapes=SHAPES):
    from research.opt1_memory import estimate

    rows = []
    for depth, width, q, kv, ff, buckets, group in shapes:
        cfg = get_preset("meiiie-160m", d_model=width, n_layers=depth, n_heads=q,
                         n_kv_heads=kv, ffn_hidden=ff, engram_buckets=buckets, attnres_block_size=group)
        with torch.device("meta"):
            model = MeiiieV2(cfg)
        # MAC = 2 FLOPs. Count all dense projections (tied head once) plus causal QK and AV.
        dense = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
        context = 1024
        rows.append(dict(config=cfg.to_dict(), params=model.count_parameters(), dense_weights=dense,
                         kv_bytes_seq2048=2 * 2 * depth * 2048 * kv * cfg.head_dim,
                         forward_flops_per_token=2*dense + 2*(context+1)*depth*width,
                         vram=estimate(64, True, cfg)))
    return rows


def growth():
    from meiiie.chat_studio import _load_model

    torch.manual_seed(61)
    src, step = _load_model(CHECKPOINT, torch.device("cpu"))
    tok = Tokenizer.from_file(str(TOKENIZER))
    windows = prose_windows("eval", 24, 33, 610, tok)
    with torch.no_grad():
        references = [src(w[None, :-1], targets=w[None, 1:]) for w in windows]
    result = dict(step=step, checkpoint_sha256=sha256(CHECKPOINT), src_params=src.count_parameters(),
                  source_ce=statistics.mean(r["ce_loss"].item() for r in references),
                  source_loss=statistics.mean(r["loss"].item() for r in references),
                  samples=[dict(context=tok.decode(w[:-1].tolist()), target=tok.decode([w[-1].item()]),
                                greedy=tok.decode([r["logits"][0, -1].argmax().item()]))
                           for w, r in zip(windows, references)], variants=[])
    for depth, buckets in ((36, 16384), (24, 65536), (48, 65536)):
        grown = grow_depth_preserving(src, depth, engram_buckets=buckets)
        maximum = 0.
        ce, total, loss_deltas = [], [], []
        with torch.no_grad():
            for w, ref in zip(windows, references):
                out = grown(w[None, :-1], targets=w[None, 1:])
                delta = (out["logits"] - ref["logits"]).abs().max().item()
                assert math.isfinite(delta) and delta < 1e-5
                maximum = max(maximum, delta)
                assert torch.equal(out["loss"], ref["loss"]) and torch.equal(out["ce_loss"], ref["ce_loss"])
                loss_deltas.append(abs(out["loss"].item() - ref["loss"].item()))
                ce.append(out["ce_loss"].item())
                total.append(out["loss"].item())
        grown.train()
        grown.checkpoint_blocks = True
        loss = grown(windows[:1, :-1], targets=windows[:1, 1:], return_logits=False)["loss"]
        loss.backward()
        gradients = {}
        for index, old in enumerate(growth_groups(src.cfg, depth)[1]):
            if old is None:
                layer = grown.layers[index]
                norms = [p.grad.norm().item() for p in (layer.attn.o_proj.weight, layer.mlp.down_proj.weight)]
                assert all(math.isfinite(v) and v > 0 for v in norms)
                gradients[index] = norms
        result["variants"].append(dict(depth=depth, params=grown.count_parameters(), max_logit_delta=maximum,
                                       mean_ce=statistics.mean(ce), mean_loss=statistics.mean(total),
                                       max_loss_delta=max(loss_deltas), first_step_projection_grad_norms=gradients))
        del layer, grown, loss
    return result


class ActGRASelector:
    """Select equal-size microbatches by detached loss, then normalize by the selected count."""

    def __init__(self, fraction=0.5):
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        self.fraction = fraction

    def select(self, losses):
        scores = torch.stack([loss.detach() for loss in losses])
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite selection score")
        keep = math.ceil(len(losses) * self.fraction)
        return scores.argsort(descending=True, stable=True)[:keep].tolist()


def synthetic_rows(count, seed, held_out):
    """Uniform input symbols paired with a deterministic substitution. Split whole rows by hash."""
    rng = np.random.default_rng(seed)
    rows = []
    seen = set()
    while len(rows) < count:
        symbols = rng.integers(4, 64, 12, dtype=np.uint8)
        key = symbols.tobytes()
        if (hashlib.sha256(key).digest()[0] < 32) != held_out or key in seen:
            continue
        seen.add(key)
        rows.append(np.stack((symbols, 4 + ((symbols.astype(int) - 4) * 7 + 11) % 60), axis=1).flatten())
    return torch.tensor(np.stack(rows), dtype=torch.long)


def substitution_loss(model, rows):
    labels = rows[:, 1:].clone()
    labels[:, 1::2] = -100  # Score only the answer to each input symbol.
    return model(rows[:, :-1], targets=labels, return_logits=False)["ce_loss"]


def selector_trial(arm, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = MeiiieConfig(vocab_size=64, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2,
                          ffn_hidden=96, max_seq_len=24, engram_buckets=128, engram_dim=16)
    model = MeiiieV2(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    train = synthetic_rows(60 * 8, seed, False).reshape(60, 4, 2, 24)
    evaluation = synthetic_rows(32, 6100, True)
    selector = ActGRASelector()
    rng = torch.Generator().manual_seed(seed + 1)
    work = {}
    if arm == "full_matched":
        from torch.utils.flop_counter import FlopCounterMode

        # Observe actual registered matmul / conv FLOPs before choosing the accumulation schedule.
        with FlopCounterMode(display=False) as counter:
            diagnostic = substitution_loss(model, train[0, 0])
            forward = counter.get_total_flops()
            diagnostic.backward()
            pair = counter.get_total_flops()
        work = dict(forward=forward, backward=pair-forward)
        del diagnostic

    def update(chunks):
        optimizer.zero_grad(set_to_none=True)
        if arm in ("full", "full_matched"):
            for rows in chunks:
                (substitution_loss(model, rows) / len(chunks)).backward()
            n = len(chunks)
        else:
            losses = [substitution_loss(model, rows) for rows in chunks]
            selected = (selector.select(losses) if arm == "top" else
                        torch.randperm(len(losses), generator=rng)[:len(losses)//2].tolist())
            n = len(selected)
            retained = [losses[i] for i in selected]
            del losses
            for loss in retained:
                (loss / n).backward()
        optimizer.step()
        return n

    with torch.no_grad():
        initial = substitution_loss(model, evaluation).item()
    # Warm kernels before timing, without updating the common initialization.
    substitution_loss(model, train[0, 0]).backward()
    seconds, ce = [], [initial]
    backwards = 0
    for step, chunks in enumerate(train):
        if work:
            # Maximum number of complete forward/backward pairs affordable at this update.
            budget = 4 * work["forward"] + 2 * work["backward"]
            pair = work["forward"] + work["backward"]
            n = (step + 1) * budget // pair - step * budget // pair
            chunks = chunks[:n]
        start = perf_counter()
        backwards += update(chunks)
        seconds.append(perf_counter() - start)
        with torch.no_grad():
            ce.append(substitution_loss(model, evaluation).item())
    if not all(map(math.isfinite, ce)) or ce[-1] >= initial:
        raise ValueError("Synthetic task failed to learn")
    if sys.platform == "win32":
        import psutil
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    result = dict(arm=arm, seed=seed, params=model.count_parameters()["total"], seconds=seconds,
                  eval_ce=ce, microbatch_forwards=backwards if work else 4*len(train), microbatch_backwards=backwards,
                  counted_flops_per_microbatch=work,
                  process_peak_rss_bytes=peak, eval_example=evaluation[0].tolist())
    if seed == 61:
        result["profile_pct"] = profile_ops(lambda: update(train[-1]))
    return result


def selector_benchmark():
    results = []
    for seed in range(61, 66):
        order = ("full", "top", "uniform", "full_matched")
        if seed % 2 == 0:
            order = reversed(order)
        for arm in order:
            # A fresh process gives each arm an independent OS high-water mark.
            cmd = [sys.executable, "-m", "meiiie.scale_350m_lab", "trial", "--arm", arm, "--seed", str(seed)]
            trial = json.loads(subprocess.check_output(cmd, cwd=ROOT, text=True, encoding="utf8"))
            results.append(trial)
            print(seed, arm, sum(trial["seconds"]), trial["eval_ce"][-1], flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("blueprint", "growth", "selector", "trial"))
    parser.add_argument("--arm", choices=("full", "top", "uniform", "full_matched"), default="full")
    parser.add_argument("--seed", type=int, default=61)
    args = parser.parse_args()
    if args.mode == "trial":
        print(json.dumps(selector_trial(args.arm, args.seed), allow_nan=False))
    else:
        torch.set_num_threads(2)
        result = {"blueprint": blueprint, "growth": growth, "selector": selector_benchmark}[args.mode]()
        path = ROOT / f"runs/deep6_{args.mode}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
        print(path, flush=True)
