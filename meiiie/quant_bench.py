"""Measure the real SFT checkpoint on CPU. No training data or GPU is required."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import platform
import random
import subprocess
import sys
import zlib
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer

from meiiie.chat_format import format_messages_prompt
from meiiie.config import MeiiieConfig
from meiiie.eval_suite_v2 import DEFAULT_TOKENIZER, FILES, load_rows
from meiiie.model import MeiiieV2, build_rope_cache

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/meiiie_160m_v2_a100"
CHECKPOINT = RUN / "meiiie_sft_v5.pt"
CORPUS = ROOT / "runs/midtrain_pilot_v1/midtrain_eval.bin"
DIALOGUE = ROOT / "assets/astra_curriculum/eval_vn_natural_dialogue_v1.jsonl"
LAB = RUN / "quant_lab"
THREADS = (1, 2, 4, 6, 8, 12, 16)


def host_info():
    name = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return dict(cpu=name, platform=platform.platform(), isa=torch.backends.cpu.get_cpu_capability(),
                physical_cores=psutil.cpu_count(logical=False), logical_cpus=psutil.cpu_count())


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def examples():
    rng = random.Random(2609)
    held = rng.sample(load_rows("heldout"), 5)
    dialogue = rng.sample([json.loads(line) for line in DIALOGUE.read_text(encoding="utf8").splitlines()], 5)
    items = []
    for a, b in zip(held, dialogue):
        items.append((a["id"], [{"role": "user", "content": a["prompt"]}]))
        items.append((b["family_id"], b["messages"][:-1]))
    return items


def prompt_ids(tok, messages):
    return torch.tensor([tok.encode(format_messages_prompt(messages), add_special_tokens=False).ids])


def load_fp32():
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    model = MeiiieV2(MeiiieConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.eval()


@torch.inference_mode()
def timed_decode(model, ids, steps=48):
    start = perf_counter()
    logits, cache = model.forward_step(ids, respect_doc_boundaries=False, last_token_only=True)
    token = logits[:, -1].argmax(-1, keepdim=True)
    prefilled = perf_counter()
    generated = []
    for _ in range(steps):
        logits, cache = model.forward_step(token, cache, respect_doc_boundaries=False, last_token_only=True)
        token = logits[:, -1].argmax(-1, keepdim=True)
        generated.append(token)
    end = perf_counter()
    assert cache.layers[0].key.size(2) == ids.size(1) + steps
    assert torch.isfinite(logits).all()
    return dict(prompt_tokens=ids.numel(), steps=steps, prefill_s=prefilled-start,
                decode_s=end-prefilled, ids=torch.cat(generated, dim=1)[0].tolist())


def sweep():
    torch.set_num_threads(4)
    model = load_fp32()
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER))
    prompts = [prompt_ids(tok, history) for _, history in examples()[:5]]
    samples = []
    rng = random.Random(2609)
    for i, ids in enumerate(prompts):
        order = list(THREADS)
        rng.shuffle(order)
        for threads in order:
            torch.set_num_threads(threads)
            timed_decode(model, ids, 2)
            sample = dict(threads=threads, prompt=i, **timed_decode(model, ids))
            samples.append(sample)
            save_json(LAB / "sweep.json", samples)
            print(f"sweep {i+1}/5 {threads} threads {48/sample['decode_s']:.2f} tok/s", flush=True)



KINDS = ("fp32", "bf16", "fp16", "dynamic", "int8", "int4-linear", "int4-embed", "int4",
         "bf16-native", "int4-native", "fp32-exact", "int8-storage")
MARKER = "meiiie-cpu-v1"


def quantize_int8(weight):
    scale = weight.float().abs().amax(dim=1, keepdim=True) / 127
    safe = torch.where(scale == 0, 1, scale)
    return dict(q=(weight / safe).round().clamp(-127, 127).to(torch.int8), scale=safe)


def dequantize_int8(packed):
    return packed["q"].float() * packed["scale"]


def quantize_int4(weight):
    # Replicate the last value so padding cannot expand the range of the last group.
    rows, cols = weight.shape
    pad = -cols % 128
    padded = torch.cat((weight, weight[:, -1:].expand(-1, pad)), dim=1)
    groups = padded.float().reshape(rows, -1, 128)
    lo = groups.amin(-1, keepdim=True)
    step = (groups.amax(-1, keepdim=True) - lo) / 15
    q = ((groups - lo) / torch.where(step == 0, 1, step)).round().clamp(0, 15).byte()
    return dict(q=q[..., ::2] | (q[..., 1::2] << 4), scale=step.half(), offset=lo.half(), cols=cols)


def dequantize_int4(packed):
    q = packed["q"]
    codes = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2)
    w = codes.float() * packed["scale"].float() + packed["offset"].float()
    return w.flatten(1)[:, :packed["cols"]].contiguous()


def pack_fp32(weight):
    # Group bytes by significance before DEFLATE. Every FP32 bit is retained.
    if weight.dtype != torch.float32:
        raise ValueError("Exact FP32 storage requires FP32 source weights")
    planes = weight.contiguous().reshape(-1).view(torch.uint8).reshape(-1, 4).T.contiguous()
    raw = bytearray(zlib.compress(planes.numpy().tobytes(), 1))
    return dict(deflate=torch.frombuffer(raw, dtype=torch.uint8), shape=list(weight.shape))


def unpack_fp32(packed):
    data = bytearray(zlib.decompress(packed["deflate"].numpy()))
    planes = torch.frombuffer(data, dtype=torch.uint8).reshape(4, -1)
    return planes.T.contiguous().reshape(-1).view(torch.float32).reshape(packed["shape"])


class RowLinear(torch.nn.Module):
    """PyTorch CPU weight-only kernel, float activations and per-output scales."""
    def __init__(self, packed, bias):
        super().__init__()
        self.register_buffer("q", packed["q"])
        self.register_buffer("scale", packed["scale"].flatten())
        self.register_buffer("bias", bias)

    def forward(self, x):
        out = torch.ops.aten._weight_int8pack_mm(x.reshape(-1, x.size(-1)).contiguous(), self.q, self.scale)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*x.shape[:-1], self.q.size(0))

    @property
    def weight(self):
        # The optional training/statistics API reads .weight directly.
        return self.q.float() * self.scale[:, None]


class RowEmbedding(torch.nn.Module):
    def __init__(self, packed):
        super().__init__()
        self.register_buffer("q", packed["q"])
        self.register_buffer("scale", packed["scale"])

    def forward(self, ids):
        return self.q[ids].float() * self.scale[ids]

    @property
    def weight(self):
        return self.q.float() * self.scale


class GroupLinear(torch.nn.Module):
    """Convert portable nibbles to the CPU microkernel layout once during load."""
    def __init__(self, packed, bias):
        super().__init__()
        q = packed["q"]
        codes = torch.stack((q & 15, q >> 4), dim=-1).reshape(q.size(0), -1).int()
        self.cols = packed["cols"]
        self.rows = q.size(0)
        pad_rows = -self.rows % 32
        codes = torch.nn.functional.pad(codes, (0, 0, 0, pad_rows))
        self.register_buffer("packed", torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes, 1))
        scale = packed["scale"].squeeze(-1).float()
        center = packed["offset"].squeeze(-1).float() + 8 * scale
        params = torch.stack((scale, center), dim=-1).transpose(0, 1)
        self.register_buffer("params", torch.nn.functional.pad(params, (0, 0, 0, pad_rows)).contiguous())
        self.register_buffer("bias", bias)

    def forward(self, x):
        a = x.reshape(-1, self.cols).contiguous()
        if self.cols % 128:
            a = torch.nn.functional.pad(a, (0, -self.cols % 128))
        out = torch.ops.aten._weight_int4pack_mm_for_cpu(a, self.packed, 128, self.params)[:, :self.rows]
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*x.shape[:-1], self.rows)


def skeleton(config):
    cfg = MeiiieConfig(**config)
    with torch.device("meta"):
        model = MeiiieV2(cfg)
    model.rope_cos, model.rope_sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
    return model.eval()


def export_compact_checkpoint(model, path, kind, step=0):
    """Export a deployment copy. Source parameters and tied weights are preserved."""
    if kind not in KINDS or kind == "fp32":
        raise ValueError(f"Unsupported compact format {kind}")
    from torch import nn
    from torch.ao.quantization import quantize_dynamic

    payload = dict(compact=MARKER, kind=kind, step=step, config=asdict(model.cfg),
                   parameter_count=sum(p.numel() for p in model.parameters()))
    if kind == "dynamic":
        quant = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=False)
        payload["state"] = quant.state_dict()
    else:
        modules = dict(model.named_modules())
        state = {}
        for key, w in model.state_dict().items():
            if key == "lm_head.weight" and model.cfg.tie_embeddings:
                continue
            mod = modules[key.rsplit(".", 1)[0]]
            is_embed = isinstance(mod, nn.Embedding)
            is_linear = isinstance(mod, nn.Linear)
            if kind == "fp32-exact":
                w = pack_fp32(w)
            elif kind in {"bf16", "fp16", "bf16-native"}:
                w = w.to(torch.float16 if kind == "fp16" else torch.bfloat16)
            elif key.endswith(".weight") and (is_embed or is_linear):
                if kind in {"int8", "int8-storage"}:
                    w = quantize_int8(w)
                elif (kind in {"int4", "int4-native"} or (kind == "int4-embed" and is_embed)
                      or (kind == "int4-linear" and is_linear)):
                    w = quantize_int4(w)
            state[key] = w
        payload["state"] = state
    path = Path(path)
    if path.resolve() == CHECKPOINT.resolve():
        raise ValueError("Choose a different output from the source checkpoint")
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".pt") as f:
        temp = Path(f.name)
    try:
        torch.save(payload, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_compact_payload(payload):
    if payload["compact"] != MARKER or payload["kind"] not in KINDS[1:]:
        raise ValueError("Unknown Meiiie compact format")
    model = skeleton(payload["config"])
    state = payload["state"].copy()
    kind = payload["kind"]
    if kind == "dynamic":
        from torch.ao.nn.quantized.dynamic import Linear
        for name, mod in list(model.named_modules()):
            if isinstance(mod, torch.nn.Linear):
                model.set_submodule(name, Linear(mod.in_features, mod.out_features, mod.bias is not None))
        # Packed params use state_dict version metadata when loading.
        model.load_state_dict(payload["state"], assign=True)
    else:
        if model.cfg.tie_embeddings:
            state["lm_head.weight"] = state["embed.weight"]
        expanded = {}
        for key, w in list(state.items()):
            name = key.removesuffix(".weight")
            group_linear = (kind == "int4-native" and isinstance(w, dict)
                            and isinstance(model.get_submodule(name), torch.nn.Linear))
            if group_linear or (kind == "int8" and isinstance(w, dict)):
                if group_linear:
                    mod = GroupLinear(w, state.get(name + ".bias"))
                elif isinstance(model.get_submodule(name), torch.nn.Embedding):
                    mod = RowEmbedding(w)
                else:
                    mod = RowLinear(w, state.get(name + ".bias"))
                model.set_submodule(name, mod)
                del state[key]
                for buffer_name, buffer in mod.named_buffers():
                    state[name + "." + buffer_name] = buffer
            else:
                if id(w) not in expanded:
                    if kind == "fp32-exact":
                        expanded[id(w)] = unpack_fp32(w)
                    elif kind == "int8-storage" and isinstance(w, dict):
                        expanded[id(w)] = dequantize_int8(w)
                    elif isinstance(w, dict):
                        expanded[id(w)] = dequantize_int4(w)
                    else:
                        expanded[id(w)] = w if kind == "bf16-native" else w.float()
                state[key] = expanded[id(w)]
        model.load_state_dict(state, assign=True)
        if model.cfg.tie_embeddings and kind not in {"int8", "int4-native"}:
            model.lm_head.weight = model.embed.weight
        if kind == "bf16-native":
            model.bfloat16()
    model.deployment_parameters = payload["parameter_count"]
    return model.eval()


def load_compact_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return load_compact_payload(payload)


def load_fp32_payload(payload):
    model = skeleton(payload["config"])
    model.load_state_dict(payload["model"], assign=True)
    if model.cfg.tie_embeddings:
        model.lm_head.weight = model.embed.weight
    return model


def load_serving(path, kind):
    if kind != "fp32":
        return load_compact_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return load_fp32_payload(payload)


@torch.inference_mode()
def perplexity(model, packed):
    corpus = np.memmap(CORPUS, dtype="<u2", mode="r")
    losses = []
    for offset in np.linspace(0, len(corpus)-129, 64, dtype=int):
        ids = torch.from_numpy(corpus[offset:offset+129].astype("int64")).unsqueeze(0)
        if packed:
            # Use the deployed output projection. A direct .weight read bypasses its kernel.
            logits = model(ids[:, :-1])["logits"]
            nll = logits.logsumexp(-1) - logits.gather(-1, ids[:, 1:, None]).squeeze(-1)
        else:
            nll = -model(ids[:, :-1], targets=ids[:, 1:], return_token_logp=True)["token_logp"]
        losses.append(nll.double())
    return math.exp(torch.cat(losses).mean().item())


def peak_rss():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


class PrefixCache:
    """One previous single-user chat prompt, scoped to its model and exact token IDs."""
    def __init__(self):
        self.model = self.ids = self.prefill = None

    @torch.inference_mode()
    def prepare(self, model, ids):
        length = self.ids.size(1) if self.model is model else 0
        if length and ids.size(1) >= length and torch.equal(ids[:, :length], self.ids):
            if ids.size(1) == length:
                return self.prefill
            chunk, past = ids[:, length:], self.prefill[1]
        else:
            chunk, past = ids, None
        self.prefill = model.forward_step(chunk, past, respect_doc_boundaries=False, last_token_only=True)
        self.model, self.ids = model, ids.clone()
        return self.prefill


@torch.inference_mode()
def prefix_trial(model, tok, prompts):
    # A previous real exchange is common to five alternative next requests.
    past = json.loads(DIALOGUE.read_text(encoding="utf8").splitlines()[0])["messages"][:2]
    ids = [prompt_ids(tok, past + history) for _, history in prompts[:5]]
    length = 0
    for values in zip(*(x[0].tolist() for x in ids)):
        if len(set(values)) != 1:
            break
        length += 1
    length = min(length, min(x.size(1) for x in ids)-1)
    def prefill(x, cache=None):
        return model.forward_step(x, cache, respect_doc_boundaries=False, last_token_only=True)
    start = perf_counter()
    _, cache = prefill(ids[0][:, :length])
    build = perf_counter()-start
    rows = []
    for i, x in enumerate(ids):
        scores, times = {}, {}
        for hit in ([False, True] if i % 2 == 0 else [True, False]):
            start = perf_counter()
            scores[hit], _ = prefill(x[:, length:], cache) if hit else prefill(x)
            times[hit] = perf_counter()-start
        rows.append(dict(full_ms=times[False]*1000, hit_ms=times[True]*1000, tokens=x.numel(),
                         max_logit_delta=(scores[True]-scores[False]).abs().max().item(),
                         same_argmax=scores[False].argmax().item() == scores[True].argmax().item()))
    return dict(tokens=length, build_ms=build*1000, rows=rows)


def quality_pass(base, candidate):
    return (candidate["ppl"] - base["ppl"] < 0.15 and
            all(abs(candidate[key]-base[key]) <= 1 for key in ("standard", "pmi")))


def compact_winner(results):
    # Both INT8 runtimes store the same codes. Choose their measured kernel before
    # comparing the two shipping precisions on file size.
    passed = [k for k in ("int8", "int8-storage") if quality_pass(results["fp32"], results[k])]
    candidates = []
    if passed:
        candidates.append(max(passed, key=lambda k: median(r["steps"]/r["decode_s"]
                                                           for r in results[k]["timings"])))
    if quality_pass(results["fp32"], results["bf16"]):
        candidates.append("bf16")
    return min(candidates, key=lambda k: results[k]["bytes"], default=None)


@torch.inference_mode()
def profile_output_head():
    model = load_serving(CHECKPOINT, "fp32")
    hidden = []
    hook = model.lm_head.register_forward_pre_hook(lambda mod, args: hidden.append(args[0]))
    corpus = np.memmap(CORPUS, mode="r", dtype="<u2")
    model(torch.from_numpy(corpus[:128].astype("int64"))[None], return_logits=True)
    hook.remove()
    packed = quantize_int8(model.lm_head.weight)
    native = RowLinear(packed, None)
    dense = dequantize_int8(packed)
    samples = []
    for rows in (1, 32, 128):
        x = hidden[0][0, :rows]
        for trial in range(6):
            for kernel in (("native", "unpacked") if trial % 2 == 0 else ("unpacked", "native")):
                start = perf_counter()
                out = native(x) if kernel == "native" else torch.nn.functional.linear(x, dense)
                elapsed = perf_counter() - start
                if trial:
                    samples.append(dict(rows=rows, mode=kernel, ms=elapsed*1000))
                assert out.shape == (rows, model.cfg.vocab_size)
    save_json(LAB / "head_kernel.json", dict(shape=list(dense.shape), threads=torch.get_num_threads(),
                                             samples=samples))


@torch.inference_mode()
def measure(path, kind, threads):
    from meiiie.chat_format import get_stop_token_ids, decode_assistant_reply
    from meiiie.forensic_audit import diagnostic
    torch.set_num_threads(threads)
    model = load_serving(path, kind)
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER))
    items = examples()
    timings = []
    for label, messages in items[:5]:
        ids = prompt_ids(tok, messages)
        timed_decode(model, ids, 2)
        timings.append(dict(label=label, **timed_decode(model, ids)))
    result = dict(kind=kind, threads=threads, bytes=path.stat().st_size, timings=timings,
                  peak_serving_bytes=peak_rss(), rss_warm_bytes=psutil.Process().memory_info().rss)
    print(kind, "decode tok/s", median(r["steps"]/r["decode_s"] for r in timings), flush=True)
    result["prefix"] = prefix_trial(model, tok, items)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        timed_decode(model, ids, 3)
    hot = sorted(prof.key_averages(), key=lambda event: -event.self_cpu_time_total)
    total = sum(event.self_cpu_time_total for event in hot)
    result["profile"] = {e.key: e.self_cpu_time_total/total for e in hot[:5]}
    del prof, hot
    print(kind, "serving measurements complete", flush=True)
    # DEEP-1 was run with four intra-op threads.
    torch.set_num_threads(4)
    # The exact FP32 restoration is also a control for the packed-head scoring route.
    result["ppl"] = perplexity(model, kind in {"dynamic", "int8", "int4-native", "fp32-exact"})
    print(kind, "PPL", result["ppl"], flush=True)
    rows = load_rows("vivid")
    if len(rows) != 200:
        raise ValueError("Expected exactly 200 VIVID questions")
    scored = diagnostic(model, tok, rows, calibrate=True)
    for key, method in (("standard", "byte"), ("pmi", "pmi")):
        result[key] = scored["summary"][method]["correct"]
    result["vivid"] = scored["rows"]
    torch.set_num_threads(threads)
    replies = []
    for label, messages in items:
        ids = prompt_ids(tok, messages)
        output = model.generate(ids, max_new_tokens=48, temperature=0, repetition_penalty=1.15,
                                stop_token_ids=get_stop_token_ids(tok))
        new = output[0, ids.size(1):].tolist()
        replies.append(dict(label=label, messages=messages, ids=new, text=decode_assistant_reply(tok, new)))
    result.update(replies=replies, peak_worker_bytes=peak_rss())
    save_json(LAB / f"{kind}.json", result)
    print(kind, result["standard"], result["pmi"], flush=True)

def child(*args):
    subprocess.run([sys.executable, "-u", "-m", "meiiie.quant_bench", *map(str, args)], check=True)


@torch.inference_mode()
def verify_deployment():
    """Replay both final files through Studio, alternating order for each real conversation."""
    from meiiie.chat_studio import StudioRuntime, _load_model
    from meiiie.eval_suite_v2 import file_hash
    manifest = json.loads((LAB / "manifest.json").read_bytes())
    if not manifest.get("export"):
        raise ValueError("No gated compact export in the latest run. Run with --export-compact first.")
    winner = manifest["winner"]
    path = RUN / manifest["export"]
    if file_hash(path) != manifest["export_sha256"]:
        raise ValueError("Export digest changed")
    torch.set_num_threads(manifest["threads"])
    rt = StudioRuntime(CHECKPOINT, DEFAULT_TOKENIZER, FILES["heldout"], checkpoint_b_path=path,
                       device=torch.device("cpu"))
    models = {"fp32": rt.model, winner: rt.model_b}
    if manifest.get("fp16_export"):
        fp16_path = RUN / manifest["fp16_export"]
        if file_hash(fp16_path) != manifest["fp16_sha256"]:
            raise ValueError("FP16 export digest changed")
        models["fp16"], _ = _load_model(fp16_path, rt.device)
    expected = {k: json.loads((LAB / f"{k}.json").read_bytes())["replies"] for k in models}
    rows = []
    for i, (label, messages) in enumerate(examples()):
        prompt = rt.format_prompt("", "chat", messages, 48)
        for k in (list(models) if i % 2 == 0 else reversed(models)):
            model = models[k]
            if i == 0:
                rt._run_model(model, prompt, 0.0, 8)
            reply, tokens, seconds, _ = rt._run_model(model, prompt, 0.0, 48)
            previous = expected[k][i]
            if reply != previous["text"] or tokens != len(previous["ids"]):
                raise ValueError(f"{k} Studio replay differs on {label}")
            rows.append(dict(kind=k, example=i, tokens=tokens, seconds=seconds))
    # Exercise a real cold turn and an extension through Studio's opt-in cache.
    history = next(m for _, m in examples() if len(m) >= 3)
    rt.prefix_cache = PrefixCache()
    for messages in (history[:1], history):
        prompt = rt.format_prompt("", "chat", messages, 48)
        text, n, _, _ = rt._run_model(rt.model_b, prompt, 0., 48)
    reference = next(r for r in expected[winner] if r["messages"] == history)
    save_json(LAB / "studio.json", dict(rows=rows, sha256=manifest["export_sha256"],
              continued_reply=text, continued_tokens=n, matches_cold=text == reference["text"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-compact", action="store_true", help="Keep the smallest eligible INT8/BF16 deployment")
    parser.add_argument("--keep-fp16", action="store_true", help="Also keep FP16 if it passes the quality gate")
    parser.add_argument("--export-exact", action="store_true", help="Export and verify bit-preserving FP32 compression")
    parser.add_argument("--use-sweep", action="store_true", help="Reuse the completed thread sweep in quant_lab")
    parser.add_argument("--verify-deployment", action="store_true", help="Replay the exported file through Studio")
    parser.add_argument("--profile-head", action="store_true", help="Time packed and unpacked INT8 output projection")
    parser.add_argument("--worker", choices=("export", "measure"), help=argparse.SUPPRESS)
    parser.add_argument("--kind", choices=KINDS, help=argparse.SUPPRESS)
    parser.add_argument("--path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, default=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    torch.set_num_threads(args.threads)
    LAB.mkdir(exist_ok=True)
    if args.profile_head:
        profile_output_head()
        return
    if args.export_exact:
        path = RUN / "meiiie_sft_v5_compact_exact.pt"
        child("--worker", "export", "--kind", "fp32-exact", "--path", path)
        restored = load_compact_checkpoint(path)
        original = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)["model"]
        for name, tensor in restored.state_dict().items():
            if not torch.equal(original[name].view(torch.int32), tensor.view(torch.int32)):
                raise ValueError(f"Lossless round-trip mismatch: {name}")
        print("Verified every FP32 weight bit:", path, flush=True)
        return
    if args.verify_deployment:
        verify_deployment()
        return
    if args.worker == "export":
        ckpt = torch.load(CHECKPOINT, weights_only=True, map_location="cpu", mmap=True)
        model = load_fp32_payload(ckpt)
        export_compact_checkpoint(model, args.path, args.kind, ckpt["step"])
        return
    if args.worker == "measure":
        measure(args.path, args.kind, args.threads)
        return

    from meiiie.eval_suite_v2 import file_hash
    inputs = [CHECKPOINT, DEFAULT_TOKENIZER, CORPUS, FILES["vivid"], FILES["heldout"], DIALOGUE]
    source = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in inputs}
    if args.use_sweep:
        previous = json.loads((LAB / "manifest.json").read_bytes())
        if previous["sha256"] != source or previous["torch"] != str(torch.__version__):
            raise ValueError("Input or PyTorch version changed. Run a new sweep.")
    else:
        sweep()
    samples = json.loads((LAB / "sweep.json").read_bytes())
    if sorted((s["threads"], s["prompt"]) for s in samples) != sorted((t, i) for t in THREADS for i in range(5)):
        raise ValueError("Incomplete sweep")
    best = max(THREADS, key=lambda t: median(s["steps"]/s["decode_s"] for s in samples if s["threads"] == t))
    print("Fastest observed FP32 median:", best, "threads", flush=True)
    manifest = dict(sha256=source, torch=str(torch.__version__), engine=torch.backends.quantized.engine,
                    **host_info(), threads=best, interop=1, winner=None)
    save_json(LAB / "manifest.json", manifest)
    with TemporaryDirectory(dir=LAB) as tmp:
        for kind in KINDS:
            path = CHECKPOINT if kind == "fp32" else Path(tmp) / f"{kind}.pt"
            if kind != "fp32":
                child("--worker", "export", "--kind", kind, "--path", path)
            child("--worker", "measure", "--kind", kind, "--path", path, "--threads", best)
        results = {k: json.loads((LAB / f"{k}.json").read_bytes()) for k in KINDS}
        winner = compact_winner(results)
        if winner:
            manifest["winner"] = winner
            if args.export_compact:
                dest = RUN / f"meiiie_sft_v5_compact_{winner.removesuffix('-storage')}.pt"
                src = Path(tmp) / f"{winner}.pt"
                manifest["export_sha256"] = file_hash(src)
                src.replace(dest)
                manifest["export"] = dest.name
        if args.keep_fp16 and quality_pass(results["fp32"], results["fp16"]):
            dest = RUN / "meiiie_sft_v5_compact_fp16.pt"
            src = Path(tmp) / "fp16.pt"
            manifest.update(fp16_export=dest.name, fp16_sha256=file_hash(src))
            src.replace(dest)
        save_json(LAB / "manifest.json", manifest)


if __name__ == "__main__":
    main()
