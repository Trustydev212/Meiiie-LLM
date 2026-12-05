"""CPU deployment format, precision and incremental decoding checks."""
import pytest
import torch

from meiiie.chat_studio import _load_model
from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2
from meiiie.quant_bench import (
    KINDS, compact_winner, dequantize_int4, dequantize_int8, export_compact_checkpoint,
    load_compact_checkpoint, pack_fp32, quality_pass, quantize_int4, quantize_int8, unpack_fp32,
)


def test_row_int8_error_including_zero_row():
    w = torch.randn(7, 257, generator=torch.Generator().manual_seed(19))
    w[1].zero_()
    p = quantize_int8(w)
    assert p["q"].dtype == torch.int8 and p["scale"].shape == (7, 1)
    assert ((dequantize_int8(p) - w).abs() <= p["scale"]/2 + 1e-6).all()
    assert dequantize_int8(p)[1].count_nonzero() == 0


@pytest.mark.parametrize("cols", [1, 127, 128, 129, 257])
def test_group_int4_nibbles_and_error(cols):
    w = torch.randn(7, cols, generator=torch.Generator().manual_seed(17))
    w[0].fill_(0.25)
    p = quantize_int4(w)
    assert p["q"].shape == (7, (cols+127)//128, 64)
    assert p["q"].dtype == torch.uint8
    rebuilt = dequantize_int4(p)
    assert rebuilt.shape == w.shape and torch.equal(rebuilt[0], w[0])
    for offset in range(0, cols, 128):
        group = w[:, offset:offset+128]
        lo, hi = group.amin(1, keepdim=True), group.amax(1, keepdim=True)
        rounding = (hi-lo)/30
        fp16_error = (lo.abs()+hi-lo)*0.0005+1e-6
        assert ((rebuilt[:, offset:offset+128] - group).abs() <= rounding+fp16_error).all()
    ramp = torch.arange(16, dtype=torch.float32)[None]
    packed = quantize_int4(ramp)
    assert packed["q"][0, 0, :8].tolist() == list(range(0x10, 0xFF, 0x22))
    assert torch.equal(dequantize_int4(packed), ramp)


@pytest.mark.parametrize("kind", KINDS[1:])
@torch.inference_mode()
def test_export_reload_and_cache(tmp_path, kind):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(130)
        cfg = MeiiieConfig(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2,
                           n_layers=2, ffn_hidden=128, engram_buckets=128, engram_dim=32,
                           max_seq_len=32)
        original = MeiiieV2(cfg).eval()
        path = tmp_path / "deploy.pt"
        sample = torch.tensor([[11, 29, 3, 7, 16, 13]])
        before = original(sample)["logits"]
        export_compact_checkpoint(original, path, kind, step=17)
        model = load_compact_checkpoint(path)
        studio, step = _load_model(path, torch.device("cpu"))
        assert step == 17 and model.deployment_parameters == original.count_parameters()["total"]
        assert torch.equal(original(sample)["logits"], before)
        expected = model(sample)["logits"]
        assert torch.equal(expected, studio(sample)["logits"])
        assert torch.isfinite(expected).all()
        # Independent reconstruction of the saved embedding, including the tied head.
        source = original.embed.weight
        if kind in {"int4", "int4-embed", "int4-native"}:
            source = dequantize_int4(quantize_int4(source))
        elif kind in {"int8", "int8-storage"}:
            source = dequantize_int8(quantize_int8(source))
        elif kind in {"bf16", "fp16", "bf16-native"}:
            source = source.to(torch.float16 if kind == "fp16" else torch.bfloat16).float()
        assert torch.equal(model.embed(sample), source[sample])
        if kind not in {"dynamic", "int4-native"}:
            assert torch.equal(model.lm_head.weight, source)
        if kind == "int4-native":
            x = torch.randn(3, cfg.d_model)
            torch.testing.assert_close(model.lm_head(x), x @ source.T, atol=1e-5, rtol=1e-5)
        _, cache = model.forward_step(sample[:, :3])
        logits, _ = model.forward_step(sample[:, 3:], cache)
        tol = {"dynamic": .04, "bf16-native": .01}.get(kind, 2e-5)
        torch.testing.assert_close(expected[:, 3:], logits, atol=tol, rtol=0)
        opts = dict(max_new_tokens=4, temperature=0)
        assert torch.equal(model.generate(sample, **opts), studio.generate(sample, **opts))
    finally:
        torch.set_num_threads(old)


def test_quality_gate_checks_both_vivid_methods_and_strict_ppl():
    base = dict(ppl=0., standard=71, pmi=100)
    assert quality_pass(base, dict(ppl=.1499, standard=70, pmi=101))
    assert not quality_pass(base, dict(ppl=.15, standard=71, pmi=100))
    assert not quality_pass(base, dict(ppl=0., standard=71, pmi=98))


def test_shipping_choice_checks_quality_before_speed_or_size():
    base = dict(ppl=31., standard=71, pmi=96)

    def row(seconds, size):
        return dict(base, timings=[dict(steps=48, decode_s=seconds)], bytes=size)

    results = dict(fp32=base, bf16=row(4, 300), int8=row(12, 148))
    results["int8-storage"] = row(4, 148)
    assert compact_winner(results) == "int8-storage"
    results["int8-storage"]["pmi"] -= 2
    assert compact_winner(results) == "int8"
    results["int8"]["ppl"] += 1.
    assert compact_winner(results) == "bf16"
    results["bf16"]["standard"] -= 2
    assert compact_winner(results) is None


def test_fp32_compression_preserves_bit_patterns():
    bits = torch.tensor([0, -2147483648, 1, 0x7fc00001, 0x7f800000], dtype=torch.int32)
    assert torch.equal(unpack_fp32(pack_fp32(bits.view(torch.float32))).view(torch.int32), bits)


@torch.inference_mode()
def test_prefix_cache_reuses_only_exact_ids_and_model():
    from unittest.mock import patch
    from meiiie.quant_bench import PrefixCache
    cfg = MeiiieConfig(vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
                       ffn_hidden=64, engram_buckets=32, engram_dim=16, max_seq_len=32)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = MeiiieV2(cfg).eval()
        other = MeiiieV2(cfg).eval()
        a = torch.tensor([[11, 12, 13]])
        ab = torch.tensor([[11, 12, 13, 14, 15]])
        changed = torch.tensor([[11, 12, 16, 14, 15]])
        cache = PrefixCache()
        with patch.object(model, "forward_step", wraps=model.forward_step) as call:
            entry = cache.prepare(model, a)
            assert cache.prepare(model, a) is entry and call.call_count == 1
            logits, _ = cache.prepare(model, ab)
            assert torch.equal(call.call_args.args[0], ab[:, 3:])
            assert call.call_args.args[1] is entry[1]
            expected, _ = model.forward_step(ab, respect_doc_boundaries=False, last_token_only=True)
            torch.testing.assert_close(logits, expected, atol=1e-5, rtol=0)
            cache.prepare(model, changed)
            assert call.call_args.args[1] is None
        with patch.object(other, "forward_step", wraps=other.forward_step) as call:
            cache.prepare(other, changed)
            assert call.call_args.args[1] is None
    finally:
        torch.set_num_threads(old)
