<div align="center">
  <img src="publish/brand/neko-peek-icon-256.png" alt="Meiiie · Neko Core" width="124" />
  <h1>Meiiie</h1>
  <p><b>Pure From-Scratch Vietnamese Language Models &amp; Open Evaluation Harness</b><br/>Built by <b>Neko Core</b> (<a href="https://github.com/meiiie">github.com/meiiie</a>)</p>

  <p>
    <a href="https://meiiie.holilihu.online"><img src="https://img.shields.io/badge/Live%20Demo-meiiie.holilihu.online-1767c4?logo=cloudflare" alt="Live Demo"/></a>
    <a href="https://huggingface.co/hacamy123456/Meiiie-350M-v3"><img src="https://img.shields.io/badge/Weights-Meiiie--350M--v3-ffd21e?logo=huggingface" alt="Hugging Face Weights"/></a>
    <a href="docs/blog_meiiie_350m_from_scratch_vi_en.md"><img src="https://img.shields.io/badge/Report-Technical%20Blog-b84a27" alt="Technical Report"/></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-1f6f4a" alt="Apache 2.0"/></a>
    <img src="https://img.shields.io/badge/Params-350.99M-blue" alt="350.99M Params"/>
    <img src="https://img.shields.io/badge/Tokens-3.96B%20Unique%20VN-purple" alt="3.96B Tokens"/>
  </p>
</div>

---

## Overview

**Meiiie** is an open-source research and engineering effort to train compact, natural Vietnamese language models **100% from random initialization** under a frugal indie GPU budget. Every component—tokenizer (`VN-BPE-32768-v2`), architecture (`MeiiieV2`), optimizer (`NorMuon`), streaming zero-leak data pipeline, deterministic prosody & naturalness verifiers, unforgiving evaluation harness (`Benchmark v3`), and local CPU web chat interface—is built in the open and verified end-to-end.

## Key Engineering Pillars

1. **Compact 2026 Small-LM Architecture (`meiiie/model.py`):** `48L × 768` (`350.99M` params), `GQA (12/4)`, `SwiGLU`, `SmearGate`, `Canon-4`, `Block AttnRes (block=8)`, `Value Residual`, `QK-Norm`, `Engram-65,536` $O(1)$ lexical memory table, `logit_softcap=30.0`, and `NorMuon` + `AdamW` optimization.
2. **Function-Preserving Zero-Spike Growth (`160M -> 351M`):** Depth doubling (`24L -> 48L`) and Engram expansion (`16k -> 65k`) verified at `ΔCE = 0.0` and `max_logit_diff = 0.0` prior to continued pretraining.
3. **Zero-Shortcut Data Pipeline (`meiiie/stream_pack_vn_corpus.py`, `meiiie/build_sft_v8.py`):**
   - Hash-based train/eval splitting *before* exact deduplication (`train_eval_overlap = 0`).
   - 8-way parallel streaming filter (`FineWeb2 + FinePDFs + Wikipedia VI`) that purged **`1,094,530` junk documents** (`88,626` gambling/adult spam, `34,408` AI-slop, `52,722` OCR fragments, `77` frozen benchmark leaks) to pack `2.001B` clean Stage 6A tokens (`3.96B` total unique tokens).
   - `SFT v8.2` purged `9,875` shortcut/stub/echo/duplicate rows and blocked `223` semantic near-paraphrase leaks against held-out benchmarks.
4. **Unforgiving Evaluation & Verification (`meiiie/benchmark_v3.py`, `meiiie/prosody.py`, `meiiie/vn_naturalness_gate.py`):**
   - Deterministic classical Vietnamese Lục Bát prosody checker (`prosody.py`).
   - Vietnamese human-vs-AI naturalness detector (`0.8959` held-out ROC-AUC).
   - `Benchmark v3`: 50 held-out everyday causal science questions (core-mechanism graded), 30 4-turn casual short-ack anti-relapse conversations, and 20 strict 4-line Lục Bát chat prompts.
5. **CPU-First Consumer Web Chat (`meiiie/web_chat/`):** Runs `Meiiie-350M-v3` (`702.3 MB` FP16) at **7.3–8.1 tok/s** on consumer CPUs with KV-cache SSE streaming, SQLite conversation history, automatic Lục Bát meter inspection, and zero GPU requirement.

## Quickstart

```bash
git clone https://github.com/meiiie/Meiiie-LLM.git
cd Meiiie-LLM
pip install torch tokenizers starlette uvicorn huggingface_hub numpy psutil

# Download Meiiie-350M-v3 (Stage 6A + SFT v8.2 · 702.3 MB FP16) from Hugging Face
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('hacamy123456/Meiiie-350M-v3', 'meiiie_350m_v3_stage6a_sft_v8_compact_fp16.pt', local_dir='runs/meiiie_350m_v3')"

# Launch local Vietnamese Web Chat at http://127.0.0.1:8765
python -m meiiie.web_chat --host 127.0.0.1 --port 8765 --plan local
```

## Honest Results & Roadmap

| Milestone | Unique Tokens | Short-Ack Multi-Turn (30) | Causal Science (50) | Strict Lục Bát (20) |
|---|---:|---:|---:|---:|
| `Meiiie-350M-v3 (SFT v7)` | 1.96B | 2/30 (6.7%) | 4/50 (8.0%) | 0/20 |
| **`Meiiie-350M-v3 · Stage 6A (SFT v8.2)`** | **3.96B** | **10/30 (33.3%)** | **3/50 (6.0%)** | **0/20** |

**Next Steps:**
- **Stage 6B (`VN-Edu`):** Replace general news web tokens with textbook-dense Vietnamese STEM/educational corpora (`vn_edu_scorer.py`) + upsampled Wikipedia/Wikibooks.
- **RLVR (`Dr.GRPO-RSI` + `prosody.py`):** Deterministic reinforcement learning for strict 4-line Lục Bát verse compliance and verifiable Vietnamese reasoning.

Read the full engineering post-mortem in [docs/blog_meiiie_350m_from_scratch_vi_en.md](docs/blog_meiiie_350m_from_scratch_vi_en.md) and the full model card on [Hugging Face](https://huggingface.co/hacamy123456/Meiiie-350M-v3).

## License

Apache License 2.0.
