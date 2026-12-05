---
language:
  - vi
license: apache-2.0
library_name: pytorch
pipeline_tag: text-generation
tags:
  - vietnamese
  - from-scratch
  - small-language-model
  - normuon
  - engram
  - block-attnres
  - neko-core
  - meiiie
---

<div align="center">
  <img src="assets/neko-peek-icon-256.png" alt="Meiiie · Neko Core Logo" width="120" />
  <h1>Meiiie-350M-v3</h1>
  <p><b>A 351M-Parameter Pure From-Scratch Vietnamese Language Model</b><br/>by <b>Neko Core</b> (<a href="https://github.com/meiiie">github.com/meiiie</a>)</p>

  <p>
    <a href="https://github.com/meiiie/Meiiie-LLM"><img src="https://img.shields.io/badge/GitHub-meiiie%2FMeiiie--LLM-181717?logo=github" alt="GitHub"/></a>
    <a href="TECHNICAL_REPORT.md"><img src="https://img.shields.io/badge/Report-Technical%20Report-b84a27" alt="Technical Report"/></a>
    <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-1f6f4a" alt="Apache 2.0"/></a>
    <img src="https://img.shields.io/badge/Params-350.99M-blue" alt="350.99M Params"/>
    <img src="https://img.shields.io/badge/Tokens-3.96B%20Unique%20VN-purple" alt="3.96B Tokens"/>
  </p>
</div>

---

## 1. Introduction

We introduce **Meiiie-350M-v3 (Stage 6A · SFT v8.2)**, a **350,987,311-parameter** decoder-only language model trained **entirely from random initialization** for natural Vietnamese prose, conversation, and classical Vietnamese verse. No pretrained base weights, external teacher logits, or foreign vocabularies were used.

Meiiie is developed under a frugal, transparent engineering methodology:
- **Zero-shortcut data hygiene:** Hash-based train/eval isolation *before* exact deduplication (`train_eval_overlap = 0`), deterministic Vietnamese spam/OCR/AI-slop filtering, and semantic leak quarantine against held-out benchmarks.
- **Modern 2026 small-LM architecture:** `48L × 768` GQA + SwiGLU with `SmearGate`, `Canon-4`, `Block AttnRes`, `Value Residual`, `QK-Norm`, `Engram-65,536`, and `NorMuon` optimization.
- **Radical honesty in reporting:** We publish both verified progress and current failure modes without cherry-picking. At **3.96B unique Vietnamese tokens (`11.3 tokens/parameter`)**, Meiiie-350M-v3 runs comfortably on consumer CPUs (**702.3 MB FP16 · 7.3–8.1 tok/s**) and serves as an open milestone on the path toward textbook-dense pretraining (**Stage 6B `VN-Edu`**) and verifiable RL (**`Dr.GRPO-RSI`**).

---

## 2. Model Summary & Architectural Specification

Meiiie-350M-v3 was grown from `Meiiie-160M v2.5` (`24L × 768`, `Engram-16,384`, trained on `1.96B` tokens) via **function-preserving depth doubling and Engram table expansion**, empirically verified at **`ΔCE = 0.000000`** and **`max_logit_diff = 0.000000`** before Stage 6A adaptation.

| Component | Specification |
|---|---|
| **Total Parameters** | `350,987,311` (`350.99M`, tied embeddings) |
| **Layers / Hidden Size** | `48` layers · `d_model = 768` · `ffn_hidden = 2,176` (`SwiGLU`) |
| **Attention** | Grouped-Query Attention (`n_heads = 12`, `n_kv_heads = 4`), `QK-Norm`, `RoPE (theta = 100,000)` |
| **Context Length** | `1,024` tokens |
| **Residual & Depth Mechanisms** | `SmearGate`, `Canon-4` (`kernel_size = 4`), `Block AttnRes` (`block_size = 8`), `Value Residual` |
| **Lexical Memory** | `Engram-65,536` (`buckets = 65,536`, `engram_dim = 128`, $O(1)$ hashed n-gram lookup) |
| **Stability Controls** | `RMSNorm (eps = 1e-6)`, `logit_softcap = 30.0`, `z_loss_weight = 1e-4` |
| **Tokenizer** | Custom pure-Vietnamese `VN-BPE-32768-v2` (`32,768` vocab · **`4.955 bytes/token`**) |
| **Optimizer & Schedule** | `NorMuon` (2D weights) + `AdamW` (embeddings/1D), WSD + Literary Books Annealing + `EMA (0.995)` |
| **Released Weights** | `meiiie_350m_v3_stage6a_sft_v8_compact_fp16.pt` (**`702.3 MB`**, lossless vs. FP32 on CPU) |

---

## 3. Training Corpus & Data Hygiene Audit

### 3.1 Pretraining (`3.96B` Unique Vietnamese Tokens Total)

- **Stages 1–5 (`1.96B` tokens):** Curated Vietnamese prose, public-domain Vietnamese literature, and Wikimedia Vietnamese books.
- **Stage 6A (`+2.001B` NEW tokens · `15,250` steps at `131,072 tok/step` on 1× Blackwell 96 GB):** Streamed and filtered across 8 disjoint parallel workers (`FineWeb2 vie_Latn`: `1.293B` tok / `64.6%`; `FinePDFs vie_Latn`: `627.0M` tok / `31.3%`; `Wikipedia VI`: `81.3M` tok / `4.1%`). Held-out `eval_stage6.bin` (`5.86M` tokens, `5,056` docs, `train_eval_overlap = 0`) decreased monotonically (`2.4610 -> 2.4179 -> 2.3999 -> 2.3803 ...`, `0` skipped steps).

A total of **`1,094,530` low-quality documents** were deterministically rejected prior to packing:

| Rejection Category | Documents Removed |
|---|---:|
| Short fragments (`< 400` chars) & excessive length (`> 40k` chars) | 538,046 |
| Noisy symbols, low-alpha & UTF-8 corruption | 149,893 |
| **Vietnamese gambling / betting / casino / adult / black-credit spam** | **88,626** |
| **PDF OCR / TOC fragmentation, numeric dumps & ALL-CAPS spam** | **105,041** |
| Low Vietnamese diacritic ratio (`< 14%`) | 42,369 |
| **AI-slop phrasing (`vietnamese_ai_slop_hits >= 2`)** | **34,408** |
| SEO 5-gram repetition, URL spam & e-commerce boilerplate | 36,146 |
| **Frozen benchmark leak quarantine (0-leak enforcement)** | **77** |

### 3.2 Post-Training (`SFT v8.2`)

Starting from `18,314` rows in `SFT v7`, our automated quality and naturalness audit purged **`9,875` contaminated, duplicated, or shortcut rows** (`3,123` stub / machine-translated HotpotQA / span-fragment rows, `1,779` exact duplicates, `394` prompt-echo turns, `154` 3-gram loops, `61` canned AI openings, and **`223` semantic near-paraphrase leaks** against held-out benchmarks). We added `1,351` diverse 4-turn natural Vietnamese dialogues (with casual short acknowledgments and topic pivots) and `493` `prosody.py`-verified Lục Bát examples, yielding **`10,137` train / `1,049` eval** rows trained with assistant-only masked loss and `NEFTune (alpha = 5.0)`.

---

## 4. Evaluation Results & Honest Error Analysis

We evaluate Meiiie using both **Eval Suite v2** (academic & idiom benchmarks) and **Meiiie Benchmark v3** (an unforgiving 100-item stress suite targeting real everyday failure modes: held-out causal science explanations, 4-turn casual short-ack anti-relapse conversations, and deterministic 4-line Lục Bát prosody).

| Benchmark Suite | Metric / Scope | Meiiie-350M v3 (`SFT v7` · `1.96B`) | Meiiie-350M v3 (`SFT v8.1` · `1.96B`) | **Meiiie-350M v3 · Stage 6A (`SFT v8.2` · `3.96B`)** |
|---|---|---:|---:|---:|
| **Short-Ack Multi-Turn** | 30 4-turn convs (`"thế hả"`, `"oke bạn"`) | 2/30 (6.7%) | 8/30 (26.7%) | **10/30 (33.3%) · 5× improvement** |
| **Multi-Turn Relapse Rate** | Conversations relapsing to Turn 1 | 28/30 (93.3%) | 22/30 (73.3%) | **16/30 (53.3%)** |
| **Causal Everyday Science** | 50 held-out `"Tại sao?"` (mechanism-graded) | 4/50 (8.0%) | 3/50 (6.0%) | **3/50 (6.0%)** |
| **Strict 4-Line Lục Bát Chat** | 20 prompts (`prosody.py`, 0 violations, `>=2` rhymes) | 0/20 (0.0%) | 0/20 (0.0%) | **0/20 (0.0%)** |
| **Circular Tautology Hits** | Automated fluff/tautology detector | 0 | 0 | **0** |
| **VMLU / VIVID / Held-Out** | `744` MCQs / `200` idioms / `25` reasoning | 28.9% / 36.5% / 7/25 | — | *(full re-eval queued)* |
| **CPU Serving Throughput** | Consumer CPU, FP16 (`702.3 MB`), KV-cache | 7.3–8.1 tok/s | 7.3–8.1 tok/s | **7.3–8.1 tok/s** |

### Key Empirical Finding (Why Causal Science Stayed at `3/50`)

Doubling unique pretraining tokens (`1.96B -> 3.96B`) reduced held-out loss smoothly and cut multi-turn relapses significantly, **yet did not move held-out causal science (`3/50`)**. Forensic inspection of the corpus reveals why:
1. Even after purging 1.09M spam/OCR documents, `64.6%` of Stage 6A tokens came from general news and lifestyle articles (`FineWeb2`), while dense encyclopedic prose (`Wikipedia VI`) accounted for only `4.1%` (`81.3M` tokens).
2. Specific physical mechanisms (e.g., *geosmin*, *Rayleigh scattering*, *hydrogen bonding in ice*) appeared only ~1–5 times across `2.0B` tokens—well below the ~20–50 varied exposures required for reliable recall in a 350M dense model.
3. Consequently, **Stage 6B** transitions strictly from general web news to **high-density Vietnamese educational textbooks, STEM explanations, and upsampled encyclopedia corpora (`VN-Edu`)**, paired with deterministic **RLVR (`Dr.GRPO-RSI` + `prosody.py`)** for strict Lục Bát verse compliance.

---

## 5. Quickstart

### Run Locally on CPU (No GPU Required · 7.3–8.1 tok/s)
```bash
git clone https://github.com/meiiie/Meiiie-LLM.git
cd Meiiie-LLM
pip install torch tokenizers starlette uvicorn huggingface_hub numpy psutil

python -c "from huggingface_hub import hf_hub_download; hf_hub_download('hacamy123456/Meiiie-350M-v3', 'meiiie_350m_v3_stage6a_sft_v8_compact_fp16.pt', local_dir='runs/meiiie_350m_v3')"
python -m meiiie.web_chat --host 127.0.0.1 --port 8765 --plan free
```

---

## 6. Limitations & Intended Use

- **Early Research Checkpoint:** At `3.96B` tokens, Meiiie-350M-v3 frequently hallucinates scientific explanations, multi-step arithmetic, and strict classical rhyming under chat prompts. Do not deploy for factual, medical, legal, or production advisory tasks.
- **Open Science:** Released under **Apache 2.0** so researchers and independent builders can inspect exact checkpoints, corpus rejection manifests, and unforgiving evaluation logs.

---

## 7. Citation

```bibtex
@misc{meiiie2026v3,
  title  = {Meiiie-350M-v3: Training a Pure Vietnamese Small Language Model from Scratch with NorMuon, Engram, and Block AttnRes},
  author = {Nguyen, Manh Hung and {Neko Core}},
  year   = {2026},
  url    = {https://huggingface.co/hacamy123456/Meiiie-350M-v3}
}
```
