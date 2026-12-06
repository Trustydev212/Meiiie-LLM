# syntax=docker/dockerfile:1
# Meiiie-350M-v3 (Stage 6B · SFT v10) on Cloudflare Containers (standard-1: 0.5 vCPU, 4 GiB RAM, 8 GB Disk)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OMP_WAIT_POLICY=PASSIVE \
    TOKENIZERS_PARALLELISM=false \
    MEIIIE_CPU_DTYPE=fp32 \
    MEIIIE_BG_PRELOAD=1

WORKDIR /app

# Install lean CPU-only PyTorch + web runtime (pin numpy<2.2 for torch 2.5.1 ABI compatibility)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu \
    && pip install --no-cache-dir "numpy<2.2" tokenizers starlette uvicorn huggingface_hub

# Pre-bake Meiiie-350M-v3 Stage 6B + SFT v10 FP16 weights (702.3 MB) into image layer for fast cold starts
RUN mkdir -p /app/runs/meiiie_350m_v3 \
    && python -c "from huggingface_hub import hf_hub_download; hf_hub_download('hacamy123456/Meiiie-350M-v3', 'meiiie_350m_v3_stage6b_sft_v10_compact_fp16.pt', local_dir='/app/runs/meiiie_350m_v3')"

# Copy lean tokenizer + Meiiie package
COPY assets/tokenizers/vn-bpe-32768-v2 /app/assets/tokenizers/vn-bpe-32768-v2
COPY meiiie /app/meiiie

EXPOSE 8080

# Bind port 8080 immediately (<1s) while MEIIIE_BG_PRELOAD warms Stage 6B FP32 (~1.65 GB RAM, zero CFS thread contention on 0.5 vCPU)
CMD ["python", "-m", "meiiie.web_chat", "--host", "0.0.0.0", "--port", "8080", "--plan", "plus", "--db", "/tmp/meiiie_cf.sqlite3", "--threads", "1"]
