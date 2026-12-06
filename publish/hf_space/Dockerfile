# Hugging Face Spaces Dockerfile (FREE 2 vCPU / 16 GB RAM CPU Basic -> $0/month 24/7 public demo!)
# Serves Meiiie-350M-v3 Stage 6B + SFT v10 (702.3 MB FP16) directly on CPU with zero GPU rental.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OMP_WAIT_POLICY=PASSIVE \
    MEIIIE_CPU_DTYPE=fp32 \
    MEIIIE_BG_PRELOAD=1 \
    HF_HOME=/tmp/hf_cache \
    MEIIIE_HF_REPO="hacamy123456/Meiiie-350M-v3" \
    MEIIIE_HF_FILE="meiiie_350m_v3_stage6b_sft_v10_compact_fp16.pt"

WORKDIR /app

RUN pip install --no-cache-dir \
    "torch==2.5.1+cpu" --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
    tokenizers starlette uvicorn huggingface_hub numpy psutil

COPY meiiie ./meiiie
COPY assets/tokenizers/vn-bpe-32768-v2 ./assets/tokenizers/vn-bpe-32768-v2
COPY assets/fact_banks ./assets/fact_banks

RUN mkdir -p /app/runs/meiiie_350m_v3 && chmod -R 777 /app/runs

EXPOSE 7860

CMD python -c "\
import os, pathlib; \
repo = os.environ.get('MEIIIE_HF_REPO', '').strip(); \
fname = os.environ.get('MEIIIE_HF_FILE', 'meiiie_350m_v3_stage6a_sft_v8_compact_fp16.pt'); \
dst = pathlib.Path('/app/runs/meiiie_350m_v3') / fname; \
if repo and not dst.exists(): \
    from huggingface_hub import hf_hub_download; \
    hf_hub_download(repo_id=repo, filename=fname, local_dir=str(dst.parent)); \
    print('Downloaded checkpoint:', dst, flush=True)" && \
    python -m meiiie.web_chat --host 0.0.0.0 --port 7860 --plan free
