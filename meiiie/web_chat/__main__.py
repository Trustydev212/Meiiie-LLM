"""CLI entrypoint for Meiiie Consumer Web Chat.

Run locally:
    py -m meiiie.web_chat
    py -m meiiie.web_chat --port 8765 --plan free
    py -m meiiie.web_chat --checkpoint runs/meiiie_160m_v2_a100/meiiie_sft_v5_compact_fp16.pt --plan local
"""

from __future__ import annotations

import argparse
from pathlib import Path
import webbrowser

import uvicorn

from meiiie.web_chat.app import create_app
from meiiie.web_chat.db import ChatStore
from meiiie.web_chat.engine import DEFAULT_FACT_BANK, MeiiieChatEngine, ROOT_DIR, discover_models


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Meiiie Consumer Web Chat (Local Server)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional extra checkpoint to prioritize as default")
    p.add_argument("--fact-bank", type=Path, default=DEFAULT_FACT_BANK, help="Optional verified Fact-Bank .pt path")
    p.add_argument("--db", type=Path, default=ROOT_DIR / "runs" / "meiiie_web_chat.sqlite3", help="SQLite DB path")
    p.add_argument("--plan", choices=("free", "plus", "local"), default="free", help="Default initial plan for new DB")
    p.add_argument("--threads", type=int, default=4, help="CPU inference threads (default: 4)")
    p.add_argument("--preload", action="store_true", help="Preload default model into RAM before opening server")
    p.add_argument("--open", dest="open_browser", action="store_true", help="Open browser tab automatically")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    models = discover_models(root_dir=ROOT_DIR, extra_checkpoint=args.checkpoint, fact_bank_path=args.fact_bank)
    engine = MeiiieChatEngine(models=models, cpu_threads=args.threads)
    store = ChatStore(
        db_path=args.db,
        votes_jsonl_path=ROOT_DIR / "runs" / "web_chat_human_votes.jsonl",
        default_plan=args.plan,
    )
    if args.preload:
        spec = engine.get_model_spec(engine.default_model_id())
        print(f"[meiiie.web_chat] Preloading {spec.name} ({spec.size_mb} MB)...", flush=True)
        engine._get_loaded(spec)

    app = create_app(store=store, engine=engine)
    url = f"http://{args.host}:{args.port}"
    print(f"[meiiie.web_chat] Meiiie Chat dang chay tai: {url}", flush=True)
    print(
        f"[meiiie.web_chat] Mo hinh mac dinh: {engine.default_model_id()} "
        f"({sum(1 for m in models if m.available)}/{len(models)} mau san sang)",
        flush=True,
    )
    if args.open_browser:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
