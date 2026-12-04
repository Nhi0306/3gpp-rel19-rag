#!/usr/bin/env python3
"""Chay Web API + giao dien chat cho he thong RAG 3GPP Rel-19.

    python scripts\\rag_serve.py                 # http://127.0.0.1:8000
    python scripts\\rag_serve.py --port 8080
    HOST=0.0.0.0 PORT=7860 python scripts/rag_serve.py   # trong container
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Web server RAG 3GPP Rel-19")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()

    # config.py builds NWDAF_MCP_URL from PORT at import time, so set it before
    # importing config-dependent modules.
    os.environ.setdefault("PORT", str(args.port))
    from config import CFG  # noqa: PLC0415
    from nwdaf.bootstrap import bootstrap  # noqa: PLC0415
    from rag.api import app  # noqa: PLC0415

    if CFG["NWDAF_MCP_ENABLED"]:
        bootstrap()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
