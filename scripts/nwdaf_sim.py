#!/usr/bin/env python3
"""NWDAF synthetic-data simulator - diem vao CLI.

Vi du:
    python scripts/nwdaf_sim.py --list
    python scripts/nwdaf_sim.py --scenario flash_crowd --profile dev --seed 42
    python scripts/nwdaf_sim.py --scenario mixed_anomaly --profile full --seed 7

Du lieu sinh ra chi de prototype NWDAF, khong chua du lieu that.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CFG  # noqa: E402
from nwdaf.model import DEFAULT_SEED, DEFAULT_START, PROFILES, SCENARIOS, SimConfig  # noqa: E402
from nwdaf.scenarios import duration_days  # noqa: E402
from nwdaf.simulate import run_simulation  # noqa: E402


def _parse_start(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sinh du lieu synthetic cho NWDAF (raw KPI, event, analytics, label).",
    )
    p.add_argument("--scenario", choices=SCENARIOS, default="normal_week",
                   help="kịch bản (mac dinh: normal_week)")
    p.add_argument("--profile", choices=PROFILES, default="dev",
                   help="dev=7 ngay; full=30 ngay cho normal/mixed, 7 ngay cho event")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help=f"seed tai lap (mac dinh: {DEFAULT_SEED})")
    p.add_argument("--days", type=int, default=None,
                   help="override so ngay cua profile")
    p.add_argument("--start", default=DEFAULT_START,
                   help=f"thoi diem bat dau UTC (mac dinh: {DEFAULT_START})")
    p.add_argument("--out", type=Path, default=None,
                   help="thu muc output; mac dinh NWDAF_SIM_DIR/runs/<run_id>")
    p.add_argument("--force", action="store_true",
                   help="ghi de output da ton tai")
    p.add_argument("--list", action="store_true",
                   help="liet ke scenario/profile roi thoat")
    p.add_argument("--log-level", default="INFO",
                   choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.list:
        print("scenarios:")
        for s in SCENARIOS:
            print(f"  - {s}")
        print("profiles:")
        for p in PROFILES:
            print(f"  - {p}")
        return 0

    start = _parse_start(args.start)
    days = duration_days(args.profile, args.scenario, args.days)
    if days <= 0:
        print("--days phai > 0", file=sys.stderr)
        return 2
    config = SimConfig(
        scenario=args.scenario,
        profile=args.profile,
        seed=args.seed,
        start=start,
        days=days,
    )
    start_tag = start.strftime("%Y%m%dT%H%MZ")
    run_id = f"{config.scenario}_{config.profile}_seed{config.seed}_{days}d_{start_tag}"
    out_dir = args.out or (Path(CFG["NWDAF_SIM_DIR"]) / "runs" / run_id)

    print(f"run_id   : {run_id}")
    print(f"scenario : {config.scenario}")
    print(f"profile  : {config.profile}")
    print(f"days     : {config.days}")
    print(f"seed     : {config.seed}")
    print(f"window   : {config.start.isoformat()} -> {config.end.isoformat()}")
    print(f"output   : {out_dir}")
    manifest = run_simulation(config, out_dir, force=args.force)
    counts = manifest["counts"]
    print("done:")
    for key in (
        "cells", "slices", "ues", "nfs", "incidents",
        "cell_slice_kpi_rows", "nf_kpi_rows", "event_rows",
        "analytics_rows", "label_rows",
    ):
        print(f"  {key:20s} {counts.get(key, 0)}")
    print(f"manifest : {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
