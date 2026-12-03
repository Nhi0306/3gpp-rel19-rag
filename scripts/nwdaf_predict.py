#!/usr/bin/env python3
"""Chay inference cho model NWDAF da train.

Vi du:
    python scripts/nwdaf_predict.py --model Rel-19/nwdaf-sim/models/anomaly \
        --scenario flash_crowd --out anomaly_flash.parquet

    python scripts/nwdaf_predict.py --model Rel-19/nwdaf-sim/models/rootcause \
        --scenario urllc_sla --out rootcause_urllc.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CFG  # noqa: E402
from nwdaf_train import _forecast_frame, load_features  # noqa: E402


def _load_meta(model_dir: Path) -> dict:
    path = model_dir / "model_meta.json"
    if not path.exists():
        raise SystemExit(f"khong thay {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _predict_frame(meta: dict, cache_dir: Path, scenario: str) -> pd.DataFrame:
    task = meta["task"]
    feats = meta["feature_columns"]
    if task == "forecast":
        df = _forecast_frame(cache_dir, {scenario})
    else:
        df = load_features(cache_dir, {scenario})
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise SystemExit(f"thieu feature {missing[:10]} trong cache")
    return df


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Inference NWDAF model.")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--scenario", required=True)
    p.add_argument("--cache-dir", type=Path,
                   default=Path(CFG["NWDAF_SIM_DIR"]) / "cache")
    p.add_argument("--out", type=Path, default=Path("predictions.parquet"))
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--only-anomaly", action="store_true",
                   help="chi giu cac dong label_type=anomaly (rootcause)")
    p.add_argument("--head", type=int, default=5)
    args = p.parse_args(argv)

    meta = _load_meta(args.model)
    model = joblib.load(args.model / "model.joblib")
    df = _predict_frame(meta, args.cache_dir, args.scenario)
    feats = meta["feature_columns"]
    task = meta["task"]

    if task in {"anomaly", "sla"}:
        prob = model.predict_proba(df[feats])[:, 1]
        threshold = float(args.threshold if args.threshold is not None
                          else meta.get("threshold", 0.5))
        out = df[[
            "run_id", "scenario", "bucket", "cell_id", "slice_id",
            "label_type", "anomaly_type",
        ]].copy()
        if task == "anomaly":
            out["y_true"] = df["is_anomaly"].astype(int)
        elif "sla_violation_next" in df.columns:
            out["y_true"] = df["sla_violation_next"].astype(int)
        out["y_prob"] = prob
        out["y_pred"] = (prob >= threshold).astype(int)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(args.out, index=False)
        print(f"task={task} rows={len(out)} threshold={threshold:.6g} "
              f"pred_pos={int(out['y_pred'].sum())} "
              f"mean_prob={float(np.mean(prob)):.4f}", flush=True)
        print(out.head(args.head).to_string(index=False), flush=True)
        return 0

    if task == "rootcause":
        if args.only_anomaly and "label_type" in df.columns:
            df = df[df["label_type"] == "anomaly"].copy()
        pred = model.predict(df[feats])
        prob = model.predict_proba(df[feats])
        out = df[[
            "run_id", "scenario", "bucket", "cell_id", "slice_id",
            "label_type", "anomaly_type", "incident_ids",
        ]].copy()
        out["y_pred"] = pred
        for i, c in enumerate(model.classes_):
            out[f"y_prob_{c}"] = prob[:, i]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(args.out, index=False)
        print(f"task=rootcause rows={len(out)}", flush=True)
        print(out["y_pred"].value_counts().to_string(), flush=True)
        print(out.head(args.head).to_string(index=False), flush=True)
        return 0

    if task == "forecast":
        pred = model.predict(df[feats])
        out = df[[
            "run_id", "scenario", "bucket", "cell_id", "slice_id",
            "prb_next",
        ]].copy()
        out["y_pred"] = pred
        out = out.rename(columns={"prb_next": "y_true"})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(args.out, index=False)
        mae = float(np.mean(np.abs(out["y_true"] - out["y_pred"])))
        rmse = float(np.sqrt(np.mean((out["y_true"] - out["y_pred"]) ** 2)))
        print(f"task=forecast rows={len(out)} mae={mae:.4f} rmse={rmse:.4f}",
              flush=True)
        print(out.head(args.head).to_string(index=False), flush=True)
        return 0

    raise SystemExit(f"task khong ho tro: {task}")


if __name__ == "__main__":
    raise SystemExit(main())
