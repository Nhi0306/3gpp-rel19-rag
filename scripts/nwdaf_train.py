#!/usr/bin/env python3
"""Train cac baseline NWDAF tren du lieu synthetic.

4 task:
    anomaly   - phat hien bat thuong cell-slice tu KPI 5 phut
    sla       - du doan SLA violation o bucket ke tiep
    forecast  - du doan PRB trung binh o bucket ke tiep
    rootcause - phan loai loai su co tren cac dong anomaly

Vi du:
    python scripts/nwdaf_train.py --build-cache
    python scripts/nwdaf_train.py --task anomaly
    python scripts/nwdaf_train.py --task all

Cache feature duoc ghi vao NWDAF_SIM_DIR/cache/features/<run>.parquet.
Model + metrics + predictions_test.parquet ghi vao NWDAF_SIM_DIR/models/<task>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CFG  # noqa: E402
from nwdaf.common import utc_now  # noqa: E402

KPI_COLS = [
    "timestamp", "cell_id", "slice_id", "active_ues", "rrc_connected_ues",
    "pdu_sessions", "ul_prb_usage_pct", "dl_prb_usage_pct", "prb_util_pct",
    "ul_throughput_mbps", "dl_throughput_mbps", "ul_latency_ms", "dl_latency_ms",
    "packet_loss_pct", "jitter_ms", "ul_bler_pct", "dl_bler_pct",
    "handover_attempts", "handover_success", "handover_failures", "rlf_count",
    "pdu_session_estab_attempts", "pdu_session_estab_success",
    "cpu_usage_pct", "memory_usage_pct", "backhaul_util_pct", "energy_watt",
    "outage_flag", "latency_budget_ms", "reliability_target",
]
NF_COLS = [
    "timestamp", "nf_id", "cpu_usage_pct", "memory_usage_pct", "queue_depth",
    "request_rate", "session_setup_attempts", "session_setup_success",
]
KPI_AGG = {
    "active_ues_mean": ("active_ues", "mean"),
    "active_ues_max": ("active_ues", "max"),
    "rrc_connected_ues_mean": ("rrc_connected_ues", "mean"),
    "pdu_sessions_mean": ("pdu_sessions", "mean"),
    "prb_util_mean": ("prb_util_pct", "mean"),
    "prb_util_max": ("prb_util_pct", "max"),
    "prb_util_std": ("prb_util_pct", "std"),
    "ul_prb_mean": ("ul_prb_usage_pct", "mean"),
    "dl_prb_mean": ("dl_prb_usage_pct", "mean"),
    "ul_tp_mean": ("ul_throughput_mbps", "mean"),
    "dl_tp_mean": ("dl_throughput_mbps", "mean"),
    "dl_lat_mean": ("dl_latency_ms", "mean"),
    "dl_lat_max": ("dl_latency_ms", "max"),
    "ul_lat_mean": ("ul_latency_ms", "mean"),
    "ul_lat_max": ("ul_latency_ms", "max"),
    "loss_mean": ("packet_loss_pct", "mean"),
    "loss_max": ("packet_loss_pct", "max"),
    "jitter_mean": ("jitter_ms", "mean"),
    "bler_mean": ("ul_bler_pct", "mean"),
    "ho_att": ("handover_attempts", "sum"),
    "ho_succ": ("handover_success", "sum"),
    "ho_fail": ("handover_failures", "sum"),
    "rlf": ("rlf_count", "sum"),
    "pdu_att": ("pdu_session_estab_attempts", "sum"),
    "pdu_succ": ("pdu_session_estab_success", "sum"),
    "cpu_mean": ("cpu_usage_pct", "mean"),
    "mem_mean": ("memory_usage_pct", "mean"),
    "backhaul_mean": ("backhaul_util_pct", "mean"),
    "energy_mean": ("energy_watt", "mean"),
    "outage_ratio": ("outage_flag", "mean"),
    "latency_budget_ms": ("latency_budget_ms", "first"),
    "reliability_target": ("reliability_target", "first"),
}
NF_AGG = {
    "cpu_mean": ("cpu_usage_pct", "mean"),
    "cpu_max": ("cpu_usage_pct", "max"),
    "mem_mean": ("memory_usage_pct", "mean"),
    "mem_max": ("memory_usage_pct", "max"),
    "queue_mean": ("queue_depth", "mean"),
    "request_mean": ("request_rate", "mean"),
    "sess_att": ("session_setup_attempts", "sum"),
    "sess_succ": ("session_setup_success", "sum"),
}
NF_FEATURES = [
    "cpu_mean", "cpu_max", "mem_mean", "mem_max", "queue_mean",
    "request_mean", "session_success_rate",
]
ROOTCAUSE_FEATURES = [
    "sla_violation", "ho_fail_rate", "ho_success_rate", "cell_max_ho_fail",
    "cell_sla_count", "cell_ho_fail_count", "prb_util_mean", "prb_util_max",
    "active_ues_mean", "active_ues_max", "max_lat", "latency_margin",
    "loss_max", "cell_max_lat", "cell_max_loss", "lat_ratio_to_cell",
    "prb_ratio_to_cell", "amf_id_cpu_mean", "amf_id_cpu_max",
    "smf_id_cpu_mean", "smf_id_cpu_max", "upf_id_cpu_mean", "upf_id_cpu_max",
    "slice_code", "cell_mean_prb", "energy_mean", "cpu_mean", "mem_mean",
    "backhaul_mean", "pdu_fail_rate", "rlf",
]
META_COLS = {
    "bucket", "run_id", "scenario", "cell_id", "slice_id",
    "amf_id", "smf_id", "upf_id", "label_type", "anomaly_type",
    "incident_ids", "severity", "is_anomaly", "sla_violation_next",
    "next_max_lat", "next_loss_max", "prb_next", "dl_lat_next", "target",
    "cell_code", "site_code",
}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(obj), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def discover_runs(data_root: Path) -> list[dict]:
    runs = []
    for d in sorted(data_root.iterdir()):
        if not d.is_dir() or not (d / "manifest.json").exists():
            continue
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        runs.append({
            "run_id": d.name,
            "path": d,
            "scenario": manifest.get("scenario", ""),
            "seed": manifest.get("seed"),
            "days": manifest.get("duration_days"),
        })
    return runs


def _build_kpi_5min(path: Path) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    pf = pq.ParquetFile(path)
    # ParquetSink ghi 1 row group/ngay; 90720 dong = 1440 phut * 63 cell-slice.
    for batch in pf.iter_batches(batch_size=90_720, columns=KPI_COLS):
        chunk = batch.to_pandas()
        chunk["bucket"] = chunk["timestamp"].dt.floor("5min")
        agg = chunk.groupby(
            ["bucket", "cell_id", "slice_id"], sort=False,
        ).agg(**KPI_AGG)
        parts.append(agg.reset_index())
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _build_nf_5min(path: Path) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=18_720, columns=NF_COLS):
        chunk = batch.to_pandas()
        chunk["bucket"] = chunk["timestamp"].dt.floor("5min")
        agg = chunk.groupby(["bucket", "nf_id"], sort=False).agg(**NF_AGG)
        parts.append(agg.reset_index())
    if not parts:
        return pd.DataFrame()
    nf = pd.concat(parts, ignore_index=True)
    nf["session_success_rate"] = nf["sess_succ"] / np.maximum(nf["sess_att"], 1.0)
    return nf.drop(columns=["sess_att", "sess_succ"])


def _add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ho_success_rate"] = df["ho_succ"] / np.maximum(df["ho_att"], 1.0)
    df["ho_fail_rate"] = df["ho_fail"] / np.maximum(df["ho_att"], 1.0)
    df["pdu_success_rate"] = df["pdu_succ"] / np.maximum(df["pdu_att"], 1.0)
    df["pdu_fail_rate"] = 1.0 - df["pdu_success_rate"]
    df["max_lat"] = np.maximum(df["dl_lat_max"], df["ul_lat_max"])
    df["latency_margin"] = df["latency_budget_ms"] - df["max_lat"]
    df["prb_headroom"] = 100.0 - df["prb_util_max"]
    df["load_x_latency"] = df["prb_util_mean"] * df["max_lat"]
    df["sla_violation"] = (
        (df["max_lat"] > df["latency_budget_ms"]) | (df["loss_max"] > 0.5)
    ).astype(np.int8)
    return df


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = df["bucket"]
    df["hour"] = ts.dt.hour.astype(np.int16)
    df["minute"] = ts.dt.minute.astype(np.int16)
    df["dow"] = ts.dt.dayofweek.astype(np.int16)
    df["is_weekend"] = (df["dow"] >= 5).astype(np.int8)
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["dow"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["dow"] / 7.0)
    return df


def build_run_features(run: dict, cache_dir: Path) -> dict:
    path: Path = run["path"]
    cells = pd.read_parquet(path / "cells.parquet")
    slices = pd.read_parquet(path / "slices.parquet")

    kpi = _build_kpi_5min(path / "cell_slice_kpi_1min.parquet")
    nf = _build_nf_5min(path / "nf_kpi_1min.parquet")
    kpi = _add_derived(kpi)

    # Cross-slice context: su co chi anh huong mot slice (urllc_sla) khac voi
    # su co anh huong ca cell (handover_storm, nf_overload).
    cell_grp = kpi.groupby(["bucket", "cell_id"], sort=False)
    kpi["cell_max_lat"] = cell_grp["max_lat"].transform("max")
    kpi["cell_mean_prb"] = cell_grp["prb_util_mean"].transform("mean")
    kpi["cell_max_ho_fail"] = cell_grp["ho_fail_rate"].transform("max")
    kpi["cell_max_loss"] = cell_grp["loss_max"].transform("max")
    kpi["cell_sla_count"] = cell_grp["sla_violation"].transform("sum")
    kpi["cell_ho_fail_count"] = cell_grp["ho_fail_rate"].transform(
        lambda s: (s > 0.05).sum()
    )
    kpi["lat_ratio_to_cell"] = kpi["max_lat"] / kpi["cell_max_lat"].clip(lower=1e-3)
    kpi["prb_ratio_to_cell"] = kpi["prb_util_mean"] / kpi["cell_mean_prb"].clip(lower=1e-3)

    cell_roles = cells[["cell_id", "amf_id", "smf_id", "upf_id", "band", "site_id", "max_prb"]].copy()
    kpi = kpi.merge(cell_roles, on="cell_id", how="left")
    for role in ("amf_id", "smf_id", "upf_id"):
        role_df = nf.rename(columns={"nf_id": role})
        role_df = role_df.rename(columns={c: f"{role}_{c}" for c in NF_FEATURES})
        kpi = kpi.merge(role_df, on=["bucket", role], how="left")

    slice_meta = slices[["slice_id", "prb_share", "max_ues", "per_ue_dl_mbps", "per_ue_ul_mbps"]].copy()
    slice_meta = slice_meta.rename(columns={
        "prb_share": "slice_prb_share",
        "max_ues": "slice_max_ues",
        "per_ue_dl_mbps": "slice_per_ue_dl_mbps",
        "per_ue_ul_mbps": "slice_per_ue_ul_mbps",
    })
    kpi = kpi.merge(slice_meta, on="slice_id", how="left")

    labels = pd.read_parquet(
        path / "labels_5min.parquet",
        columns=[
            "timestamp", "scope_type", "cell_id", "slice_id", "is_anomaly",
            "label_type", "anomaly_type", "incident_ids", "severity",
        ],
    )
    labels = labels[labels["scope_type"] == "cell_slice"].copy()
    labels = labels.rename(columns={"timestamp": "bucket"})
    labels = labels.drop(columns=["scope_type"])
    kpi = kpi.merge(labels, on=["bucket", "cell_id", "slice_id"], how="left")
    kpi["is_anomaly"] = kpi["is_anomaly"].fillna(False).astype(bool)
    kpi["label_type"] = kpi["label_type"].fillna("normal")
    kpi["anomaly_type"] = kpi["anomaly_type"].fillna("none")
    kpi["incident_ids"] = kpi["incident_ids"].fillna("")
    kpi["severity"] = kpi["severity"].fillna("none")

    kpi["run_id"] = run["run_id"]
    kpi["scenario"] = run["scenario"]
    kpi["cell_code"] = kpi["cell_id"].str[1:].astype(int) - 1
    kpi["slice_code"] = kpi["slice_id"].map({"embb": 0, "urllc": 1, "mmtc": 2}).astype(np.int8)
    kpi["band_code"] = kpi["band"].map({"n1": 0, "n78": 1}).astype(np.int8)
    kpi["site_code"] = kpi["site_id"].str[1:].astype(int) - 1
    kpi = _add_time_features(kpi)

    numeric = [
        c for c in kpi.columns
        if c not in META_COLS and pd.api.types.is_numeric_dtype(kpi[c])
    ]
    for c in numeric:
        if kpi[c].dtype == bool:
            kpi[c] = kpi[c].astype(np.int8)
        elif str(kpi[c].dtype).startswith("int"):
            kpi[c] = kpi[c].astype(np.int32)
        else:
            kpi[c] = kpi[c].astype(np.float32)

    out = cache_dir / "features" / f"{run['run_id']}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    kpi.to_parquet(out, index=False, compression="zstd")
    return {
        "run_id": run["run_id"],
        "scenario": run["scenario"],
        "file": out.name,
        "rows": int(len(kpi)),
        "columns": list(kpi.columns),
        "anomaly_rows": int(kpi["is_anomaly"].sum()),
    }


def build_cache(data_root: Path, cache_dir: Path, force: bool,
                scenarios: set[str] | None = None) -> dict:
    runs = discover_runs(data_root)
    if scenarios:
        runs = [r for r in runs if r["scenario"] in scenarios]
    if not runs:
        raise SystemExit(f"khong thay run nao trong {data_root}")
    entries = []
    for run in runs:
        out = cache_dir / "features" / f"{run['run_id']}.parquet"
        if out.exists() and not force:
            print(f"cache skip {run['run_id']}", flush=True)
            entries.append({
                "run_id": run["run_id"], "scenario": run["scenario"],
                "file": out.name,
                "rows": int(pq.ParquetFile(out).metadata.num_rows),
                "columns": list(pq.ParquetFile(out).schema_arrow.names),
                "anomaly_rows": None,
            })
            continue
        print(f"cache build {run['run_id']} ({run['scenario']})", flush=True)
        entries.append(build_run_features(run, cache_dir))
    meta = {
        "created_at": utc_now(),
        "data_root": str(data_root),
        "runs": entries,
    }
    _write_json(cache_dir / "meta.json", meta)
    return meta


def load_features(cache_dir: Path, scenarios: set[str]) -> pd.DataFrame:
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"thieu cache: {meta_path}; chay --build-cache truoc")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    files = [
        cache_dir / "features" / e["file"]
        for e in meta["runs"] if e["scenario"] in scenarios
    ]
    if not files:
        raise SystemExit(f"khong co cache cho scenario {sorted(scenarios)}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


def _sample_by_target(df: pd.DataFrame, target: str, max_neg: int,
                      seed: int) -> pd.DataFrame:
    pos = df[df[target] == 1]
    neg = df[df[target] == 0]
    if len(neg) > max_neg:
        neg = neg.sample(max_neg, random_state=seed)
    return pd.concat([pos, neg], ignore_index=True).sample(
        frac=1.0, random_state=seed,
    ).reset_index(drop=True)


def _binary_metrics(y_true, prob, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    out = {
        "threshold": float(threshold),
        "n": int(len(y)),
        "positives": int(y.sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def _best_threshold(y_true, prob) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    best_t, best_f1 = 0.5, -1.0
    # HGB co the cho xac suat rat nho tren negative; phai scan ca vung < 0.05.
    thresholds = np.unique(np.concatenate([
        np.logspace(-4, -1, 13), np.linspace(0.1, 0.95, 18),
    ]))
    for t in thresholds:
        f1 = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def _time_split(df: pd.DataFrame, train_frac: float = 0.8):
    train_parts, val_parts = [], []
    for _, g in df.groupby("run_id", sort=False):
        t0, t1 = g["bucket"].min(), g["bucket"].max()
        cut = t0 + (t1 - t0) * train_frac
        train_parts.append(g[g["bucket"] <= cut])
        val_parts.append(g[g["bucket"] > cut])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(val_parts, ignore_index=True),
    )


def _save_common(out_dir: Path, model, meta: dict, metrics: dict,
                 predictions: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    _write_json(out_dir / "model_meta.json", meta)
    _write_json(out_dir / "metrics.json", metrics)
    predictions.to_parquet(out_dir / "predictions_test.parquet", index=False)
    lines = [
        f"# NWDAF {meta['task']}",
        "",
        f"- trained_at: {meta['trained_at']}",
        f"- train_rows: {meta['train_rows']}",
        f"- validation_rows: {meta['validation_rows']}",
        f"- test_rows: {meta['test_rows']}",
        "",
        "## Metrics",
        "",
        "```json",
        json.dumps(_jsonable(metrics), ensure_ascii=False, indent=2),
        "```",
        "",
        "## Test",
        "",
        "```powershell",
        f"python scripts\\nwdaf_predict.py --model {out_dir} "
        f"--scenario {meta['test_scenarios'][0]} --out predictions.parquet"
        + (" --only-anomaly" if meta["task"] == "rootcause" else ""),
        "```",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_anomaly(cache_dir: Path, model_root: Path, seed: int, quick: bool) -> dict:
    train_df = load_features(cache_dir, {"normal_week", "mixed_anomaly", "busy_hour"})
    train_part, val = _time_split(train_df, 0.8)
    # Giu toan bo busy_hour lam negative de model hoc context gio cao diem,
    # tranh flag hang nghin dong normal o scenario busy_hour.
    other = train_part[train_part["scenario"] != "busy_hour"]
    busy = train_part[train_part["scenario"] == "busy_hour"]
    train = pd.concat([
        _sample_by_target(
            other, "is_anomaly",
            max_neg=50_000 if quick else 170_000, seed=seed,
        ),
        busy,
    ], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    feats = feature_columns(train)
    max_iter = 40 if quick else 180
    model = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=0.1, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=10, class_weight="balanced", random_state=seed,
    )
    print(f"anomaly train rows={len(train)} features={len(feats)}", flush=True)
    model.fit(train[feats], train["is_anomaly"].astype(int))

    val_prob = model.predict_proba(val[feats])[:, 1]
    threshold, val_best_f1 = _best_threshold(val["is_anomaly"], val_prob)

    test_df = load_features(
        cache_dir, {"flash_crowd", "urllc_sla", "nf_overload", "handover_storm"},
    )
    test_prob = model.predict_proba(test_df[feats])[:, 1]
    pred = test_df[[
        "run_id", "scenario", "bucket", "cell_id", "slice_id",
        "is_anomaly", "label_type", "anomaly_type", "incident_ids",
    ]].copy()
    pred["y_prob"] = test_prob
    pred["y_pred"] = (test_prob >= threshold).astype(int)
    metrics = {
        "task": "anomaly",
        "validation_best_f1": val_best_f1,
        "validation": _binary_metrics(val["is_anomaly"], val_prob, threshold),
        "test": _binary_metrics(test_df["is_anomaly"], test_prob, threshold),
        "test_at_0_5": _binary_metrics(test_df["is_anomaly"], test_prob, 0.5),
        "by_scenario": {},
    }
    for scenario, g in pred.groupby("scenario"):
        metrics["by_scenario"][scenario] = _binary_metrics(
            g["is_anomaly"], g["y_prob"], threshold,
        )
    context = load_features(cache_dir, {"busy_hour"})
    context_prob = model.predict_proba(context[feats])[:, 1]
    context_pred = context_prob >= threshold
    metrics["context_busy_hour"] = {
        "n": int(len(context)),
        "false_positive": int(context_pred.sum()),
        "false_positive_rate": float(context_pred.mean()),
        "mean_prob": float(context_prob.mean()),
        "p95_prob": float(np.quantile(context_prob, 0.95)),
    }
    meta = {
        "task": "anomaly",
        "trained_at": utc_now(),
        "seed": seed,
        "feature_columns": feats,
        "threshold": threshold,
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test_df)),
        "test_scenarios": sorted(test_df["scenario"].unique().tolist()),
        "train_scenarios": ["normal_week", "mixed_anomaly", "busy_hour"],
    }
    out = model_root / "anomaly"
    _save_common(out, model, meta, metrics, pred)
    print(f"anomaly done -> {out}", flush=True)
    return metrics


def train_sla(cache_dir: Path, model_root: Path, seed: int, quick: bool) -> dict:
    all_scenarios = {
        "normal_week", "mixed_anomaly", "busy_hour", "flash_crowd",
        "nf_overload", "handover_storm",
    }
    df = load_features(cache_dir, all_scenarios)
    df = df.sort_values(["run_id", "cell_id", "slice_id", "bucket"]).copy()
    g = df.groupby(["run_id", "cell_id", "slice_id"], sort=False)
    df["next_max_lat"] = g["max_lat"].shift(-1)
    df["next_loss_max"] = g["loss_max"].shift(-1)
    df["sla_violation_next"] = (
        (df["next_max_lat"] > df["latency_budget_ms"])
        | (df["next_loss_max"] > 0.5)
    ).astype(np.int8)
    df = df.dropna(subset=["next_max_lat", "next_loss_max"])
    train_part, val = _time_split(df, 0.8)
    train = _sample_by_target(
        train_part, "sla_violation_next",
        max_neg=60_000 if quick else 250_000, seed=seed,
    )
    feats = feature_columns(train)
    model = HistGradientBoostingClassifier(
        max_iter=50 if quick else 220, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=0.1, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=10, class_weight="balanced", random_state=seed,
    )
    print(f"sla train rows={len(train)} features={len(feats)}", flush=True)
    model.fit(train[feats], train["sla_violation_next"].astype(int))

    val_prob = model.predict_proba(val[feats])[:, 1]
    threshold, val_best_f1 = _best_threshold(val["sla_violation_next"], val_prob)

    test_df = load_features(cache_dir, {"urllc_sla"})
    test_df = test_df.sort_values(["run_id", "cell_id", "slice_id", "bucket"]).copy()
    tg = test_df.groupby(["run_id", "cell_id", "slice_id"], sort=False)
    test_df["next_max_lat"] = tg["max_lat"].shift(-1)
    test_df["next_loss_max"] = tg["loss_max"].shift(-1)
    test_df["sla_violation_next"] = (
        (test_df["next_max_lat"] > test_df["latency_budget_ms"])
        | (test_df["next_loss_max"] > 0.5)
    ).astype(np.int8)
    test_df = test_df.dropna(subset=["next_max_lat", "next_loss_max"])
    test_prob = model.predict_proba(test_df[feats])[:, 1]
    pred = test_df[[
        "run_id", "scenario", "bucket", "cell_id", "slice_id",
        "sla_violation_next", "label_type", "anomaly_type",
    ]].copy()
    pred["y_prob"] = test_prob
    pred["y_pred"] = (test_prob >= threshold).astype(int)
    metrics = {
        "task": "sla",
        "validation_best_f1": val_best_f1,
        "validation": _binary_metrics(val["sla_violation_next"], val_prob, threshold),
        "test": _binary_metrics(test_df["sla_violation_next"], test_prob, threshold),
        "test_at_0_5": _binary_metrics(test_df["sla_violation_next"], test_prob, 0.5),
    }
    meta = {
        "task": "sla",
        "trained_at": utc_now(),
        "seed": seed,
        "feature_columns": feats,
        "threshold": threshold,
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test_df)),
        "test_scenarios": ["urllc_sla"],
        "train_scenarios": sorted(all_scenarios),
        "target": "sla_violation_next",
    }
    out = model_root / "sla"
    _save_common(out, model, meta, metrics, pred)
    print(f"sla done -> {out}", flush=True)
    return metrics


def _forecast_frame(cache_dir: Path, scenarios: set[str] | None = None) -> pd.DataFrame:
    df = load_features(cache_dir, scenarios or {"normal_week"}).copy()
    df = df.sort_values(["run_id", "cell_id", "slice_id", "bucket"])
    g = df.groupby(["run_id", "cell_id", "slice_id"], sort=False)
    for col in ("prb_util_mean", "prb_util_max", "dl_lat_max", "loss_max", "active_ues_mean"):
        for lag in (1, 2, 3):
            df[f"{col}_lag{lag}"] = g[col].shift(lag)
    df["prb_util_roll3"] = g["prb_util_mean"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    df["prb_next"] = g["prb_util_mean"].shift(-1)
    return df.dropna(subset=["prb_next", "prb_util_mean_lag1"]).copy()


def train_forecast(cache_dir: Path, model_root: Path, seed: int, quick: bool) -> dict:
    df = _forecast_frame(cache_dir)
    t0, t1 = df["bucket"].min(), df["bucket"].max()
    train_end = t0 + (t1 - t0) * 0.8
    val_end = t0 + (t1 - t0) * 0.9
    train = df[df["bucket"] <= train_end]
    val = df[(df["bucket"] > train_end) & (df["bucket"] <= val_end)]
    test = df[df["bucket"] > val_end]
    feats = [
        c for c in feature_columns(df)
        if c not in {"prb_next", "prb_util_roll3"}
        and not c.startswith("prb_util_mean_lag")
        and not c.startswith("prb_util_max_lag") and not c.startswith("dl_lat_max_lag")
        and not c.startswith("loss_max_lag") and not c.startswith("active_ues_mean_lag")
    ]
    feats += [
        f"{c}_lag{lag}"
        for c in ("prb_util_mean", "prb_util_max", "dl_lat_max", "loss_max", "active_ues_mean")
        for lag in (1, 2, 3)
    ] + ["prb_util_roll3"]
    model = HistGradientBoostingRegressor(
        max_iter=50 if quick else 220, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=0.1, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=10, random_state=seed,
    )
    print(f"forecast train rows={len(train)} features={len(feats)}", flush=True)
    model.fit(train[feats], train["prb_next"])

    def _reg_metrics(part: pd.DataFrame) -> dict:
        pred = model.predict(part[feats])
        y = part["prb_next"].to_numpy()
        mse = mean_squared_error(y, pred)
        out = {
            "n": int(len(part)),
            "mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(y, pred)),
        }
        return out

    pred = test[["run_id", "scenario", "bucket", "cell_id", "slice_id", "prb_next"]].copy()
    pred["y_pred"] = model.predict(test[feats])
    metrics = {
        "task": "forecast",
        "validation": _reg_metrics(val),
        "test": _reg_metrics(test),
        "target": "prb_util_mean_next_5min",
    }
    meta = {
        "task": "forecast",
        "trained_at": utc_now(),
        "seed": seed,
        "feature_columns": feats,
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test)),
        "test_scenarios": ["normal_week"],
        "train_scenarios": ["normal_week"],
        "target": "prb_util_mean_next_5min",
    }
    out = model_root / "forecast"
    _save_common(out, model, meta, metrics, pred)
    print(f"forecast done -> {out}", flush=True)
    return metrics


def train_rootcause(cache_dir: Path, model_root: Path, seed: int, quick: bool) -> dict:
    train_df = load_features(cache_dir, {"mixed_anomaly"})
    train_df = train_df[train_df["label_type"] == "anomaly"].copy()
    # Stratified split de giu du 4 class trong validation.
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for _, g in train_df.groupby("anomaly_type", sort=False):
        idx = np.arange(len(g))
        rng.shuffle(idx)
        cut = int(len(g) * 0.8)
        train_parts.append(g.iloc[idx[:cut]])
        val_parts.append(g.iloc[idx[cut:]])
    train = pd.concat(train_parts, ignore_index=True)
    val = pd.concat(val_parts, ignore_index=True)

    test_df = load_features(
        cache_dir, {"flash_crowd", "urllc_sla", "nf_overload", "handover_storm"},
    )
    test = test_df[test_df["label_type"] == "anomaly"].copy()
    available = set(feature_columns(train))
    feats = [c for c in ROOTCAUSE_FEATURES if c in available]
    model = HistGradientBoostingClassifier(
        max_iter=50 if quick else 220, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=0.1, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=10, class_weight="balanced", random_state=seed,
    )
    print(f"rootcause train rows={len(train)} features={len(feats)}", flush=True)
    model.fit(train[feats], train["anomaly_type"])

    classes = list(model.classes_)
    val_pred = model.predict(val[feats])
    test_pred = model.predict(test[feats])
    test_prob = model.predict_proba(test[feats])
    pred = test[["run_id", "scenario", "bucket", "cell_id", "slice_id",
                 "anomaly_type", "incident_ids"]].copy()
    pred["y_pred"] = test_pred
    for i, c in enumerate(classes):
        pred[f"y_prob_{c}"] = test_prob[:, i]
    metrics = {
        "task": "rootcause",
        "classes": classes,
        "validation": {
            "accuracy": float(accuracy_score(val["anomaly_type"], val_pred)),
            "macro_f1": float(f1_score(val["anomaly_type"], val_pred, average="macro", zero_division=0)),
            "report": classification_report(
                val["anomaly_type"], val_pred, output_dict=True, zero_division=0,
            ),
        },
        "test": {
            "accuracy": float(accuracy_score(test["anomaly_type"], test_pred)),
            "macro_f1": float(f1_score(test["anomaly_type"], test_pred, average="macro", zero_division=0)),
            "report": classification_report(
                test["anomaly_type"], test_pred, output_dict=True, zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                test["anomaly_type"], test_pred, labels=classes,
            ).tolist(),
        },
    }
    meta = {
        "task": "rootcause",
        "trained_at": utc_now(),
        "seed": seed,
        "feature_columns": feats,
        "classes": classes,
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test)),
        "test_scenarios": sorted(test["scenario"].unique().tolist()),
        "train_scenarios": ["mixed_anomaly"],
        "target": "anomaly_type",
    }
    out = model_root / "rootcause"
    _save_common(out, model, meta, metrics, pred)
    print(f"rootcause done -> {out}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train baseline NWDAF tren synthetic data.")
    p.add_argument("--data-root", type=Path,
                   default=Path(CFG["NWDAF_SIM_DIR"]) / "runs")
    p.add_argument("--cache-dir", type=Path,
                   default=Path(CFG["NWDAF_SIM_DIR"]) / "cache")
    p.add_argument("--model-root", type=Path,
                   default=Path(CFG["NWDAF_SIM_DIR"]) / "models")
    p.add_argument("--build-cache", action="store_true")
    p.add_argument("--force-cache", action="store_true")
    p.add_argument("--scenarios", nargs="*", default=None,
                   help="chi build cache cho cac scenario nay")
    p.add_argument("--task", choices=("anomaly", "sla", "forecast", "rootcause", "all"),
                   default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true",
                   help="it iteration/sample de smoke test")
    args = p.parse_args(argv)

    if args.build_cache:
        build_cache(args.data_root, args.cache_dir, args.force_cache,
                    set(args.scenarios) if args.scenarios else None)
        return 0

    if not (args.cache_dir / "meta.json").exists():
        print("cache chua co, build truoc...", flush=True)
        build_cache(args.data_root, args.cache_dir, False, None)

    tasks = {
        "anomaly": train_anomaly,
        "sla": train_sla,
        "forecast": train_forecast,
        "rootcause": train_rootcause,
    }
    selected = list(tasks) if args.task == "all" else [args.task]
    summary = {}
    for name in selected:
        print(f"\n=== TRAIN {name} ===", flush=True)
        summary[name] = tasks[name](args.cache_dir, args.model_root, args.seed, args.quick)
    summary_name = (
        "training_summary.json" if len(selected) > 1
        else f"training_summary_{selected[0]}.json"
    )
    _write_json(args.model_root / summary_name, {
        "finished_at": utc_now(),
        "seed": args.seed,
        "tasks": summary,
    })
    print("\nTRAINING SUMMARY", flush=True)
    print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
