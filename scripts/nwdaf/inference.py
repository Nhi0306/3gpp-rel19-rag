"""Shared NWDAF inference core for CLI, web API and MCP server.

The module intentionally has no import-time side effects: models and Parquet
features are loaded lazily on the first request.  Paths follow
``NWDAF_SIM_DIR`` so the same code works locally and on a mounted volume.
"""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from config import CFG
from nwdaf_train import _forecast_frame, load_features
from rel19.common import log

Task = Literal["anomaly", "sla", "forecast", "rootcause"]

TASKS: tuple[str, ...] = ("anomaly", "sla", "forecast", "rootcause")
DEFAULT_SCENARIO = {
    "anomaly": "mixed_anomaly",
    "sla": "urllc_sla",
    "forecast": "normal_week",
    "rootcause": "mixed_anomaly",
}
META_COLS = [
    "run_id", "scenario", "bucket", "cell_id", "slice_id",
    "label_type", "anomaly_type", "incident_ids", "is_anomaly",
]


class NWDAFError(RuntimeError):
    """Raised when models/cache are missing or a request is invalid."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%dT%H:%M:%SZ")
    return value


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise NWDAFError(f"không thấy {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _records(df: pd.DataFrame, limit: int | None = None) -> list[dict]:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif out[col].dtype == object:
            out[col] = out[col].fillna("")
    if limit is not None:
        out = out.head(limit)
    return _jsonable(out.to_dict(orient="records"))


def _round(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, digits)


class NWDAFEngine:
    """Lazy, thread-safe access to the trained NWDAF models and feature cache."""

    def __init__(self, sim_dir: str | Path | None = None, max_cached_frames: int = 1):
        self.sim_dir = Path(sim_dir or CFG["NWDAF_SIM_DIR"])
        self.cache_dir = self.sim_dir / "cache"
        self.model_root = self.sim_dir / "models"
        self.max_cached_frames = max(1, int(max_cached_frames))
        self._lock = threading.RLock()
        self._models: dict[str, tuple[Any, dict]] = {}
        self._frames: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()

    # ---- metadata -----------------------------------------------------
    def model_meta(self, task: str) -> dict:
        self._check_task(task)
        path = self.model_root / task / "model_meta.json"
        return _read_json(path)

    def model_metrics(self, task: str) -> dict:
        self._check_task(task)
        path = self.model_root / task / "metrics.json"
        return _read_json(path) if path.exists() else {}

    def model_info(self, task: str | None = None) -> dict:
        tasks = [task] if task else list(TASKS)
        out: dict[str, Any] = {}
        for name in tasks:
            try:
                meta = self.model_meta(name)
                metrics = self.model_metrics(name)
                out[name] = {
                    "task": name,
                    "trained_at": meta.get("trained_at"),
                    "threshold": meta.get("threshold"),
                    "features": len(meta.get("feature_columns") or []),
                    "train_rows": meta.get("train_rows"),
                    "test_rows": meta.get("test_rows"),
                    "test_scenarios": meta.get("test_scenarios") or [],
                    "metrics": metrics.get("test") or {},
                }
            except Exception as exc:  # noqa: BLE001
                out[name] = {"task": name, "error": str(exc)}
        return out

    def health(self) -> dict:
        cache_meta = self.cache_dir / "meta.json"
        models = {}
        for task in TASKS:
            model_file = self.model_root / task / "model.joblib"
            meta_file = self.model_root / task / "model_meta.json"
            models[task] = {
                "model": model_file.exists(),
                "meta": meta_file.exists(),
            }
        ready = cache_meta.exists() and all(
            v["model"] and v["meta"] for v in models.values()
        )
        return {
            "ready": bool(ready),
            "sim_dir": str(self.sim_dir),
            "cache": {
                "path": str(cache_meta),
                "exists": cache_meta.exists(),
            },
            "models": models,
            "scenarios": [s["scenario"] for s in self.scenarios()] if cache_meta.exists() else [],
            "checked_at": _utc_now(),
        }

    def scenarios(self) -> list[dict]:
        meta = _read_json(self.cache_dir / "meta.json")
        out = []
        for entry in meta.get("runs") or []:
            out.append({
                "scenario": entry.get("scenario"),
                "run_id": entry.get("run_id"),
                "file": entry.get("file"),
                "rows": entry.get("rows"),
            })
        out.sort(key=lambda x: (str(x.get("scenario")), str(x.get("run_id"))))
        return out

    def scenario_names(self) -> list[str]:
        return [s["scenario"] for s in self.scenarios()]

    # ---- model / frame loading ---------------------------------------
    def _check_task(self, task: str) -> None:
        if task not in TASKS:
            raise NWDAFError(
                f"task không hợp lệ: {task!r}; chọn một trong {', '.join(TASKS)}"
            )

    def _model(self, task: str) -> tuple[Any, dict]:
        self._check_task(task)
        with self._lock:
            if task not in self._models:
                model_file = self.model_root / task / "model.joblib"
                if not model_file.exists():
                    raise NWDAFError(f"chưa có model {task}: {model_file}")
                self._models[task] = (
                    joblib.load(model_file),
                    self.model_meta(task),
                )
            return self._models[task]

    def _frame(self, task: str, scenario: str) -> pd.DataFrame:
        self._check_task(task)
        key = (task, scenario)
        with self._lock:
            if key in self._frames:
                self._frames.move_to_end(key)
                return self._frames[key]
            try:
                if task == "forecast":
                    df = _forecast_frame(self.cache_dir, {scenario})
                else:
                    df = load_features(self.cache_dir, {scenario})
            except (Exception, SystemExit) as exc:  # noqa: BLE001
                raise NWDAFError(
                    f"không đọc được cache cho scenario {scenario!r}: {exc}"
                ) from exc
            if df.empty:
                raise NWDAFError(f"scenario {scenario!r} không có dữ liệu")
            self._frames[key] = df
            self._frames.move_to_end(key)
            while len(self._frames) > self.max_cached_frames:
                self._frames.popitem(last=False)
            log.info("nwdaf cache loaded: task=%s scenario=%s rows=%d", task, scenario, len(df))
            return df

    # ---- helpers ------------------------------------------------------
    def _filter(self, df: pd.DataFrame, cell_id: str | None,
                slice_id: str | None) -> pd.DataFrame:
        out = df
        if cell_id:
            out = out[out["cell_id"].astype(str) == str(cell_id)]
        if slice_id:
            out = out[out["slice_id"].astype(str) == str(slice_id)]
        if out.empty:
            raise NWDAFError("không có dòng nào khớp cell_id/slice_id")
        return out

    def _summary_series(self, out: pd.DataFrame, value_col: str,
                        label: str) -> list[dict]:
        if "bucket" not in out.columns or value_col not in out.columns:
            return []
        g = out.groupby("bucket", sort=True)[value_col].mean().tail(180)
        return [
            {"bucket": _jsonable(idx), label: _round(val, 5)}
            for idx, val in g.items()
        ]

    def _sla_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add next-step SLA label when it is not already in the cache."""
        if "sla_violation_next" in df.columns:
            return df
        out = df.sort_values(["run_id", "cell_id", "slice_id", "bucket"]).copy()
        g = out.groupby(["run_id", "cell_id", "slice_id"], sort=False)
        out["next_max_lat"] = g["max_lat"].shift(-1)
        out["next_loss_max"] = g["loss_max"].shift(-1)
        out["sla_violation_next"] = (
            (out["next_max_lat"] > out["latency_budget_ms"])
            | (out["next_loss_max"] > 0.5)
        ).astype("int8")
        return out

    # ---- public prediction -------------------------------------------
    def predict(
        self,
        task: str,
        scenario: str | None = None,
        threshold: float | None = None,
        limit: int = 20,
        cell_id: str | None = None,
        slice_id: str | None = None,
        only_anomaly: bool = True,
    ) -> dict:
        self._check_task(task)
        scenario = scenario or DEFAULT_SCENARIO[task]
        if scenario not in set(self.scenario_names()):
            raise NWDAFError(
                f"scenario không hợp lệ: {scenario!r}; có: {', '.join(self.scenario_names())}"
            )
        limit = max(1, min(int(limit), 100))
        model, meta = self._model(task)
        feats = meta.get("feature_columns") or []
        df = self._filter(self._frame(task, scenario), cell_id, slice_id)

        if task in {"anomaly", "sla"}:
            if task == "sla":
                df = self._sla_frame(df)
            missing = [c for c in feats if c not in df.columns]
            if missing:
                raise NWDAFError(f"thiếu feature {missing[:8]} trong cache")
            prob = model.predict_proba(df[feats])[:, 1]
            thr = float(threshold if threshold is not None else meta.get("threshold", 0.5))
            out = df[META_COLS].copy()
            if task == "anomaly":
                out["y_true"] = df["is_anomaly"].astype(int)
            elif "sla_violation_next" in df.columns:
                out["y_true"] = df["sla_violation_next"].astype(int)
            out["y_prob"] = prob
            out["y_pred"] = (prob >= thr).astype(int)
            pred = out.sort_values("y_prob", ascending=False)
            summary = {
                "task": task,
                "scenario": scenario,
                "threshold": _round(thr, 8),
                "rows": int(len(out)),
                "alerts": int(out["y_pred"].sum()),
                "alert_rate": _round(out["y_pred"].mean(), 6),
                "mean_prob": _round(np.mean(prob), 6),
                "p95_prob": _round(np.quantile(prob, 0.95), 6),
            }
            if "y_true" in out.columns:
                summary["positive_labels"] = int(out["y_true"].sum())
            return {
                "task": task,
                "scenario": scenario,
                "summary": summary,
                "series": self._summary_series(out, "y_prob", "prob"),
                "rows": _records(pred.head(limit)),
                "row_count": int(len(out)),
                "filters": {"cell_id": cell_id or "", "slice_id": slice_id or ""},
            }

        if task == "forecast":
            missing = [c for c in feats if c not in df.columns]
            if missing:
                raise NWDAFError(f"thiếu feature {missing[:8]} trong cache")
            pred = model.predict(df[feats])
            out = df[[
                "run_id", "scenario", "bucket", "cell_id", "slice_id", "prb_next",
            ]].copy()
            out["y_true"] = out["prb_next"]
            out["y_pred"] = pred
            out["abs_error"] = (out["y_true"] - out["y_pred"]).abs()
            y = out["y_true"].to_numpy(dtype=float)
            p = out["y_pred"].to_numpy(dtype=float)
            mae = float(np.mean(np.abs(y - p)))
            rmse = float(np.sqrt(np.mean((y - p) ** 2)))
            denom = float(np.sum((y - y.mean()) ** 2))
            r2 = 1.0 - float(np.sum((y - p) ** 2)) / denom if denom > 0 else 0.0
            return {
                "task": "forecast",
                "scenario": scenario,
                "summary": {
                    "task": "forecast",
                    "scenario": scenario,
                    "rows": int(len(out)),
                    "mae": _round(mae, 5),
                    "rmse": _round(rmse, 5),
                    "r2": _round(r2, 5),
                    "mean_actual": _round(y.mean(), 5),
                    "mean_pred": _round(p.mean(), 5),
                },
                "series": self._summary_series(
                    out.assign(actual=out["y_true"], predicted=out["y_pred"]),
                    "actual", "actual",
                ),
                "rows": _records(out.sort_values("abs_error", ascending=False).head(limit)),
                "row_count": int(len(out)),
                "filters": {"cell_id": cell_id or "", "slice_id": slice_id or ""},
            }

        # root cause
        if only_anomaly and "label_type" in df.columns:
            df = df[df["label_type"] == "anomaly"].copy()
        if df.empty:
            return {
                "task": "rootcause",
                "scenario": scenario,
                "summary": {
                    "task": "rootcause", "scenario": scenario, "rows": 0,
                    "classes": [], "distribution": {},
                },
                "series": [],
                "rows": [],
                "row_count": 0,
                "filters": {"cell_id": cell_id or "", "slice_id": slice_id or ""},
            }
        missing = [c for c in feats if c not in df.columns]
        if missing:
            raise NWDAFError(f"thiếu feature {missing[:8]} trong cache")
        pred = model.predict(df[feats])
        prob = model.predict_proba(df[feats])
        out = df[[
            "run_id", "scenario", "bucket", "cell_id", "slice_id",
            "label_type", "anomaly_type", "incident_ids",
        ]].copy()
        out["y_pred"] = pred
        out["y_prob_max"] = prob.max(axis=1)
        classes = [str(c) for c in getattr(model, "classes_", [])]
        for i, c in enumerate(classes):
            out[f"y_prob_{c}"] = prob[:, i]
        distribution = out["y_pred"].astype(str).value_counts().to_dict()
        summary = {
            "task": "rootcause",
            "scenario": scenario,
            "rows": int(len(out)),
            "classes": classes,
            "distribution": {str(k): int(v) for k, v in distribution.items()},
        }
        if "anomaly_type" in out.columns:
            truth = out["anomaly_type"].astype(str)
            known = truth[truth.isin(classes)]
            if len(known):
                summary["label_accuracy"] = _round(float((known == out.loc[known.index, "y_pred"].astype(str)).mean()), 5)
        return {
            "task": "rootcause",
            "scenario": scenario,
            "summary": summary,
            "series": [],
            "rows": _records(out.sort_values("y_prob_max", ascending=False).head(limit)),
            "row_count": int(len(out)),
            "filters": {"cell_id": cell_id or "", "slice_id": slice_id or ""},
        }


_ENGINE: NWDAFEngine | None = None
_ENGINE_LOCK = threading.Lock()


def engine() -> NWDAFEngine:
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = NWDAFEngine(
                    max_cached_frames=int(CFG.get("NWDAF_CACHE_MAX_FRAMES", 1)),
                )
    return _ENGINE
