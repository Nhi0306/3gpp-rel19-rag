#!/usr/bin/env python3
"""Kiem tra output cua NWDAF synthetic-data simulator.

Vi du:
    python scripts/nwdaf_validate.py --dir Rel-19/nwdaf-sim/runs/<run_id>
    python scripts/nwdaf_validate.py --root Rel-19/nwdaf-sim/runs
    python scripts/nwdaf_validate.py --dir runs/x --skip-hash
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REQUIRED_FILES = {
    "cells.parquet",
    "slices.parquet",
    "ues.parquet",
    "nfs.parquet",
    "cell_slice_kpi_1min.parquet",
    "nf_kpi_1min.parquet",
    "events.parquet",
    "nwdaf_analytics_5min.parquet",
    "labels_5min.parquet",
    "incidents.parquet",
}

ANALYTIC_SCOPES = {
    "SLICE_LOAD": "cell_slice",
    "QOS_SUSTAINABILITY": "cell_slice",
    "PDU_SESSION": "cell_slice",
    "ABNORMAL_BEHAVIOUR": "cell_slice",
    "NETWORK_PERFORMANCE": "cell",
    "HANDOVER": "cell",
    "UE_MOBILITY": "cell",
    "ENERGY_EFFICIENCY": "cell",
    "CONGESTION": "cell",
    "NF_LOAD": "nf",
}
CATEGORIES = {
    "low", "medium", "high", "critical",
    "normal", "abnormal", "suspicious",
    "met", "at_risk", "violated",
    "excellent", "good", "fair", "poor",
}
SEVERITIES = {"none", "low", "medium", "high", "critical"}
LABEL_TYPES = {"normal", "context", "anomaly"}
ANOMALY_TYPES = {
    "none", "busy_hour", "flash_crowd", "urllc_sla",
    "nf_overload", "handover_storm",
}

KPI_NUMERIC = [
    "active_ues", "rrc_connected_ues", "pdu_sessions",
    "ul_prb_usage_pct", "dl_prb_usage_pct", "prb_util_pct",
    "ul_throughput_mbps", "dl_throughput_mbps",
    "ul_latency_ms", "dl_latency_ms", "packet_loss_pct", "jitter_ms",
    "ul_bler_pct", "dl_bler_pct", "handover_attempts", "handover_success",
    "handover_failures", "rlf_count", "pdu_session_estab_attempts",
    "pdu_session_estab_success", "cpu_usage_pct", "memory_usage_pct",
    "backhaul_util_pct", "energy_watt", "latency_budget_ms",
    "reliability_target",
]
NF_NUMERIC = [
    "cpu_usage_pct", "memory_usage_pct", "queue_depth", "request_rate",
    "session_setup_attempts", "session_setup_success", "latency_ms",
]
EVENT_REQUIRED = [
    "event_id", "timestamp", "event_type", "scope_type", "scope_id",
    "cell_id", "slice_id", "ue_id", "nf_id", "severity", "value",
    "details", "incident_id",
]
INCIDENT_REQUIRED = [
    "incident_id", "scenario", "anomaly_type", "label_type", "start_time",
    "end_time", "duration_min", "cell_ids", "slice_ids", "nf_ids", "severity",
    "description", "expected_analytics",
]


def _sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _iter_batches(path: Path, columns: list[str], batch_size: int = 200_000):
    pf = pq.ParquetFile(path)
    available = set(pf.schema_arrow.names)
    use = [c for c in columns if c in available]
    for batch in pf.iter_batches(batch_size=batch_size, columns=use):
        yield batch.to_pandas()


class Validator:
    def __init__(self, path: Path, skip_hash: bool = False):
        self.path = Path(path)
        self.skip_hash = skip_hash
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.manifest: dict = {}

    def fail(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def _check_required_columns(self, name: str, df: pd.DataFrame,
                                required: list[str]) -> bool:
        missing = [c for c in required if c not in df.columns]
        if missing:
            self.fail(f"{name}: thieu cot {missing}")
            return False
        return True

    def _check_no_null(self, name: str, df: pd.DataFrame,
                       columns: list[str]) -> None:
        cols = [c for c in columns if c in df.columns]
        bad = [c for c in cols if df[c].isna().any()]
        if bad:
            self.fail(f"{name}: cot co NaN/null {bad}")

    def _check_time(self, name: str, df: pd.DataFrame,
                    start: pd.Timestamp, end: pd.Timestamp,
                    every_minutes: int = 1) -> None:
        if df.empty:
            return
        ts = pd.to_datetime(df["timestamp"], utc=True)
        if ts.min() < start or ts.max() >= end:
            self.fail(f"{name}: timestamp ngoai khoang [{start}, {end})")
        if every_minutes > 0:
            sec = ts.dt.second.to_numpy()
            minute = ts.dt.minute.to_numpy()
            if (sec != 0).any() or (minute % every_minutes != 0).any():
                self.fail(f"{name}: timestamp khong dung boi so {every_minutes} phut")

    def _check_ranges(self, name: str, df: pd.DataFrame,
                      ranges: dict[str, tuple[float | None, float | None]]) -> None:
        for col, (low, high) in ranges.items():
            if col not in df.columns or df.empty:
                continue
            values = pd.to_numeric(df[col], errors="coerce")
            if values.isna().any():
                self.fail(f"{name}: {col} co gia tri khong phai so")
                continue
            if low is not None and (values < low).any():
                self.fail(f"{name}: {col} < {low}")
            if high is not None and (values > high).any():
                self.fail(f"{name}: {col} > {high}")

    def validate_manifest(self) -> bool:
        mf_path = self.path / "manifest.json"
        if not mf_path.exists():
            self.fail("thieu manifest.json")
            return False
        try:
            m = json.loads(mf_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            self.fail(f"manifest.json khong doc duoc: {exc}")
            return False
        self.manifest = m
        for key in ("schema_version", "seed", "profile", "scenario",
                    "start_time", "end_time", "duration_days", "counts",
                    "files", "config"):
            if key not in m:
                self.fail(f"manifest: thieu key {key}")
        if m.get("config", {}).get("synthetic") is not True:
            self.fail("manifest: config.synthetic phai la true")
        if m.get("config", {}).get("contains_real_subscriber_data") is not False:
            self.fail("manifest: contains_real_subscriber_data phai la false")

        names = {f.get("name") for f in m.get("files", [])}
        missing = REQUIRED_FILES - names
        extra = names - REQUIRED_FILES
        if missing:
            self.fail(f"manifest: thieu file {sorted(missing)}")
        if extra:
            self.warn(f"manifest: co file la {sorted(extra)}")

        for info in m.get("files", []):
            name = info.get("name", "")
            fp = self.path / name
            if not fp.exists():
                self.fail(f"manifest: file khong ton tai {name}")
                continue
            pf = pq.ParquetFile(fp)
            rows = int(pf.metadata.num_rows)
            if rows != int(info.get("rows", -1)):
                self.fail(f"manifest: row count sai cho {name}: {rows} != {info.get('rows')}")
            if list(pf.schema_arrow.names) != list(info.get("columns", [])):
                self.fail(f"manifest: columns sai cho {name}")
            if not self.skip_hash:
                actual = _sha256(fp)
                if actual != info.get("sha256"):
                    self.fail(f"manifest: SHA256 sai cho {name}")
        return True

    def _manifest_times(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        start = pd.Timestamp(self.manifest["start_time"])
        end = pd.Timestamp(self.manifest["end_time"])
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        else:
            start = start.tz_convert("UTC")
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        else:
            end = end.tz_convert("UTC")
        return start, end

    def validate_static(self) -> tuple[set[str], set[str], set[str], set[str]]:
        cells = pd.read_parquet(self.path / "cells.parquet")
        slices = pd.read_parquet(self.path / "slices.parquet")
        ues = pd.read_parquet(self.path / "ues.parquet")
        nfs = pd.read_parquet(self.path / "nfs.parquet")
        cell_ids = set(cells.get("cell_id", pd.Series(dtype=str)))
        slice_ids = set(slices.get("slice_id", pd.Series(dtype=str)))
        ue_ids = set(ues.get("ue_id", pd.Series(dtype=str)))
        nf_ids = set(nfs.get("nf_id", pd.Series(dtype=str)))

        if len(cells) != 21:
            self.fail(f"cells: can 21, co {len(cells)}")
        if len(slices) != 3:
            self.fail(f"slices: can 3, co {len(slices)}")
        if len(ues) != 1000:
            self.fail(f"ues: can 1000, co {len(ues)}")
        if len(nfs) != 13:
            self.fail(f"nfs: can 13, co {len(nfs)}")
        for name, df, key in (
            ("cells", cells, "cell_id"), ("slices", slices, "slice_id"),
            ("ues", ues, "ue_id"), ("nfs", nfs, "nf_id"),
        ):
            if key not in df.columns:
                self.fail(f"{name}: thieu {key}")
            elif df[key].duplicated().any():
                self.fail(f"{name}: {key} bi trung")
            self._check_no_null(name, df, list(df.columns))
        if "home_cell_id" in ues.columns:
            bad = set(ues["home_cell_id"]) - cell_ids
            if bad:
                self.fail(f"ues: home_cell_id khong ton tai {sorted(bad)[:5]}")
        if "slice_id" in ues.columns:
            bad = set(ues["slice_id"]) - slice_ids
            if bad:
                self.fail(f"ues: slice_id khong ton tai {sorted(bad)[:5]}")
        return cell_ids, slice_ids, ue_ids, nf_ids

    def validate_kpi(self, cell_ids: set[str], slice_ids: set[str],
                     start: pd.Timestamp, end: pd.Timestamp) -> None:
        path = self.path / "cell_slice_kpi_1min.parquet"
        days = int(self.manifest["duration_days"])
        expected = days * 24 * 60 * 21 * 3
        rows = pq.ParquetFile(path).metadata.num_rows
        if rows != expected:
            self.fail(f"kpi: can {expected} dong, co {rows}")
        cols = ["timestamp", "cell_id", "slice_id", "cell_available",
                "outage_flag", *KPI_NUMERIC]
        missing = set(cols) - set(pq.ParquetFile(path).schema_arrow.names)
        if missing:
            self.fail(f"kpi: thieu cot {sorted(missing)}")
            return
        for chunk in _iter_batches(path, cols):
            self._check_no_null("kpi", chunk, cols)
            self._check_time("kpi", chunk, start, end, 1)
            self._check_ranges("kpi", chunk, {
                "active_ues": (0, None),
                "rrc_connected_ues": (0, None),
                "pdu_sessions": (0, None),
                "ul_prb_usage_pct": (0, 100),
                "dl_prb_usage_pct": (0, 100),
                "prb_util_pct": (0, 100),
                "ul_latency_ms": (0, None),
                "dl_latency_ms": (0, None),
                "packet_loss_pct": (0, 100),
                "jitter_ms": (0, None),
                "ul_bler_pct": (0, 50),
                "dl_bler_pct": (0, 50),
                "cpu_usage_pct": (0, 100),
                "memory_usage_pct": (0, 100),
                "backhaul_util_pct": (0, 100),
                "energy_watt": (0, None),
                "reliability_target": (0, 100),
            })
            if (chunk["handover_success"] > chunk["handover_attempts"]).any():
                self.fail("kpi: handover_success > handover_attempts")
            if (chunk["pdu_session_estab_success"] > chunk["pdu_session_estab_attempts"]).any():
                self.fail("kpi: pdu_session_estab_success > attempts")
            if not np.array_equal(
                chunk["outage_flag"].to_numpy(),
                (~chunk["cell_available"].astype(bool)).astype(chunk["outage_flag"].dtype),
            ):
                self.fail("kpi: outage_flag khong bang nghich dao cell_available")
            bad_cells = set(chunk["cell_id"]) - cell_ids
            bad_slices = set(chunk["slice_id"]) - slice_ids
            if bad_cells:
                self.fail(f"kpi: cell_id la {sorted(bad_cells)[:5]}")
            if bad_slices:
                self.fail(f"kpi: slice_id la {sorted(bad_slices)[:5]}")
        keys = pd.read_parquet(path, columns=["timestamp", "cell_id", "slice_id"])
        if keys.duplicated().any():
            self.fail("kpi: khoa (timestamp, cell_id, slice_id) bi trung")

    def validate_nf(self, nf_ids: set[str],
                    start: pd.Timestamp, end: pd.Timestamp) -> None:
        path = self.path / "nf_kpi_1min.parquet"
        days = int(self.manifest["duration_days"])
        expected = days * 24 * 60 * 13
        rows = pq.ParquetFile(path).metadata.num_rows
        if rows != expected:
            self.fail(f"nf_kpi: can {expected} dong, co {rows}")
        cols = ["timestamp", "nf_id", "availability", *NF_NUMERIC]
        missing = set(cols) - set(pq.ParquetFile(path).schema_arrow.names)
        if missing:
            self.fail(f"nf_kpi: thieu cot {sorted(missing)}")
            return
        for chunk in _iter_batches(path, cols):
            self._check_no_null("nf_kpi", chunk, cols)
            self._check_time("nf_kpi", chunk, start, end, 1)
            self._check_ranges("nf_kpi", chunk, {
                "cpu_usage_pct": (0, 100),
                "memory_usage_pct": (0, 100),
                "queue_depth": (0, None),
                "request_rate": (0, None),
                "session_setup_attempts": (0, None),
                "session_setup_success": (0, None),
                "latency_ms": (0, None),
            })
            if (chunk["session_setup_success"] > chunk["session_setup_attempts"]).any():
                self.fail("nf_kpi: session_setup_success > attempts")
            bad = set(chunk["nf_id"]) - nf_ids
            if bad:
                self.fail(f"nf_kpi: nf_id la {sorted(bad)[:5]}")
        keys = pd.read_parquet(path, columns=["timestamp", "nf_id"])
        if keys.duplicated().any():
            self.fail("nf_kpi: khoa (timestamp, nf_id) bi trung")

    def validate_events(self, start: pd.Timestamp, end: pd.Timestamp,
                        incident_ids: set[str]) -> None:
        path = self.path / "events.parquet"
        df = pd.read_parquet(path)
        if not self._check_required_columns("events", df, EVENT_REQUIRED):
            return
        self._check_no_null("events", df, [
            "event_id", "timestamp", "event_type", "scope_type",
            "scope_id", "severity",
        ])
        if df["event_id"].duplicated().any():
            self.fail("events: event_id bi trung")
        if not set(df["severity"]).issubset(SEVERITIES):
            self.fail("events: severity khong hop le")
        self._check_time("events", df, start, end, 0)
        bad = set(df.loc[df["incident_id"] != "", "incident_id"]) - incident_ids
        if bad:
            self.fail(f"events: incident_id khong ton tai {sorted(bad)[:5]}")

    def validate_incidents(self, cell_ids: set[str], slice_ids: set[str],
                           nf_ids: set[str], start: pd.Timestamp,
                           end: pd.Timestamp) -> set[str]:
        path = self.path / "incidents.parquet"
        df = pd.read_parquet(path)
        if not self._check_required_columns("incidents", df, INCIDENT_REQUIRED):
            return set()
        ids = set(df["incident_id"]) if "incident_id" in df.columns else set()
        if df["incident_id"].duplicated().any():
            self.fail("incidents: incident_id bi trung")
        for row in df.itertuples():
            if not (start <= row.start_time < row.end_time <= end):
                self.fail(f"incidents: cua so sai {row.incident_id}")
            dur = (row.end_time - row.start_time).total_seconds() / 60.0
            if abs(float(row.duration_min) - dur) > 1e-6:
                self.fail(f"incidents: duration_min sai {row.incident_id}")
            if row.label_type not in {"anomaly", "context"}:
                self.fail(f"incidents: label_type sai {row.incident_id}")
            if row.severity not in SEVERITIES:
                self.fail(f"incidents: severity sai {row.incident_id}")
            for raw, allowed in (
                (row.cell_ids, cell_ids), (row.slice_ids, slice_ids),
                (row.nf_ids, nf_ids),
            ):
                parts = {p for p in str(raw).split(",") if p}
                bad = parts - allowed
                if bad:
                    self.fail(f"incidents: id la trong {row.incident_id}: {sorted(bad)[:5]}")
            for analytic in str(row.expected_analytics).split(","):
                if analytic and analytic not in ANALYTIC_SCOPES:
                    self.fail(f"incidents: analytic la {analytic}")
        return ids

    def validate_analytics(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        path = self.path / "nwdaf_analytics_5min.parquet"
        days = int(self.manifest["duration_days"])
        expected = days * 288 * (4 * 63 + 5 * 21 + 13)
        rows = pq.ParquetFile(path).metadata.num_rows
        if rows != expected:
            self.fail(f"analytics: can {expected} dong, co {rows}")
        cols = [
            "timestamp", "analytic_id", "scope_type", "scope_id",
            "cell_id", "slice_id", "nf_id", "value", "category",
            "confidence", "trend", "sla_met", "anomaly_score", "severity",
            "prediction_horizon_min", "details",
        ]
        missing = set(cols) - set(pq.ParquetFile(path).schema_arrow.names)
        if missing:
            self.fail(f"analytics: thieu cot {sorted(missing)}")
            return
        for chunk in _iter_batches(path, cols):
            self._check_no_null("analytics", chunk, [
                "timestamp", "analytic_id", "scope_type", "scope_id",
                "value", "category", "confidence", "anomaly_score",
                "severity", "prediction_horizon_min",
            ])
            self._check_time("analytics", chunk, start, end, 5)
            self._check_ranges("analytics", chunk, {
                "value": (None, None),
                "confidence": (0, 1),
                "anomaly_score": (0, 1),
                "prediction_horizon_min": (1, None),
            })
            if not np.isfinite(chunk["value"].to_numpy(dtype=float)).all():
                self.fail("analytics: value co inf/NaN")
            if not set(chunk["category"]).issubset(CATEGORIES):
                self.fail("analytics: category khong hop le")
            if not set(chunk["severity"]).issubset(SEVERITIES):
                self.fail("analytics: severity khong hop le")
            if not set(chunk["scope_type"]).issubset({"cell_slice", "cell", "nf"}):
                self.fail("analytics: scope_type khong hop le")
            for analytic, scope in ANALYTIC_SCOPES.items():
                sub = chunk[chunk["analytic_id"] == analytic]
                if not sub.empty and set(sub["scope_type"]) != {scope}:
                    self.fail(f"analytics: scope sai cho {analytic}")
        keys = pd.read_parquet(path, columns=[
            "timestamp", "analytic_id", "scope_type", "scope_id",
        ])
        if keys.duplicated().any():
            self.fail("analytics: khoa (timestamp, analytic_id, scope_type, scope_id) bi trung")
        ids = set(pd.read_parquet(path, columns=["analytic_id"])["analytic_id"])
        if ids != set(ANALYTIC_SCOPES):
            self.fail(f"analytics: thieu/thua analytic_id {sorted(ids ^ set(ANALYTIC_SCOPES))}")

    def validate_labels(self, start: pd.Timestamp, end: pd.Timestamp,
                        incident_ids: set[str]) -> None:
        path = self.path / "labels_5min.parquet"
        days = int(self.manifest["duration_days"])
        expected = days * 288 * (63 + 13)
        rows = pq.ParquetFile(path).metadata.num_rows
        if rows != expected:
            self.fail(f"labels: can {expected} dong, co {rows}")
        df = pd.read_parquet(path)
        cols = [
            "timestamp", "scope_type", "scope_id", "cell_id", "slice_id",
            "nf_id", "is_anomaly", "label_type", "anomaly_type", "incident_id",
            "incident_ids", "severity", "root_cause",
        ]
        if not self._check_required_columns("labels", df, cols):
            return
        self._check_no_null("labels", df, [
            "timestamp", "scope_type", "scope_id", "is_anomaly",
            "label_type", "anomaly_type", "severity", "root_cause",
        ])
        self._check_time("labels", df, start, end, 5)
        if df.duplicated(["timestamp", "scope_type", "scope_id"]).any():
            self.fail("labels: khoa (timestamp, scope_type, scope_id) bi trung")
        if not set(df["scope_type"]).issubset({"cell_slice", "nf"}):
            self.fail("labels: scope_type khong hop le")
        if not set(df["label_type"]).issubset(LABEL_TYPES):
            self.fail("labels: label_type khong hop le")
        if not set(df["anomaly_type"]).issubset(ANOMALY_TYPES):
            self.fail("labels: anomaly_type khong hop le")
        if not set(df["severity"]).issubset(SEVERITIES):
            self.fail("labels: severity khong hop le")
        if (df["is_anomaly"].astype(bool) != (df["label_type"] == "anomaly")).any():
            self.fail("labels: is_anomaly khong khop label_type")
        if (df["label_type"] == "context").any():
            ctx = df[df["label_type"] == "context"]
            if set(ctx["anomaly_type"]) != {"busy_hour"}:
                self.fail("labels: context phai la busy_hour")
        normal = df[df["label_type"] == "normal"]
        if not normal.empty:
            if (normal["anomaly_type"] != "none").any() or (normal["incident_ids"] != "").any():
                self.fail("labels: normal phai co anomaly_type=none va incident_ids rong")
        abnormal = df[df["label_type"] != "normal"]
        if not abnormal.empty:
            if (abnormal["anomaly_type"] == "none").any() or (abnormal["incident_ids"] == "").any():
                self.fail("labels: label bat thuong phai co anomaly_type va incident_ids")
            bad = set(abnormal["incident_id"]) - incident_ids
            if bad:
                self.fail(f"labels: incident_id khong ton tai {sorted(bad)[:5]}")
        for scope, id_col in (("cell_slice", "scope_id"), ("nf", "scope_id")):
            sub = df[df["scope_type"] == scope]
            if sub.empty:
                continue
            if scope == "cell_slice" and not sub["scope_id"].str.contains(":").all():
                self.fail("labels: scope_id cell_slice phai co dang cell:slice")
            if scope == "nf" and (sub["nf_id"] == "").any():
                self.fail("labels: scope nf phai co nf_id")

    def validate(self) -> bool:
        if not self.path.is_dir():
            self.fail(f"khong phai thu muc: {self.path}")
            return False
        if not self.validate_manifest():
            return False
        start, end = self._manifest_times()
        cell_ids, slice_ids, _ue_ids, nf_ids = self.validate_static()
        incident_ids = self.validate_incidents(
            cell_ids, slice_ids, nf_ids, start, end,
        )
        self.validate_kpi(cell_ids, slice_ids, start, end)
        self.validate_nf(nf_ids, start, end)
        self.validate_events(start, end, incident_ids)
        self.validate_analytics(start, end)
        self.validate_labels(start, end, incident_ids)
        return not self.errors


def _print_result(v: Validator) -> None:
    print(f"\nVALIDATE {v.path}")
    for w in v.warnings:
        print(f"  WARN  {w}")
    for e in v.errors[:50]:
        print(f"  FAIL  {e}")
    if len(v.errors) > 50:
        print(f"  ... va {len(v.errors) - 50} loi khac")
    if v.errors:
        print(f"  KET QUA: FAIL ({len(v.errors)} loi)")
    else:
        m = v.manifest
        print(f"  KET QUA: OK  scenario={m.get('scenario')}  "
              f"profile={m.get('profile')}  days={m.get('duration_days')}  "
              f"seed={m.get('seed')}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Kiem tra output NWDAF simulator.")
    p.add_argument("--dir", type=Path, nargs="+", help="thu muc output can kiem tra")
    p.add_argument("--root", type=Path, help="kiem tra moi run trong thu muc root")
    p.add_argument("--skip-hash", action="store_true",
                   help="bo qua SHA256 de kiem tra nhanh")
    args = p.parse_args(argv)

    dirs: list[Path] = []
    if args.dir:
        dirs.extend(args.dir)
    if args.root:
        if not args.root.is_dir():
            print(f"root khong ton tai: {args.root}", file=sys.stderr)
            return 2
        dirs.extend(sorted(
            p for p in args.root.iterdir()
            if p.is_dir() and (p / "manifest.json").exists()
        ))
    if not dirs:
        print("can --dir hoac --root co it nhat mot run", file=sys.stderr)
        return 2

    failed = 0
    for d in dirs:
        v = Validator(d, skip_hash=args.skip_hash)
        ok = v.validate()
        _print_result(v)
        if not ok:
            failed += 1
    print(f"\nTONG KET: {len(dirs) - failed}/{len(dirs)} run OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
