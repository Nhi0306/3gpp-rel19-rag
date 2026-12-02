"""Dan xuat NWDAF analytics 5 phut va ground-truth labels."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from nwdaf.common import severity_from_category
from nwdaf.model import NF, SEVERITY_RANK, Cell, Incident, Slice

ANALYTIC_COLUMNS = [
    "timestamp", "analytic_id", "scope_type", "scope_id",
    "cell_id", "slice_id", "nf_id", "value", "category",
    "confidence", "trend", "sla_met", "anomaly_score", "severity",
    "prediction_horizon_min", "details",
]

LABEL_COLUMNS = [
    "timestamp", "scope_type", "scope_id", "cell_id", "slice_id", "nf_id",
    "is_anomaly", "label_type", "anomaly_type", "incident_id", "incident_ids",
    "severity", "root_cause",
]


def _trend(first: pd.Series, last: pd.Series, rel: float = 0.08) -> np.ndarray:
    f = first.to_numpy(dtype=float)
    l = last.to_numpy(dtype=float)
    denom = np.maximum(np.abs(f), 1.0)
    return np.where(
        (l - f) / denom > rel, "up",
        np.where((l - f) / denom < -rel, "down", "stable"),
    )


def _frame(base: pd.DataFrame, analytic_id: str, scope_type: str,
           scope_id: np.ndarray, value: np.ndarray, category: np.ndarray,
           *, cell: np.ndarray | None = None, slice_id: np.ndarray | None = None,
           nf: np.ndarray | None = None, trend: np.ndarray | str = "stable",
           sla_met: np.ndarray | bool = False,
           anomaly_score: np.ndarray | float = 0.0,
           confidence: float = 0.95,
           details: list[str] | None = None) -> pd.DataFrame:
    n = len(base)
    if isinstance(trend, str):
        trend = np.full(n, trend, dtype=object)
    else:
        trend = np.asarray(trend, dtype=object)
    if isinstance(sla_met, bool):
        sla_met = np.full(n, sla_met, dtype=bool)
    else:
        sla_met = np.asarray(sla_met, dtype=bool)
    if np.isscalar(anomaly_score):
        anomaly_score = np.full(n, float(anomaly_score), dtype=float)
    else:
        anomaly_score = np.asarray(anomaly_score, dtype=float)
    if details is None:
        details = [""] * n
    value = np.asarray(value, dtype=float)
    category = np.asarray(category, dtype=object)
    severity = np.array([severity_from_category(c) for c in category], dtype=object)
    return pd.DataFrame({
        "timestamp": base["bucket"].to_numpy(),
        "analytic_id": np.full(n, analytic_id, dtype=object),
        "scope_type": np.full(n, scope_type, dtype=object),
        "scope_id": scope_id,
        "cell_id": cell if cell is not None else np.full(n, "", dtype=object),
        "slice_id": slice_id if slice_id is not None else np.full(n, "", dtype=object),
        "nf_id": nf if nf is not None else np.full(n, "", dtype=object),
        "value": np.round(value, 4),
        "category": category,
        "confidence": np.round(np.full(n, confidence, dtype=float), 3),
        "trend": trend,
        "sla_met": sla_met,
        "anomaly_score": np.round(anomaly_score, 4),
        "severity": severity,
        "prediction_horizon_min": np.full(n, 5, dtype=np.int32),
        "details": details,
    })[ANALYTIC_COLUMNS]


def build_analytics(kpi: pd.DataFrame, nf_kpi: pd.DataFrame,
                    slices: list[Slice]) -> pd.DataFrame:
    kpi = kpi.copy()
    kpi["bucket"] = kpi["timestamp"].dt.floor("5min")
    budgets = {s.slice_id: s.latency_budget_ms for s in slices}
    frames: list[pd.DataFrame] = []

    g = kpi.groupby(["bucket", "cell_id", "slice_id"], sort=False).agg(
        mean_prb=("prb_util_pct", "mean"),
        max_prb=("prb_util_pct", "max"),
        max_dl=("dl_latency_ms", "max"),
        max_ul=("ul_latency_ms", "max"),
        mean_loss=("packet_loss_pct", "mean"),
        max_loss=("packet_loss_pct", "max"),
        mean_pdu=("pdu_sessions", "mean"),
        first_pdu=("pdu_sessions", "first"),
        last_pdu=("pdu_sessions", "last"),
        mean_active=("active_ues", "mean"),
        ho_att=("handover_attempts", "sum"),
        ho_succ=("handover_success", "sum"),
    ).reset_index()
    g["budget"] = g["slice_id"].map(budgets).astype(float)
    g["max_lat"] = g[["max_dl", "max_ul"]].max(axis=1)
    scope_cs = g["cell_id"] + ":" + g["slice_id"]

    load_cat = np.select(
        [g["mean_prb"] >= 90, g["mean_prb"] >= 70, g["mean_prb"] >= 40],
        ["critical", "high", "medium"], default="low",
    )
    load_score = np.clip((g["mean_prb"] - 40.0) / 50.0, 0.0, 1.0)
    frames.append(_frame(
        g, "SLICE_LOAD", "cell_slice", scope_cs.to_numpy(),
        g["mean_prb"].to_numpy(), load_cat,
        cell=g["cell_id"].to_numpy(), slice_id=g["slice_id"].to_numpy(),
        trend=_trend(g["first_pdu"], g["last_pdu"]),
        anomaly_score=load_score,
        details=[
            f'{{"mean_prb":{a:.2f},"max_prb":{b:.2f},"active_ues":{c:.1f}}}'
            for a, b, c in zip(g["mean_prb"], g["max_prb"], g["mean_active"])
        ],
    ))

    margin = g["budget"] - g["max_lat"]
    qos_cat = np.select(
        [margin >= 0.20 * g["budget"], margin >= 0.0],
        ["met", "at_risk"], default="violated",
    )
    qos_score = np.clip(-margin / np.maximum(g["budget"], 1.0), 0.0, 1.0)
    frames.append(_frame(
        g, "QOS_SUSTAINABILITY", "cell_slice", scope_cs.to_numpy(),
        margin.to_numpy(), qos_cat,
        cell=g["cell_id"].to_numpy(), slice_id=g["slice_id"].to_numpy(),
        sla_met=(margin >= 0).to_numpy(),
        anomaly_score=qos_score,
        details=[
            f'{{"max_latency_ms":{a:.2f},"budget_ms":{b:.1f},"margin_ms":{c:.2f}}}'
            for a, b, c in zip(g["max_lat"], g["budget"], margin)
        ],
    ))

    pdu_cat = np.select(
        [g["mean_pdu"] >= 300, g["mean_pdu"] >= 100, g["mean_pdu"] < 20],
        ["critical", "high", "low"], default="medium",
    )
    frames.append(_frame(
        g, "PDU_SESSION", "cell_slice", scope_cs.to_numpy(),
        g["mean_pdu"].to_numpy(), pdu_cat,
        cell=g["cell_id"].to_numpy(), slice_id=g["slice_id"].to_numpy(),
        trend=_trend(g["first_pdu"], g["last_pdu"]),
        details=[
            f'{{"mean_sessions":{a:.2f},"first":{b:.0f},"last":{c:.0f}}}'
            for a, b, c in zip(g["mean_pdu"], g["first_pdu"], g["last_pdu"])
        ],
    ))

    loss_score = np.clip(g["max_loss"] / 3.0, 0.0, 1.0)
    abnormal = np.maximum.reduce([load_score, qos_score, loss_score])
    abnormal_cat = np.select(
        [abnormal >= 0.50, abnormal >= 0.20],
        ["abnormal", "suspicious"], default="normal",
    )
    frames.append(_frame(
        g, "ABNORMAL_BEHAVIOUR", "cell_slice", scope_cs.to_numpy(),
        abnormal, abnormal_cat,
        cell=g["cell_id"].to_numpy(), slice_id=g["slice_id"].to_numpy(),
        anomaly_score=abnormal,
        details=[
            f'{{"load_score":{a:.3f},"latency_score":{b:.3f},"loss_score":{c:.3f}}}'
            for a, b, c in zip(load_score, qos_score, loss_score)
        ],
    ))

    c = kpi.groupby(["bucket", "cell_id"], sort=False).agg(
        dl_mbps=("dl_throughput_mbps", "sum"),
        ul_mbps=("ul_throughput_mbps", "sum"),
        mean_prb=("prb_util_pct", "mean"),
        max_lat=("dl_latency_ms", "max"),
        mean_loss=("packet_loss_pct", "mean"),
        active=("active_ues", "sum"),
        ho_att=("handover_attempts", "sum"),
        ho_succ=("handover_success", "sum"),
        rlf=("rlf_count", "sum"),
        energy=("energy_watt", "mean"),
        backhaul=("backhaul_util_pct", "mean"),
    ).reset_index()
    ho_success = np.where(
        c["ho_att"] > 0, c["ho_succ"] / c["ho_att"] * 100.0, 100.0,
    )
    perf_score = (
        100.0
        - np.clip(c["mean_prb"] - 60.0, 0, None) * 0.5
        - np.clip(c["mean_loss"] * 5.0, 0, 30)
        - np.clip((c["max_lat"] - 50.0) / 10.0, 0, 20)
        - np.clip((99.0 - ho_success) * 2.0, 0, 30)
        - np.clip(c["rlf"] * 2.0, 0, 10)
    ).clip(0, 100)
    perf_cat = np.select(
        [perf_score >= 85, perf_score >= 70, perf_score >= 50],
        ["excellent", "good", "fair"], default="poor",
    )
    frames.append(_frame(
        c, "NETWORK_PERFORMANCE", "cell", c["cell_id"].to_numpy(),
        perf_score.to_numpy(), perf_cat,
        cell=c["cell_id"].to_numpy(),
        anomaly_score=np.clip((85 - perf_score) / 85, 0, 1),
        details=[
            f'{{"dl_mbps":{a:.2f},"ul_mbps":{b:.2f},"mean_prb":{d:.2f},"max_latency_ms":{e:.2f},"ho_success_pct":{h:.2f}}}'
            for a, b, d, e, h in zip(
                c["dl_mbps"], c["ul_mbps"], c["mean_prb"], c["max_lat"], ho_success,
            )
        ],
    ))

    ho_cat = np.select(
        [ho_success >= 99.0, ho_success >= 97.0, ho_success >= 95.0],
        ["good", "fair", "poor"], default="critical",
    )
    frames.append(_frame(
        c, "HANDOVER", "cell", c["cell_id"].to_numpy(),
        ho_success, ho_cat,
        cell=c["cell_id"].to_numpy(),
        anomaly_score=np.clip((99.0 - ho_success) / 10.0, 0, 1),
        details=[
            f'{{"attempts":{a:.0f},"success":{b:.0f},"success_rate_pct":{r:.2f}}}'
            for a, b, r in zip(c["ho_att"], c["ho_succ"], ho_success)
        ],
    ))

    mob = c["ho_att"] / np.maximum(c["active"], 1.0)
    mob_cat = np.select(
        [mob >= 0.06, mob >= 0.03, mob >= 0.01],
        ["high", "medium", "low"], default="low",
    )
    frames.append(_frame(
        c, "UE_MOBILITY", "cell", c["cell_id"].to_numpy(),
        mob, mob_cat,
        cell=c["cell_id"].to_numpy(),
        anomaly_score=np.clip((mob - 0.03) / 0.06, 0, 1),
        details=[
            f'{{"handover_attempts":{a:.0f},"active_ues":{b:.0f}}}'
            for a, b in zip(c["ho_att"], c["active"])
        ],
    ))

    mbps = c["dl_mbps"] + c["ul_mbps"]
    eff = mbps / np.maximum(c["energy"], 1.0)
    eff_cat = np.select(
        [eff >= 0.20, eff >= 0.10, eff >= 0.04],
        ["high", "medium", "low"], default="low",
    )
    frames.append(_frame(
        c, "ENERGY_EFFICIENCY", "cell", c["cell_id"].to_numpy(),
        eff, eff_cat,
        cell=c["cell_id"].to_numpy(),
        anomaly_score=np.clip((0.10 - eff) / 0.10, 0, 1),
        details=[
            f'{{"mbps":{a:.2f},"watt":{b:.2f},"mbps_per_watt":{c:.4f}}}'
            for a, b, c in zip(mbps, c["energy"], eff)
        ],
    ))

    cong_cat = np.select(
        [c["backhaul"] >= 90, c["backhaul"] >= 75, c["backhaul"] >= 50],
        ["critical", "high", "medium"], default="low",
    )
    frames.append(_frame(
        c, "CONGESTION", "cell", c["cell_id"].to_numpy(),
        c["backhaul"].to_numpy(), cong_cat,
        cell=c["cell_id"].to_numpy(),
        anomaly_score=np.clip((c["backhaul"] - 50.0) / 50.0, 0, 1),
        details=[f'{{"backhaul_util_pct":{a:.2f}}}' for a in c["backhaul"]],
    ))

    nf_kpi = nf_kpi.copy()
    nf_kpi["bucket"] = nf_kpi["timestamp"].dt.floor("5min")
    n = nf_kpi.groupby(["bucket", "nf_id", "nf_type"], sort=False).agg(
        cpu=("cpu_usage_pct", "mean"),
        max_cpu=("cpu_usage_pct", "max"),
        mem=("memory_usage_pct", "mean"),
        max_mem=("memory_usage_pct", "max"),
        latency=("latency_ms", "mean"),
        sess_att=("session_setup_attempts", "sum"),
        sess_succ=("session_setup_success", "sum"),
    ).reset_index()
    nf_load = np.maximum(n["cpu"], n["mem"])
    sess_att = n["sess_att"].to_numpy(dtype=float)
    sess_rate = np.divide(
        n["sess_succ"].to_numpy(dtype=float) * 100.0,
        sess_att,
        out=np.full(len(n), 100.0),
        where=sess_att > 0,
    )
    nf_cat = np.select(
        [nf_load >= 90, nf_load >= 75, nf_load >= 50],
        ["critical", "high", "medium"], default="low",
    )
    frames.append(_frame(
        n, "NF_LOAD", "nf", n["nf_id"].to_numpy(),
        nf_load, nf_cat,
        nf=n["nf_id"].to_numpy(),
        anomaly_score=np.clip((nf_load - 50.0) / 50.0, 0, 1),
        confidence=0.97,
        details=[
            f'{{"cpu_mean":{a:.2f},"cpu_max":{b:.2f},"mem_mean":{c:.2f},"mem_max":{d:.2f},"latency_ms":{e:.2f},"session_success_pct":{f:.2f}}}'
            for a, b, c, d, e, f in zip(
                n["cpu"], n["max_cpu"], n["mem"], n["max_mem"], n["latency"],
                sess_rate,
            )
        ],
    ))

    return pd.concat(frames, ignore_index=True)[ANALYTIC_COLUMNS]


def _overlaps(inc: Incident, ts: pd.Timestamp, minutes: int = 5) -> bool:
    return inc.start < ts + pd.Timedelta(minutes=minutes) and inc.end > ts


def _label_row(ts: pd.Timestamp, scope_type: str, scope_id: str,
               cell_id: str, slice_id: str, nf_id: str,
               matched: list[Incident]) -> dict:
    anomalies = [i for i in matched if i.label_type == "anomaly"]
    contexts = [i for i in matched if i.label_type == "context"]
    pool = anomalies or contexts
    primary = max(pool, key=lambda i: SEVERITY_RANK.get(i.severity, 0)) if pool else None
    label_type = "anomaly" if anomalies else ("context" if contexts else "normal")
    return {
        "timestamp": ts,
        "scope_type": scope_type,
        "scope_id": scope_id,
        "cell_id": cell_id,
        "slice_id": slice_id,
        "nf_id": nf_id,
        "is_anomaly": bool(anomalies),
        "label_type": label_type,
        "anomaly_type": primary.anomaly_type if primary else "none",
        "incident_id": primary.incident_id if primary else "",
        "incident_ids": json.dumps([i.incident_id for i in matched]) if matched else "",
        "severity": primary.severity if primary else "none",
        "root_cause": primary.description if primary else "normal operation",
    }


def build_labels(day_start: pd.Timestamp, incidents: list[Incident],
                 cells: list[Cell], slices: list[Slice],
                 nfs: list[NF]) -> pd.DataFrame:
    buckets = pd.date_range(day_start, periods=24 * 60 // 5, freq="5min", tz="UTC")
    rows: list[dict] = []
    day_end = day_start + pd.Timedelta(days=1)
    day_incidents = [i for i in incidents if i.start < day_end and i.end > day_start]

    for ts in buckets:
        for cell in cells:
            for sl in slices:
                matched = [
                    i for i in day_incidents
                    if _overlaps(i, ts) and cell.cell_id in i.cell_ids
                    and (not i.slice_ids or sl.slice_id in i.slice_ids)
                ]
                rows.append(_label_row(
                    ts, "cell_slice", f"{cell.cell_id}:{sl.slice_id}",
                    cell.cell_id, sl.slice_id, "", matched,
                ))
        for nf in nfs:
            matched = [
                i for i in day_incidents
                if _overlaps(i, ts) and nf.nf_id in i.nf_ids
            ]
            rows.append(_label_row(
                ts, "nf", nf.nf_id, "", "", nf.nf_id, matched,
            ))
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)
