"""Sinh raw KPI, event, NWDAF analytics va ground-truth labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nwdaf.analytics import build_analytics, build_labels
from nwdaf.common import rng_for, utc_now
from nwdaf.model import (
    ANALYTICS_MINUTES, NF, Cell, Incident, SimConfig, Slice, UE,
)
from nwdaf.scenarios import build_incidents
from nwdaf.topology import build_cells, build_nfs, build_slices, build_ues
from nwdaf.writer import ParquetSink, file_info, write_json, write_static

KPI_COLUMNS = [
    "timestamp", "cell_id", "slice_id", "slice_name", "active_ues", "rrc_connected_ues",
    "pdu_sessions", "ul_prb_usage_pct", "dl_prb_usage_pct", "prb_util_pct",
    "ul_throughput_mbps", "dl_throughput_mbps", "ul_latency_ms", "dl_latency_ms",
    "packet_loss_pct", "jitter_ms", "ul_bler_pct", "dl_bler_pct",
    "handover_attempts", "handover_success", "handover_failures", "rlf_count",
    "pdu_session_estab_attempts", "pdu_session_estab_success",
    "cpu_usage_pct", "memory_usage_pct", "backhaul_util_pct", "energy_watt",
    "cell_available", "outage_flag", "latency_budget_ms", "reliability_target",
]
NF_COLUMNS = [
    "timestamp", "nf_id", "nf_type", "region", "cpu_usage_pct",
    "memory_usage_pct", "queue_depth", "request_rate",
    "session_setup_attempts", "session_setup_success", "latency_ms",
    "availability",
]
EVENT_COLUMNS = [
    "event_id", "timestamp", "event_type", "scope_type", "scope_id",
    "cell_id", "slice_id", "ue_id", "nf_id", "severity", "value",
    "details", "incident_id",
]
INCIDENT_COLUMNS = [
    "incident_id", "scenario", "anomaly_type", "label_type", "start_time",
    "end_time", "duration_min", "cell_ids", "slice_ids", "nf_ids", "severity",
    "description", "expected_analytics",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _diurnal(minutes: np.ndarray, day_of_week: int) -> np.ndarray:
    h = minutes / 60.0
    weekend = day_of_week >= 5
    evening_center = 21.0 if weekend else 20.0
    evening = np.exp(-0.5 * ((h - evening_center) / 2.6) ** 2)
    morning = np.exp(-0.5 * ((h - 10.0) / 2.4) ** 2)
    lunch = np.exp(-0.5 * ((h - 13.0) / 1.8) ** 2)
    business = _sigmoid((h - 7.5) / 0.8) * _sigmoid((18.5 - h) / 0.8)
    night = np.exp(-0.5 * ((h - 3.0) / 2.0) ** 2)
    embb = 0.18 + 0.55 * evening + 0.18 * morning + 0.10 * lunch
    urllc = 0.20 + 0.55 * business + 0.08 * morning
    mmtc = 0.22 + 0.08 * night + 0.05 * business
    if weekend:
        embb *= 0.92
        urllc *= 0.75
    return np.clip(np.stack([embb, urllc, mmtc]), 0.05, 1.0)


def _overlap_window(inc: Incident, day_start: pd.Timestamp,
                    n_min: int) -> tuple[int, int, np.ndarray] | None:
    start_min = (inc.start - day_start).total_seconds() / 60.0
    end_min = (inc.end - day_start).total_seconds() / 60.0
    t0 = max(0, int(np.floor(start_min)))
    t1 = min(n_min, int(np.ceil(end_min)))
    if t1 <= t0:
        return None
    x = np.arange(t0, t1, dtype=float)
    up = np.clip((x - start_min + 0.01) / 4.0, 0.0, 1.0)
    down = np.clip((end_min - x + 0.01) / 4.0, 0.0, 1.0)
    return t0, t1, np.minimum(up, down)


def _apply_incidents(day_start: pd.Timestamp,
                     incidents: list[Incident], cells: list[Cell],
                     slices: list[Slice], n_min: int,
                     active_base: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray, dict]:
    cell_index = {c.cell_id: i for i, c in enumerate(cells)}
    slice_index = {s.slice_id: i for i, s in enumerate(slices)}
    n_cells, n_slices = len(cells), len(slices)
    active_add = np.zeros((n_cells, n_slices, n_min), dtype=float)
    prb_add = np.zeros((n_cells, n_slices, n_min), dtype=float)
    latency_mult = np.ones((n_cells, n_slices, n_min), dtype=float)
    loss_add = np.zeros((n_cells, n_slices, n_min), dtype=float)
    ho_attempt_mult = np.ones((n_cells, n_slices, n_min), dtype=float)
    ho_fail_add = np.zeros((n_cells, n_slices, n_min), dtype=float)
    pdu_fail_add = np.zeros((n_cells, n_slices, n_min), dtype=float)

    day_end = day_start + pd.Timedelta(days=1)
    for inc in incidents:
        if inc.start >= day_end or inc.end <= day_start:
            continue
        win = _overlap_window(inc, day_start, n_min)
        if win is None:
            continue
        t0, t1, ramp = win
        if inc.anomaly_type == "flash_crowd":
            for cell_id in inc.cell_ids:
                ci = cell_index[cell_id]
                for sl_id in inc.slice_ids:
                    si = slice_index[sl_id]
                    extra = 190.0 if sl_id == "embb" else (65.0 if sl_id == "mmtc" else 35.0)
                    active_add[ci, si, t0:t1] += extra * ramp
                    prb_add[ci, si, t0:t1] += (52.0 if sl_id == "embb" else 22.0) * ramp
                    latency_mult[ci, si, t0:t1] *= 1.0 + 1.8 * ramp
                    loss_add[ci, si, t0:t1] += 1.5 * ramp
                    ho_fail_add[ci, si, t0:t1] += 0.03 * ramp
                for si, sl in enumerate(slices):
                    if sl.slice_id not in inc.slice_ids:
                        active_add[ci, si, t0:t1] += 25.0 * ramp
                        prb_add[ci, si, t0:t1] += 12.0 * ramp
                        latency_mult[ci, si, t0:t1] *= 1.0 + 0.30 * ramp
                        pdu_fail_add[ci, si, t0:t1] += 0.020 * ramp
                ho_attempt_mult[ci, :, t0:t1] *= 1.0 + 0.25 * ramp
        elif inc.anomaly_type == "urllc_sla":
            for cell_id in inc.cell_ids:
                ci = cell_index[cell_id]
                for sl_id in inc.slice_ids:
                    si = slice_index[sl_id]
                    active_add[ci, si, t0:t1] += 6.0 * ramp
                    prb_add[ci, si, t0:t1] += 6.0 * ramp
                    latency_mult[ci, si, t0:t1] *= 1.0 + 3.2 * ramp
                    loss_add[ci, si, t0:t1] += 0.7 * ramp
                    pdu_fail_add[ci, si, t0:t1] += 0.03 * ramp
        elif inc.anomaly_type == "handover_storm":
            for cell_id in inc.cell_ids:
                ci = cell_index[cell_id]
                active_add[ci, :, t0:t1] += 18.0 * ramp
                prb_add[ci, :, t0:t1] += 11.0 * ramp
                latency_mult[ci, :, t0:t1] *= 1.0 + 0.35 * ramp
                ho_attempt_mult[ci, :, t0:t1] *= 1.0 + 8.0 * ramp
                ho_fail_add[ci, :, t0:t1] += 0.20 * ramp
                pdu_fail_add[ci, :, t0:t1] += 0.02 * ramp
        elif inc.anomaly_type == "busy_hour":
            for cell_id in inc.cell_ids:
                ci = cell_index[cell_id]
                for si, _ in enumerate(slices):
                    active_add[ci, si, t0:t1] += 0.35 * active_base[ci, si, t0:t1] * ramp
                    prb_add[ci, si, t0:t1] += 18.0 * ramp
                    latency_mult[ci, si, t0:t1] *= 1.0 + 0.55 * ramp
        elif inc.anomaly_type == "nf_overload":
            for cell_id in inc.cell_ids:
                ci = cell_index[cell_id]
                pdu_fail_add[ci, :, t0:t1] += 0.28 * ramp
                latency_mult[ci, :, t0:t1] *= 1.0 + 0.35 * ramp

    return active_add, prb_add, {
        "latency_mult": latency_mult,
        "loss_add": loss_add,
        "ho_attempt_mult": ho_attempt_mult,
        "ho_fail_add": ho_fail_add,
        "pdu_fail_add": pdu_fail_add,
    }


def _simulate_kpi(config: SimConfig, day_start: pd.Timestamp, day_idx: int,
                  cells: list[Cell], slices: list[Slice], ues: list[UE],
                  incidents: list[Incident]) -> tuple[pd.DataFrame, np.ndarray]:
    n_cells, n_slices = len(cells), len(slices)
    n_min = 24 * 60
    rng = rng_for(config.seed, f"kpi:{config.scenario}:{day_idx}")
    ts = pd.date_range(day_start, periods=n_min, freq="min", tz="UTC")
    minute = np.arange(n_min, dtype=float)
    curves = _diurnal(minute, day_start.dayofweek)

    cell_ids = [c.cell_id for c in cells]
    slice_ids = [s.slice_id for s in slices]
    cell_index = {c: i for i, c in enumerate(cell_ids)}
    slice_index = {s: i for i, s in enumerate(slice_ids)}

    ue_counts = np.zeros((n_cells, n_slices), dtype=float)
    activity = np.zeros((n_cells, n_slices), dtype=float)
    for ue in ues:
        ci = cell_index[ue.home_cell_id]
        si = slice_index[ue.slice_id]
        ue_counts[ci, si] += 1.0
        activity[ci, si] += ue.activity_probability
    activity = activity / np.maximum(ue_counts, 1.0)

    cell_factor = np.exp(rng.normal(0.0, 0.12, (n_cells, 1, 1)))
    slice_factor = np.exp(rng.normal(0.0, 0.08, (1, n_slices, 1)))
    noise = np.clip(rng.normal(1.0, 0.06, (n_cells, n_slices, n_min)), 0.75, 1.30)
    active_base = (
        ue_counts[:, :, None] * activity[:, :, None]
        * curves[None, :, :] * cell_factor * slice_factor * noise
    )
    prb_share = np.array([s.prb_share for s in slices])[None, :, None]
    prb_base = (
        100.0 * curves[None, :, :] * prb_share
        * cell_factor * slice_factor
        * np.clip(rng.normal(1.0, 0.05, (n_cells, n_slices, n_min)), 0.80, 1.25)
    )

    active_add, prb_add, mods = _apply_incidents(
        day_start, incidents, cells, slices, n_min, active_base,
    )
    active = np.maximum(0, np.rint(active_base + active_add)).astype(np.int64)
    prb = np.clip(prb_base + prb_add, 0.0, 100.0)
    total_prb = prb.sum(axis=1, keepdims=True)
    prb = prb * np.minimum(1.0, 100.0 / np.maximum(total_prb, 1e-9))
    prb = np.clip(prb, 0.0, 100.0)

    latency_mult = mods["latency_mult"]
    loss_add = mods["loss_add"]
    ho_attempt_mult = mods["ho_attempt_mult"]
    ho_fail_add = mods["ho_fail_add"]
    pdu_fail_add = mods["pdu_fail_add"]

    base_dl = np.array([s.base_dl_ms for s in slices])[None, :, None]
    base_ul = np.array([s.base_ul_ms for s in slices])[None, :, None]
    base_loss = np.array([s.base_loss_pct for s in slices])[None, :, None]
    base_jitter = np.array([s.base_jitter_ms for s in slices])[None, :, None]
    per_dl = np.array([s.per_ue_dl_mbps for s in slices])[None, :, None]
    per_ul = np.array([s.per_ue_ul_mbps for s in slices])[None, :, None]
    sess_per_ue = np.array([1.4, 1.1, 1.0])[None, :, None]
    mobility_rate = np.array([0.015, 0.025, 0.003])[None, :, None]
    session_rate = np.array([0.045, 0.030, 0.012])[None, :, None]

    util = prb / 100.0
    queue = 1.0 + 8.0 * util ** 4
    dl_lat = base_dl * queue * latency_mult * rng.normal(1.0, 0.05, util.shape)
    ul_lat = base_ul * queue * latency_mult * rng.normal(1.0, 0.06, util.shape)
    loss = np.clip(
        base_loss + 5.0 * util ** 8 + loss_add
        + rng.normal(0.0, 0.02, util.shape), 0.0, 100.0,
    )
    jitter = np.clip(
        base_jitter * (1.0 + 2.0 * util ** 3) * latency_mult
        + rng.normal(0.0, 0.10, util.shape), 0.01, None,
    )
    bler = np.clip(0.5 + 6.0 * util ** 4 + loss * 0.2, 0.0, 50.0)

    congestion = np.clip((prb - 70.0) / 30.0, 0.0, 1.0)
    dl_tp = np.clip(
        active * per_dl * (1.0 - 0.75 * congestion)
        * rng.normal(1.0, 0.08, util.shape), 0.0, None,
    )
    ul_tp = np.clip(
        active * per_ul * (1.0 - 0.75 * congestion)
        * rng.normal(1.0, 0.08, util.shape), 0.0, None,
    )
    rrc = np.maximum(active, np.rint(active * rng.normal(1.12, 0.04, util.shape))).astype(np.int64)
    pdu_sessions = np.rint(
        active * sess_per_ue * rng.normal(1.0, 0.05, util.shape)
    ).astype(np.int64)

    ho_att = rng.poisson(
        np.maximum(active * mobility_rate * ho_attempt_mult, 1e-6)
    ).astype(np.int64)
    ho_fail_rate = np.clip(
        rng.normal(0.012, 0.006, util.shape) + ho_fail_add, 0.001, 0.85,
    )
    ho_fail = rng.binomial(ho_att, ho_fail_rate)
    ho_succ = ho_att - ho_fail
    rlf = rng.poisson(ho_fail * 0.08 + 0.001 * active).astype(np.int64)

    pdu_att = rng.poisson(
        np.maximum(active * session_rate + 0.2, 0.0)
    ).astype(np.int64)
    pdu_fail_rate = np.clip(
        rng.normal(0.004, 0.002, util.shape) + pdu_fail_add, 0.0002, 0.90,
    )
    pdu_fail = rng.binomial(pdu_att, pdu_fail_rate)
    pdu_succ = pdu_att - pdu_fail

    cpu = np.clip(10.0 + prb * 0.45 + active * 0.25
                  + rng.normal(0.0, 2.0, util.shape), 0.0, 100.0)
    mem = np.clip(25.0 + active * 0.15 + rng.normal(0.0, 2.0, util.shape), 0.0, 100.0)
    backhaul = np.clip((dl_tp + ul_tp) / 1000.0 * 100.0, 0.0, 100.0)
    energy = np.clip(35.0 + prb * 1.2 + active * 0.6
                     + rng.normal(0.0, 3.0, util.shape), 1.0, None)
    available = np.ones(util.shape, dtype=bool)

    flat = lambda a: a.transpose(2, 0, 1).reshape(-1)
    cell_tile = np.tile(np.repeat(cell_ids, n_slices), n_min)
    slice_tile = np.tile(np.tile(slice_ids, n_cells), n_min)
    slice_name_tile = np.tile(np.tile([s.slice_name for s in slices], n_cells), n_min)
    budget_tile = np.tile(np.tile([s.latency_budget_ms for s in slices], n_cells), n_min)
    reliability_tile = np.tile(np.tile([s.reliability_target for s in slices], n_cells), n_min)

    kpi = pd.DataFrame({
        "timestamp": pd.Series(ts).repeat(n_cells * n_slices).reset_index(drop=True),
        "cell_id": cell_tile,
        "slice_id": slice_tile,
        "slice_name": slice_name_tile,
        "active_ues": flat(active),
        "rrc_connected_ues": flat(rrc),
        "pdu_sessions": flat(pdu_sessions),
        "ul_prb_usage_pct": flat(prb * 0.35),
        "dl_prb_usage_pct": flat(prb * 0.65),
        "prb_util_pct": flat(prb),
        "ul_throughput_mbps": flat(ul_tp),
        "dl_throughput_mbps": flat(dl_tp),
        "ul_latency_ms": flat(ul_lat),
        "dl_latency_ms": flat(dl_lat),
        "packet_loss_pct": flat(loss),
        "jitter_ms": flat(jitter),
        "ul_bler_pct": flat(bler),
        "dl_bler_pct": flat(bler),
        "handover_attempts": flat(ho_att),
        "handover_success": flat(ho_succ),
        "handover_failures": flat(ho_fail),
        "rlf_count": flat(rlf),
        "pdu_session_estab_attempts": flat(pdu_att),
        "pdu_session_estab_success": flat(pdu_succ),
        "cpu_usage_pct": flat(cpu),
        "memory_usage_pct": flat(mem),
        "backhaul_util_pct": flat(backhaul),
        "energy_watt": flat(energy),
        "cell_available": flat(available),
        "outage_flag": flat(~available).astype(np.int8),
        "latency_budget_ms": budget_tile,
        "reliability_target": reliability_tile,
    })
    return kpi[KPI_COLUMNS], active


def _simulate_nf(config: SimConfig, day_start: pd.Timestamp, day_idx: int,
                 nfs: list[NF], active: np.ndarray,
                 incidents: list[Incident]) -> pd.DataFrame:
    n_min = 24 * 60
    n_nf = len(nfs)
    rng = rng_for(config.seed, f"nf:{config.scenario}:{day_idx}")
    ts = pd.date_range(day_start, periods=n_min, freq="min", tz="UTC")
    active_total = active.sum(axis=(0, 1)).astype(float)

    base_cpu = np.array([n.base_cpu_pct for n in nfs])[:, None]
    base_mem = np.array([n.base_mem_pct for n in nfs])[:, None]
    base_lat = np.array([n.base_latency_ms for n in nfs])[:, None]
    weight = np.array([n.session_weight for n in nfs])[:, None]
    cpu = np.clip(base_cpu + 0.018 * active_total[None, :]
                  + rng.normal(0.0, 2.0, (n_nf, n_min)), 0.0, 100.0)
    mem = np.clip(base_mem + 0.012 * active_total[None, :]
                  + rng.normal(0.0, 1.5, (n_nf, n_min)), 0.0, 100.0)
    lat_mult = np.ones((n_nf, n_min), dtype=float)
    fail_add = np.zeros((n_nf, n_min), dtype=float)

    nf_index = {n.nf_id: i for i, n in enumerate(nfs)}
    day_end = day_start + pd.Timedelta(days=1)
    for inc in incidents:
        if inc.anomaly_type != "nf_overload":
            continue
        if inc.start >= day_end or inc.end <= day_start:
            continue
        win = _overlap_window(inc, day_start, n_min)
        if win is None:
            continue
        t0, t1, ramp = win
        for nf_id in inc.nf_ids:
            if nf_id not in nf_index:
                continue
            i = nf_index[nf_id]
            cpu[i, t0:t1] = np.maximum(cpu[i, t0:t1], 90.0 + 7.0 * ramp)
            mem[i, t0:t1] = np.maximum(mem[i, t0:t1], 86.0 + 9.0 * ramp)
            lat_mult[i, t0:t1] *= 1.0 + 3.0 * ramp
            fail_add[i, t0:t1] += 0.38 * ramp

    latency = base_lat * (1.0 + 0.002 * active_total[None, :]) * lat_mult
    session_att = np.rint(active_total[None, :] * 0.03 * weight).astype(np.int64)
    fail_rate = np.clip(0.004 + fail_add + rng.normal(0, 0.002, (n_nf, n_min)), 0.0002, 0.95)
    session_fail = rng.binomial(session_att, fail_rate)
    session_succ = session_att - session_fail
    queue = rng.poisson(np.clip((cpu - 50.0) / 4.0, 0.0, None)).astype(np.int64)
    request_rate = np.clip(5.0 + 0.12 * active_total[None, :]
                           + rng.normal(0.0, 2.0, (n_nf, n_min)), 0.0, None)
    available = np.ones((n_nf, n_min), dtype=bool)

    flat = lambda a: a.T.reshape(-1)
    nf = pd.DataFrame({
        "timestamp": pd.Series(ts).repeat(n_nf).reset_index(drop=True),
        "nf_id": np.tile([n.nf_id for n in nfs], n_min),
        "nf_type": np.tile([n.nf_type for n in nfs], n_min),
        "region": np.tile([n.region for n in nfs], n_min),
        "cpu_usage_pct": flat(cpu),
        "memory_usage_pct": flat(mem),
        "queue_depth": flat(queue),
        "request_rate": flat(request_rate),
        "session_setup_attempts": flat(session_att),
        "session_setup_success": flat(session_succ),
        "latency_ms": flat(latency),
        "availability": flat(available),
    })
    return nf[NF_COLUMNS]


def _build_events(config: SimConfig, day_start: pd.Timestamp, day_idx: int,
                  kpi: pd.DataFrame, nf_kpi: pd.DataFrame,
                  incidents: list[Incident], cells: list[Cell],
                  slices: list[Slice], ues: list[UE]) -> pd.DataFrame:
    rng = rng_for(config.seed, f"events:{config.scenario}:{day_idx}")
    rows: list[dict] = []
    max_events = 1200
    day_end = day_start + pd.Timedelta(days=1)
    budgets = {s.slice_id: s.latency_budget_ms for s in slices}
    ue_by_cell_slice: dict[tuple[str, str], list[UE]] = {}
    for ue in ues:
        ue_by_cell_slice.setdefault((ue.home_cell_id, ue.slice_id), []).append(ue)

    def add(ts: pd.Timestamp, event_type: str, scope_type: str, scope_id: str,
            *, cell_id: str = "", slice_id: str = "", ue_id: str = "",
            nf_id: str = "", severity: str = "low", value: float = 0.0,
            details: dict | None = None, incident_id: str = "") -> None:
        if len(rows) >= max_events:
            return
        rows.append({
            "event_id": f"EVT-{day_start:%Y%m%d}-{len(rows) + 1:05d}",
            "timestamp": ts,
            "event_type": event_type,
            "scope_type": scope_type,
            "scope_id": scope_id,
            "cell_id": cell_id,
            "slice_id": slice_id,
            "ue_id": ue_id,
            "nf_id": nf_id,
            "severity": severity,
            "value": float(value),
            "details": json.dumps(details or {}, ensure_ascii=False),
            "incident_id": incident_id,
        })

    day_incidents = [i for i in incidents if i.start < day_end and i.end > day_start]
    for inc in day_incidents:
        first_cell = inc.cell_ids[0] if inc.cell_ids else ""
        first_slice = inc.slice_ids[0] if inc.slice_ids else ""
        first_nf = inc.nf_ids[0] if inc.nf_ids else ""
        if day_start <= inc.start < day_end:
            add(inc.start, f"{inc.anomaly_type}_start", "network", inc.incident_id,
                cell_id=first_cell, slice_id=first_slice, nf_id=first_nf,
                severity=inc.severity,
                details={"cell_ids": inc.cell_ids, "slice_ids": inc.slice_ids,
                         "nf_ids": inc.nf_ids, "label_type": inc.label_type},
                incident_id=inc.incident_id)
        if day_start <= inc.end < day_end:
            add(inc.end, f"{inc.anomaly_type}_end", "network", inc.incident_id,
                cell_id=first_cell, slice_id=first_slice, nf_id=first_nf,
                severity="low",
                details={"cell_ids": inc.cell_ids, "slice_ids": inc.slice_ids,
                         "nf_ids": inc.nf_ids},
                incident_id=inc.incident_id)

        if inc.anomaly_type == "flash_crowd":
            candidates: list[UE] = []
            for cid in inc.cell_ids:
                for sid in inc.slice_ids:
                    candidates.extend(ue_by_cell_slice.get((cid, sid), []))
            if candidates:
                n = min(24, len(candidates))
                idx = rng.choice(len(candidates), size=n, replace=False)
                for j in idx:
                    ue = candidates[int(j)]
                    arr = inc.start + pd.Timedelta(minutes=int(rng.integers(0, 12)))
                    dep = max(arr, inc.end - pd.Timedelta(minutes=int(rng.integers(0, 12))))
                    add(arr, "ue_arrival", "ue", ue.ue_id, cell_id=ue.home_cell_id,
                        slice_id=ue.slice_id, ue_id=ue.ue_id, severity="medium",
                        value=1, incident_id=inc.incident_id)
                    add(dep, "ue_departure", "ue", ue.ue_id, cell_id=ue.home_cell_id,
                        slice_id=ue.slice_id, ue_id=ue.ue_id, severity="low",
                        value=1, incident_id=inc.incident_id)

        if inc.anomaly_type == "handover_storm":
            mask = (
                (kpi["timestamp"] >= inc.start) & (kpi["timestamp"] < inc.end)
                & kpi["cell_id"].isin(inc.cell_ids) & (kpi["handover_failures"] > 0)
            )
            for row in kpi[mask].nlargest(12, "handover_failures").itertuples():
                add(row.timestamp, "handover_failure_burst", "cell_slice",
                    f"{row.cell_id}:{row.slice_id}", cell_id=row.cell_id,
                    slice_id=row.slice_id, severity="high",
                    value=float(row.handover_failures), incident_id=inc.incident_id,
                    details={"attempts": int(row.handover_attempts)})

        if inc.anomaly_type == "urllc_sla":
            mask = (
                (kpi["timestamp"] >= inc.start) & (kpi["timestamp"] < inc.end)
                & kpi["cell_id"].isin(inc.cell_ids)
                & kpi["slice_id"].isin(inc.slice_ids)
            )
            sub = kpi[mask].copy()
            if not sub.empty:
                sub["bucket"] = sub["timestamp"].dt.floor("5min")
                g = sub.groupby(["bucket", "cell_id", "slice_id"], sort=False).agg(
                    max_lat=("dl_latency_ms", "max"),
                    max_loss=("packet_loss_pct", "max"),
                ).reset_index()
                for row in g.itertuples():
                    budget = budgets.get(row.slice_id, 10.0)
                    if row.max_lat > budget or row.max_loss > 0.5:
                        add(row.bucket, "sla_violation", "cell_slice",
                            f"{row.cell_id}:{row.slice_id}", cell_id=row.cell_id,
                            slice_id=row.slice_id, severity="critical",
                            value=float(row.max_lat), incident_id=inc.incident_id,
                            details={"budget_ms": budget, "max_loss_pct": float(row.max_loss)})
                        if len(rows) >= max_events:
                            break

        if inc.anomaly_type == "nf_overload":
            for nf_id in inc.nf_ids:
                sub = nf_kpi[(nf_kpi["nf_id"] == nf_id)
                             & (nf_kpi["timestamp"] >= inc.start)
                             & (nf_kpi["timestamp"] < inc.end)]
                if not sub.empty:
                    peak = sub.loc[sub["cpu_usage_pct"].idxmax()]
                    add(peak["timestamp"], "nf_cpu_saturation", "nf", nf_id,
                        nf_id=nf_id, severity="critical",
                        value=float(peak["cpu_usage_pct"]), incident_id=inc.incident_id,
                        details={"memory_pct": float(peak["memory_usage_pct"])})

    # background events: chi lay cac diem bat thuong nhat de file gon
    if not kpi.empty:
        for row in kpi[kpi["rlf_count"] > 0].nlargest(30, "rlf_count").itertuples():
            add(row.timestamp, "radio_link_failure", "cell_slice",
                f"{row.cell_id}:{row.slice_id}", cell_id=row.cell_id,
                slice_id=row.slice_id, severity="medium", value=float(row.rlf_count))
        for row in kpi[kpi["handover_failures"] >= 5].nlargest(30, "handover_failures").itertuples():
            add(row.timestamp, "handover_failure_burst", "cell_slice",
                f"{row.cell_id}:{row.slice_id}", cell_id=row.cell_id,
                slice_id=row.slice_id, severity="medium",
                value=float(row.handover_failures),
                details={"attempts": int(row.handover_attempts)})
        pdu_fails = kpi["pdu_session_estab_attempts"] - kpi["pdu_session_estab_success"]
        for row in kpi[pdu_fails >= 5].nlargest(30, "pdu_session_estab_attempts").itertuples():
            add(row.timestamp, "pdu_session_setup_failure_burst", "cell_slice",
                f"{row.cell_id}:{row.slice_id}", cell_id=row.cell_id,
                slice_id=row.slice_id, severity="medium",
                value=float(row.pdu_session_estab_attempts - row.pdu_session_estab_success))

    if not nf_kpi.empty:
        for row in nf_kpi[nf_kpi["cpu_usage_pct"] >= 85].nlargest(20, "cpu_usage_pct").itertuples():
            add(row.timestamp, "nf_cpu_high", "nf", row.nf_id, nf_id=row.nf_id,
                severity="high", value=float(row.cpu_usage_pct),
                details={"memory_pct": float(row.memory_usage_pct)})

    if not rows:
        # van co mot event nen de bang events khong rong
        add(day_start, "heartbeat", "network", "network", severity="low", value=1)
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def _manifest(out_dir: Path, config: SimConfig, counts: dict) -> dict:
    files = []
    for path in sorted(out_dir.glob("*.parquet")):
        files.append(file_info(path))
    return {
        "schema_version": "1.0.0",
        "dataset": "nwdaf_synthetic",
        "run_id": out_dir.name,
        "created_at": utc_now(),
        "seed": config.seed,
        "profile": config.profile,
        "scenario": config.scenario,
        "start_time": config.start.isoformat(),
        "end_time": config.end.isoformat(),
        "duration_days": config.days,
        "resolution": {"kpi_minutes": 1, "analytics_minutes": ANALYTICS_MINUTES},
        "counts": counts,
        "files": files,
        "config": {
            "synthetic": True,
            "contains_real_subscriber_data": False,
            "timezone": "UTC",
            "cells": 21,
            "slices": 3,
            "ues": 1000,
        },
        "notes": [
            "Synthetic data for NWDAF prototyping; no real network or subscriber data.",
            "Ground truth is in labels_5min.parquet and incidents.parquet.",
            "Raw KPIs are 1-minute cell-slice and NF tables; analytics are 5-minute.",
        ],
    }


def run_simulation(config: SimConfig, out_dir: Path,
                   force: bool = False) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not force:
            raise FileExistsError(f"output da ton tai: {out_dir} (dung --force de ghi de)")
        for old in out_dir.glob("*.parquet"):
            old.unlink()
        (out_dir / "manifest.json").unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = build_cells(config.seed)
    slices = build_slices()
    ues = build_ues(config.seed, cells, slices)
    nfs = build_nfs(config.seed)
    incidents = build_incidents(config, cells, slices, nfs)

    write_static(out_dir / "cells.parquet", pd.DataFrame([c.row() for c in cells]))
    write_static(out_dir / "slices.parquet", pd.DataFrame([s.row() for s in slices]))
    write_static(out_dir / "ues.parquet", pd.DataFrame([u.row() for u in ues]))
    write_static(out_dir / "nfs.parquet", pd.DataFrame([n.row() for n in nfs]))
    write_static(
        out_dir / "incidents.parquet",
        pd.DataFrame([i.row() for i in incidents], columns=INCIDENT_COLUMNS),
    )

    sinks = {
        "cell_slice_kpi_1min.parquet": ParquetSink(out_dir / "cell_slice_kpi_1min.parquet"),
        "nf_kpi_1min.parquet": ParquetSink(out_dir / "nf_kpi_1min.parquet"),
        "events.parquet": ParquetSink(out_dir / "events.parquet"),
        "nwdaf_analytics_5min.parquet": ParquetSink(out_dir / "nwdaf_analytics_5min.parquet"),
        "labels_5min.parquet": ParquetSink(out_dir / "labels_5min.parquet"),
    }

    for day_idx in range(config.days):
        day_start = config.start + pd.Timedelta(days=day_idx)
        kpi, active = _simulate_kpi(
            config, day_start, day_idx, cells, slices, ues, incidents,
        )
        nf_kpi = _simulate_nf(config, day_start, day_idx, nfs, active, incidents)
        events = _build_events(
            config, day_start, day_idx, kpi, nf_kpi, incidents, cells, slices, ues,
        )
        analytics = build_analytics(kpi, nf_kpi, slices)
        labels = build_labels(day_start, incidents, cells, slices, nfs)

        sinks["cell_slice_kpi_1min.parquet"].write(kpi)
        sinks["nf_kpi_1min.parquet"].write(nf_kpi)
        sinks["events.parquet"].write(events)
        sinks["nwdaf_analytics_5min.parquet"].write(analytics)
        sinks["labels_5min.parquet"].write(labels)

    for sink in sinks.values():
        sink.close()

    counts = {
        "cells": len(cells),
        "slices": len(slices),
        "ues": len(ues),
        "nfs": len(nfs),
        "incidents": len(incidents),
        "cell_slice_kpi_rows": sinks["cell_slice_kpi_1min.parquet"].rows,
        "nf_kpi_rows": sinks["nf_kpi_1min.parquet"].rows,
        "event_rows": sinks["events.parquet"].rows,
        "analytics_rows": sinks["nwdaf_analytics_5min.parquet"].rows,
        "label_rows": sinks["labels_5min.parquet"].rows,
    }
    manifest = _manifest(out_dir, config, counts)
    write_json(out_dir / "manifest.json", manifest)
    return manifest
