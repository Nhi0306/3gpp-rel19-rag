"""Kieu du lieu va hang so cho NWDAF simulator."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

SCENARIOS = (
    "normal_week",
    "busy_hour",
    "flash_crowd",
    "urllc_sla",
    "nf_overload",
    "handover_storm",
    "mixed_anomaly",
)
PROFILES = ("dev", "full")
DEFAULT_SEED = 42
DEFAULT_START = "2026-01-05T00:00:00Z"
KPI_MINUTES = 1
ANALYTICS_MINUTES = 5
SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


@dataclass(frozen=True)
class Cell:
    cell_id: str
    site_id: str
    sector: str
    band: str
    carrier_mhz: float
    max_prb: int
    tx_power_dbm: float
    latitude: float
    longitude: float
    neighbor_cells: str
    amf_id: str
    smf_id: str
    upf_id: str

    def row(self) -> dict:
        return {
            "cell_id": self.cell_id,
            "site_id": self.site_id,
            "sector": self.sector,
            "band": self.band,
            "carrier_mhz": self.carrier_mhz,
            "max_prb": self.max_prb,
            "tx_power_dbm": self.tx_power_dbm,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "neighbor_cells": self.neighbor_cells,
            "amf_id": self.amf_id,
            "smf_id": self.smf_id,
            "upf_id": self.upf_id,
        }


@dataclass(frozen=True)
class Slice:
    slice_id: str
    slice_name: str
    sst: int
    sd: str
    service_type: str
    latency_budget_ms: float
    reliability_target: float
    max_ues: int
    per_ue_dl_mbps: float
    per_ue_ul_mbps: float
    base_dl_ms: float
    base_ul_ms: float
    base_loss_pct: float
    base_jitter_ms: float
    prb_share: float

    def row(self) -> dict:
        return {
            "slice_id": self.slice_id,
            "slice_name": self.slice_name,
            "sst": self.sst,
            "sd": self.sd,
            "service_type": self.service_type,
            "latency_budget_ms": self.latency_budget_ms,
            "reliability_target": self.reliability_target,
            "max_ues": self.max_ues,
            "per_ue_dl_mbps": self.per_ue_dl_mbps,
            "per_ue_ul_mbps": self.per_ue_ul_mbps,
            "base_dl_ms": self.base_dl_ms,
            "base_ul_ms": self.base_ul_ms,
            "base_loss_pct": self.base_loss_pct,
            "base_jitter_ms": self.base_jitter_ms,
            "prb_share": self.prb_share,
        }


@dataclass(frozen=True)
class UE:
    ue_id: str
    home_cell_id: str
    slice_id: str
    device_type: str
    mobility_profile: str
    speed_kmh: float
    activity_probability: float

    def row(self) -> dict:
        return {
            "ue_id": self.ue_id,
            "home_cell_id": self.home_cell_id,
            "slice_id": self.slice_id,
            "device_type": self.device_type,
            "mobility_profile": self.mobility_profile,
            "speed_kmh": self.speed_kmh,
            "activity_probability": self.activity_probability,
        }


@dataclass(frozen=True)
class NF:
    nf_id: str
    nf_type: str
    region: str
    base_cpu_pct: float
    base_mem_pct: float
    base_latency_ms: float
    session_weight: float

    def row(self) -> dict:
        return {
            "nf_id": self.nf_id,
            "nf_type": self.nf_type,
            "region": self.region,
            "base_cpu_pct": self.base_cpu_pct,
            "base_mem_pct": self.base_mem_pct,
            "base_latency_ms": self.base_latency_ms,
            "session_weight": self.session_weight,
        }


@dataclass
class Incident:
    incident_id: str
    scenario: str
    anomaly_type: str
    label_type: str
    start: pd.Timestamp
    end: pd.Timestamp
    cell_ids: list[str]
    slice_ids: list[str]
    nf_ids: list[str]
    severity: str
    description: str
    expected_analytics: list[str]
    params: dict = field(default_factory=dict)

    @property
    def duration_min(self) -> float:
        return max(0.0, (self.end - self.start).total_seconds() / 60.0)

    def row(self) -> dict:
        return {
            "incident_id": self.incident_id,
            "scenario": self.scenario,
            "anomaly_type": self.anomaly_type,
            "label_type": self.label_type,
            "start_time": self.start,
            "end_time": self.end,
            "duration_min": self.duration_min,
            "cell_ids": ",".join(self.cell_ids),
            "slice_ids": ",".join(self.slice_ids),
            "nf_ids": ",".join(self.nf_ids),
            "severity": self.severity,
            "description": self.description,
            "expected_analytics": ",".join(self.expected_analytics),
        }


@dataclass(frozen=True)
class SimConfig:
    scenario: str
    profile: str
    seed: int
    start: pd.Timestamp
    days: int

    @property
    def end(self) -> pd.Timestamp:
        return self.start + pd.Timedelta(days=self.days)

    @property
    def buckets_5min(self) -> int:
        return self.days * 24 * 60 // ANALYTICS_MINUTES
