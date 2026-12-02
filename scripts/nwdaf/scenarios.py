"""Kich ban va ground-truth incidents."""
from __future__ import annotations

import pandas as pd

from nwdaf.common import rng_for
from nwdaf.model import NF, Cell, Incident, SimConfig, Slice


def duration_days(profile: str, scenario: str, override: int | None = None) -> int:
    if override is not None and override > 0:
        return int(override)
    if profile == "dev":
        return 7
    if scenario in ("normal_week", "mixed_anomaly"):
        return 30
    return 7


def _cells_for_nfs(nf_ids: list[str], cells: list[Cell]) -> list[str]:
    return [
        c.cell_id for c in cells
        if c.amf_id in nf_ids or c.smf_id in nf_ids or c.upf_id in nf_ids
    ]


def build_incidents(config: SimConfig, cells: list[Cell],
                    slices: list[Slice], nfs: list[NF]) -> list[Incident]:
    scenario, days, seed = config.scenario, config.days, config.seed
    rng = rng_for(seed, f"incidents:{scenario}")
    all_slices = [s.slice_id for s in slices]
    incidents: list[Incident] = []

    def pick_cells(n: int) -> list[str]:
        n = max(1, min(n, len(cells)))
        idx = rng.choice(len(cells), size=n, replace=False)
        return [cells[int(i)].cell_id for i in idx]

    def at(day: int, hour: int, minute: int = 0) -> pd.Timestamp:
        return config.start + pd.Timedelta(days=day, hours=hour, minutes=minute)

    def add(day: int, hour: float, duration_min: int, anomaly_type: str,
            cell_ids: list[str], slice_ids: list[str], nf_ids: list[str],
            severity: str, description: str, expected: list[str],
            label_type: str = "anomaly") -> None:
        if day < 0 or day >= days:
            return
        start = at(day, int(hour), int(round((hour - int(hour)) * 60)))
        end = min(start + pd.Timedelta(minutes=duration_min), config.end)
        if end <= start:
            return
        incidents.append(Incident(
            incident_id=f"{scenario}-{len(incidents) + 1:02d}",
            scenario=scenario,
            anomaly_type=anomaly_type,
            label_type=label_type,
            start=start,
            end=end,
            cell_ids=cell_ids,
            slice_ids=slice_ids,
            nf_ids=nf_ids,
            severity=severity,
            description=description,
            expected_analytics=expected,
        ))

    def flash(day: int, hour: float = 18.0, duration_min: int = 120,
              n_cells: int = 2) -> None:
        add(
            day, hour, duration_min, "flash_crowd", pick_cells(n_cells),
            ["embb", "mmtc"], [], "high",
            "Sudden crowd raises eMBB/mMTC load and latency in the venue cells",
            ["SLICE_LOAD", "QOS_SUSTAINABILITY", "ABNORMAL_BEHAVIOUR"],
        )

    def urllc(day: int, hour: float = 10.0, duration_min: int = 90,
              n_cells: int = 3) -> None:
        add(
            day, hour, duration_min, "urllc_sla", pick_cells(n_cells),
            ["urllc"], [], "critical",
            "URLLC latency/reliability budget is violated without a matching load spike",
            ["QOS_SUSTAINABILITY", "ABNORMAL_BEHAVIOUR"],
        )

    def nf_overload(day: int, hour: float = 14.0, duration_min: int = 90,
                    triples: tuple[tuple[str, str, str], ...] = (
                        ("AMF-1", "SMF-1", "UPF-1"),
                        ("AMF-2", "SMF-2", "UPF-2"),
                    )) -> None:
        nf_ids = list(triples[int(rng.integers(0, len(triples)))])
        add(
            day, hour, duration_min, "nf_overload", _cells_for_nfs(nf_ids, cells),
            all_slices, nf_ids, "critical",
            "Core NF CPU/memory saturation causes signalling and session failures",
            ["NF_LOAD", "PDU_SESSION", "NETWORK_PERFORMANCE"],
        )

    def handover(day: int, hour: float = 8.0, duration_min: int = 90,
                 n_cells: int = 4) -> None:
        add(
            day, hour, duration_min, "handover_storm", pick_cells(n_cells),
            all_slices, [], "high",
            "Mobility burst raises handover attempts, failures and RLF in a contiguous area",
            ["HANDOVER", "UE_MOBILITY", "NETWORK_PERFORMANCE"],
        )

    def busy(day: int, hour: float = 19.0, duration_min: int = 120) -> None:
        add(
            day, hour, duration_min, "busy_hour", pick_cells(5),
            all_slices, [], "low",
            "Expected daily busy hour: high but non-faulty load",
            ["SLICE_LOAD", "NETWORK_PERFORMANCE"], label_type="context",
        )

    if scenario == "normal_week":
        return []
    if scenario == "busy_hour":
        for day in range(days):
            busy(day)
        return incidents
    if scenario == "flash_crowd":
        flash(min(2, days - 1))
        return incidents
    if scenario == "urllc_sla":
        urllc(min(3, days - 1))
        return incidents
    if scenario == "nf_overload":
        nf_overload(min(2, days - 1))
        return incidents
    if scenario == "handover_storm":
        handover(min(4, days - 1))
        return incidents
    if scenario == "mixed_anomaly":
        if days >= 30:
            flash(2, 18.0, 120, 2)
            nf_overload(6, 14.0, 90)
            handover(9, 8.0, 90, 4)
            urllc(12, 10.0, 90, 3)
            flash(16, 19.0, 120, 3)
            nf_overload(20, 15.0, 90)
            handover(22, 8.5, 90, 4)
            urllc(26, 9.5, 90, 3)
            # overlap co chu dich de test nhieu nguyen nhan
            flash(24, 18.5, 120, 2)
            handover(24, 18.0, 120, 4)
        else:
            flash(min(1, days - 1), 18.0, 120, 2)
            nf_overload(min(2, days - 1), 14.0, 90)
            handover(min(3, days - 1), 8.0, 90, 4)
            urllc(min(4, days - 1), 10.0, 90, 3)
            if days >= 6:
                flash(5, 18.5, 120, 2)
                handover(5, 18.0, 120, 4)
        return incidents
    raise ValueError(f"unknown scenario: {scenario}")
