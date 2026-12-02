"""Sinh topology, slice, UE va NF co dinh cho mot run."""
from __future__ import annotations

import numpy as np

from nwdaf.common import rng_for
from nwdaf.model import NF, Cell, Slice, UE


def build_cells(seed: int) -> list[Cell]:
    rng = rng_for(seed, "cells")
    cells: list[Cell] = []
    total_sites = 7
    sectors = ("A", "B", "C")
    for site in range(total_sites):
        site_id = f"S{site + 1:02d}"
        for sector_idx, sector in enumerate(sectors):
            cell_num = site * 3 + sector_idx + 1
            cell_id = f"C{cell_num:03d}"
            band = "n78" if (site + sector_idx) % 3 else "n1"
            max_prb = 273 if band == "n78" else 106
            carrier = 3500.0 if band == "n78" else 2100.0
            amf = "AMF-1" if site < 4 else "AMF-2"
            smf = "SMF-1" if site < 3 else "SMF-2"
            upf = "UPF-1" if site < 4 else "UPF-2"
            cells.append(Cell(
                cell_id=cell_id,
                site_id=site_id,
                sector=sector,
                band=band,
                carrier_mhz=carrier + float(rng.normal(0, 1)),
                max_prb=max_prb,
                tx_power_dbm=46.0 if band == "n78" else 43.0,
                latitude=21.0278 + 0.006 * site + 0.0012 * sector_idx,
                longitude=105.8342 + 0.007 * site - 0.0010 * sector_idx,
                neighbor_cells="",
                amf_id=amf,
                smf_id=smf,
                upf_id=upf,
            ))

    by_site: dict[str, list[str]] = {}
    for cell in cells:
        by_site.setdefault(cell.site_id, []).append(cell.cell_id)
    site_ids = sorted(by_site)
    for cell in cells:
        idx = site_ids.index(cell.site_id)
        neighbors = [c for c in by_site[cell.site_id] if c != cell.cell_id]
        for adj in (idx - 1, idx + 1):
            if 0 <= adj < len(site_ids):
                neighbors.extend(by_site[site_ids[adj]])
        object.__setattr__(cell, "neighbor_cells", ",".join(neighbors))
    return cells


def build_slices() -> list[Slice]:
    return [
        Slice(
            slice_id="embb", slice_name="eMBB", sst=1, sd="000001",
            service_type="enhanced mobile broadband",
            latency_budget_ms=100.0, reliability_target=99.9, max_ues=600,
            per_ue_dl_mbps=25.0, per_ue_ul_mbps=5.0,
            base_dl_ms=15.0, base_ul_ms=18.0,
            base_loss_pct=0.05, base_jitter_ms=2.0, prb_share=0.55,
        ),
        Slice(
            slice_id="urllc", slice_name="URLLC", sst=2, sd="000001",
            service_type="ultra-reliable low-latency communication",
            latency_budget_ms=10.0, reliability_target=99.999, max_ues=250,
            per_ue_dl_mbps=2.0, per_ue_ul_mbps=1.0,
            base_dl_ms=3.0, base_ul_ms=3.5,
            base_loss_pct=0.005, base_jitter_ms=0.5, prb_share=0.20,
        ),
        Slice(
            slice_id="mmtc", slice_name="mMTC", sst=3, sd="000001",
            service_type="massive machine-type communication",
            latency_budget_ms=300.0, reliability_target=99.0, max_ues=300,
            per_ue_dl_mbps=0.05, per_ue_ul_mbps=0.02,
            base_dl_ms=80.0, base_ul_ms=95.0,
            base_loss_pct=0.2, base_jitter_ms=10.0, prb_share=0.25,
        ),
    ]


def build_ues(seed: int, cells: list[Cell], slices: list[Slice]) -> list[UE]:
    rng = rng_for(seed, "ues")
    counts = {"embb": 550, "urllc": 200, "mmtc": 250}
    slice_ids = [s.slice_id for s in slices]
    slice_counts = {s.slice_id: counts[s.slice_id] for s in slices}
    devices = {
        "embb": ("smartphone", "cpe", "tablet", "camera"),
        "urllc": ("vehicle", "industrial_controller", "drone"),
        "mmtc": ("sensor", "smart_meter", "tracker"),
    }
    mobility = {
        "embb": ("pedestrian", "vehicular", "static"),
        "urllc": ("vehicular", "industrial", "drone"),
        "mmtc": ("static", "static", "low_mobility"),
    }
    base_activity = {"embb": 0.55, "urllc": 0.45, "mmtc": 0.25}

    # chia deu home cell de moi cell co UE
    cell_ids = [c.cell_id for c in cells]
    order = list(cell_ids) * (sum(slice_counts.values()) // len(cell_ids) + 1)
    rng.shuffle(order)
    ues: list[UE] = []
    cursor = 0
    for slice_id in slice_ids:
        for _ in range(slice_counts[slice_id]):
            home = order[cursor % len(order)]
            cursor += 1
            device = str(rng.choice(devices[slice_id]))
            mob = str(rng.choice(mobility[slice_id]))
            speed = {
                "static": 0.0, "pedestrian": 3.0, "low_mobility": 1.0,
                "vehicular": 30.0, "industrial": 0.5, "drone": 15.0,
            }[mob]
            ues.append(UE(
                ue_id=f"UE{len(ues) + 1:04d}",
                home_cell_id=home,
                slice_id=slice_id,
                device_type=device,
                mobility_profile=mob,
                speed_kmh=float(max(0.0, speed + rng.normal(0, 1.0))),
                activity_probability=float(np.clip(
                    base_activity[slice_id] + rng.normal(0, 0.05), 0.05, 0.95
                )),
            ))
    rng.shuffle(ues)
    return ues


def build_nfs(seed: int) -> list[NF]:
    rng = rng_for(seed, "nfs")
    specs = [
        ("AMF-1", "AMF", "region-a", 24.0, 38.0, 8.0, 0.22),
        ("AMF-2", "AMF", "region-b", 22.0, 36.0, 8.5, 0.18),
        ("SMF-1", "SMF", "region-a", 20.0, 34.0, 10.0, 0.20),
        ("SMF-2", "SMF", "region-b", 19.0, 33.0, 10.5, 0.16),
        ("UPF-1", "UPF", "region-a", 34.0, 42.0, 4.0, 0.30),
        ("UPF-2", "UPF", "region-b", 31.0, 40.0, 4.5, 0.24),
        ("NRF-1", "NRF", "region-a", 14.0, 28.0, 5.0, 0.02),
        ("UDM-1", "UDM", "region-a", 17.0, 30.0, 7.0, 0.03),
        ("AUSF-1", "AUSF", "region-a", 11.0, 25.0, 6.0, 0.02),
        ("PCF-1", "PCF", "region-a", 14.0, 29.0, 7.0, 0.02),
        ("NSSF-1", "NSSF", "region-a", 10.0, 24.0, 6.0, 0.01),
        ("NWDAF-1", "NWDAF", "region-a", 30.0, 39.0, 12.0, 0.00),
        ("NEF-1", "NEF", "region-a", 10.0, 26.0, 8.0, 0.01),
    ]
    return [
        NF(
            nf_id=nf_id, nf_type=nf_type, region=region,
            base_cpu_pct=float(np.clip(cpu + rng.normal(0, 1.5), 3, 45)),
            base_mem_pct=float(np.clip(mem + rng.normal(0, 1.5), 10, 55)),
            base_latency_ms=float(max(1.0, latency + rng.normal(0, 0.5))),
            session_weight=weight,
        )
        for nf_id, nf_type, region, cpu, mem, latency, weight in specs
    ]
