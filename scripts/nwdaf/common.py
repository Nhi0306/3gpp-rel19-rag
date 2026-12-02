"""Ham dung chung cho simulator."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import numpy as np


def rng_for(seed: int, name: str) -> np.random.Generator:
    """RNG doc lap theo (seed, ten thanh phan) de tai lap on dinh."""
    h = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def window_ramp(n: int, edge: int = 4) -> np.ndarray:
    """Ramp 0->1->0 cho cua so ngan, tranh buoc nhay khong thuc te."""
    if n <= 0:
        return np.zeros(0, dtype=float)
    edge = max(1, min(edge, n // 2 or 1))
    x = np.arange(n, dtype=float)
    up = np.clip(x / edge, 0.0, 1.0)
    down = np.clip((n - 1 - x) / edge, 0.0, 1.0)
    return np.minimum(up, down)


def category_from_value(value: float, low: float, high: float,
                       critical: float | None = None) -> str:
    if critical is not None and value >= critical:
        return "critical"
    if value >= high:
        return "high"
    if value >= low:
        return "medium"
    return "low"


def severity_from_category(category: str) -> str:
    return {
        "critical": "critical",
        "high": "high",
        "medium": "medium",
        "low": "low",
        "normal": "none",
        "none": "none",
        "met": "none",
        "at_risk": "medium",
        "violated": "high",
        "excellent": "none",
        "good": "none",
        "fair": "medium",
        "poor": "high",
        "suspicious": "medium",
        "abnormal": "high",
    }.get(category, "none")
