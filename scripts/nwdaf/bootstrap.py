"""Populate the NWDAF volume from a seed archive or directory.

Render persistent disks start empty.  This bootstrap keeps the large Parquet
feature cache and model artifacts out of git while still giving the container a
one-command way to install them:

    NWDAF_SEED_URL=https://.../nwdaf-seed.tar.gz
    NWDAF_SEED_SHA256=<optional>
    NWDAF_SIM_DIR=/app/Rel-19/nwdaf-sim

The archive must contain ``cache/`` and ``models/`` at its root (or one wrapper
directory around them).  A local directory can be used with NWDAF_SEED_PATH.
"""
from __future__ import annotations

import hashlib
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

# Allow `python scripts/nwdaf/bootstrap.py` and `-m nwdaf.bootstrap`.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CFG  # noqa: E402
from rel19.common import log  # noqa: E402


def _ready(sim_dir: Path) -> bool:
    if not (sim_dir / "cache" / "meta.json").exists():
        return False
    for task in ("anomaly", "sla", "forecast", "rootcause"):
        if not (sim_dir / "models" / task / "model.joblib").exists():
            return False
    return True


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    import requests

    log.info("nwdaf bootstrap: downloading %s", url)
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        done = 0
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                done += len(chunk)
                if total and done % (32 * 1024 * 1024) < len(chunk):
                    log.info("nwdaf bootstrap: %d/%d MB", done // (1024 * 1024),
                             total // (1024 * 1024))


def _safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                target = (dest / name).resolve()
                if dest != target and dest not in target.parents:
                    raise RuntimeError(f"unsafe path in archive: {name}")
            zf.extractall(dest)
        return
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"archive contains a link: {member.name}")
            target = (dest / member.name).resolve()
            if dest != target and dest not in target.parents:
                raise RuntimeError(f"unsafe path in archive: {member.name}")
        tf.extractall(dest, filter="data")


def _payload_root(root: Path) -> Path:
    if (root / "cache" / "meta.json").exists() and (root / "models").is_dir():
        return root
    for meta in root.rglob("cache/meta.json"):
        candidate = meta.parent.parent
        if (candidate / "models").is_dir():
            return candidate
    raise RuntimeError("archive không có cache/meta.json và models/")


def _install(src: Path, sim_dir: Path) -> None:
    src = _payload_root(src)
    sim_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / "cache", sim_dir / "cache", dirs_exist_ok=True)
    shutil.copytree(src / "models", sim_dir / "models", dirs_exist_ok=True)
    log.info("nwdaf bootstrap: installed cache/models into %s", sim_dir)


def bootstrap() -> bool:
    """Return True when the volume is ready after this call."""
    sim_dir = Path(CFG["NWDAF_SIM_DIR"])
    force = bool(CFG["NWDAF_BOOTSTRAP_FORCE"])
    if _ready(sim_dir) and not force:
        log.info("nwdaf bootstrap: already ready at %s", sim_dir)
        return True

    seed_path = str(CFG["NWDAF_SEED_PATH"] or "").strip()
    seed_url = str(CFG["NWDAF_SEED_URL"] or "").strip()
    if not seed_path and not seed_url:
        msg = (
            f"NWDAF data chưa có tại {sim_dir}; đặt NWDAF_SEED_URL "
            "(hoặc NWDAF_SEED_PATH) rồi khởi động lại."
        )
        if CFG["NWDAF_BOOTSTRAP_REQUIRED"]:
            raise SystemExit(msg)
        log.warning(msg)
        return False

    try:
        if seed_path:
            src = Path(seed_path)
            if not src.exists():
                raise RuntimeError(f"NWDAF_SEED_PATH không tồn tại: {src}")
            if src.is_dir():
                _install(src, sim_dir)
            else:
                _check_hash(src)
                with tempfile.TemporaryDirectory(prefix="nwdaf-seed-") as tmp:
                    _safe_extract(src, Path(tmp))
                    _install(Path(tmp), sim_dir)
        else:
            with tempfile.TemporaryDirectory(prefix="nwdaf-seed-") as tmp:
                archive = Path(tmp) / "seed"
                _download(seed_url, archive)
                _check_hash(archive)
                extract_dir = Path(tmp) / "extract"
                extract_dir.mkdir()
                _safe_extract(archive, extract_dir)
                _install(extract_dir, sim_dir)
    except Exception as exc:  # noqa: BLE001
        if CFG["NWDAF_BOOTSTRAP_REQUIRED"]:
            raise
        log.error("nwdaf bootstrap failed: %s", exc)
        return False

    if not _ready(sim_dir):
        msg = f"NWDAF bootstrap xong nhưng thiếu cache/models trong {sim_dir}"
        if CFG["NWDAF_BOOTSTRAP_REQUIRED"]:
            raise SystemExit(msg)
        log.error(msg)
        return False
    log.info("nwdaf bootstrap: ready at %s", sim_dir)
    return True


def _check_hash(path: Path) -> None:
    expected = str(CFG["NWDAF_SEED_SHA256"] or "").strip().lower()
    if not expected:
        return
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch: expected {expected}, got {actual}")


if __name__ == "__main__":
    ok = bootstrap()
    raise SystemExit(0 if ok else 1)
