"""Create the small NWDAF seed archive used by deployment bootstrap.

    python scripts/nwdaf/export_seed.py --out dist/nwdaf-seed.tar.gz

Only ``cache/`` and ``models/`` are included; raw ``runs/`` stay local.
Upload the archive to S3/R2/GitHub Release and set ``NWDAF_SEED_URL`` on the
Render service.  Optionally record the printed SHA256 in NWDAF_SEED_SHA256.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CFG  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Đóng gói NWDAF cache/models")
    parser.add_argument("--sim-dir", default=str(CFG["NWDAF_SIM_DIR"]))
    parser.add_argument("--out", default="dist/nwdaf-seed.tar.gz")
    args = parser.parse_args()

    sim_dir = Path(args.sim_dir)
    cache = sim_dir / "cache"
    models = sim_dir / "models"
    if not (cache / "meta.json").exists() or not models.is_dir():
        raise SystemExit(f"không thấy cache/meta.json hoặc models/ trong {sim_dir}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tf:
        tf.add(cache, arcname="cache")
        tf.add(models, arcname="models")

    size = out.stat().st_size
    print(f"wrote {out} ({size / 1e6:.1f} MB)")
    print(f"sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
