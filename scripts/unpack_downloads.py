"""Extract DREAM packages from data/downloads/<figshare_article>/ into data/raw/<dataset>/.

Usage: python scripts/unpack_downloads.py [--keep-zips]
Archives are extracted with path-traversal checks. Zips are deleted after a successful
extraction unless --keep-zips is given (saves ~16 GB of disk).
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> list[str]:
    """Extract member by member; corrupt members (bad CRC in the source archive,
    checked against figshare's MD5) are removed and returned instead of aborting."""
    dest = dest.resolve()
    for m in zf.infolist():
        if not str((dest / m.filename).resolve()).startswith(str(dest)):
            raise ValueError(f"unsafe path in archive: {m.filename}")
    bad = []
    for m in zf.infolist():
        try:
            zf.extract(m, dest)
        except zipfile.BadZipFile:
            (dest / m.filename).unlink(missing_ok=True)
            bad.append(m.filename)
    return bad


def main() -> None:
    keep = "--keep-zips" in sys.argv
    summ = pd.read_csv(ROOT / "data/meta/datasets_summary.csv").dropna(subset=["figshare_article"])
    for _, r in summ.iterrows():
        src_dir = ROOT / "data/downloads" / str(int(r.figshare_article))
        if not src_dir.exists():
            continue
        dest = ROOT / "data/raw" / str(r.common_name).replace(" ", "_").replace("&", "and")
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(src_dir.iterdir()):
            if f.suffix.lower() == ".zip":
                if not zipfile.is_zipfile(f):
                    print(f"  incomplete or corrupt: {f.name}")
                    continue
                with zipfile.ZipFile(f) as zf:
                    for b in safe_extract(zf, dest):
                        print(f"  corrupt in source archive, skipped: {b}")
                        with open(ROOT / "data/corrupt_members.txt", "a") as log:
                            log.write(f"{f.name}\t{b}\n")
                if not keep:
                    f.unlink()
            else:
                shutil.copy2(f, dest / f.name)
        n = len(list(dest.rglob("*.edf")))
        print(f"{r.common_name}: {dest.relative_to(ROOT)} ({n} EDF files)")


if __name__ == "__main__":
    main()
