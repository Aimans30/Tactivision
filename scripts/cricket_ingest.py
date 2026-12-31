"""Download the Cricsheet archive (optional) and load it into DuckDB."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from tactivision.cricket import ATTRIBUTION
from tactivision.cricket.config import (
    ARCHIVE_URL,
    DEFAULT_ARCHIVE,
    NAMES_URL,
    USER_AGENT,
    db_path,
)
from tactivision.cricket.ingest import ingest_archive


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    partial.replace(target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--db", type=Path, default=db_path())
    parser.add_argument("--download", action="store_true", help="fetch a fresh archive first")
    args = parser.parse_args()

    if args.download:
        print(f"downloading {ARCHIVE_URL}", flush=True)
        download(ARCHIVE_URL, args.archive)
        download(NAMES_URL, args.archive.with_name("names.csv"))
    result = ingest_archive(args.archive, args.db, progress=lambda m: print(m, flush=True))
    print(result["counts"])
    for failure in result["failures"][:20]:
        print("FAILED", failure, file=sys.stderr)
    print(f"failed files: {len(result['failures'])}")
    print(ATTRIBUTION)
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
