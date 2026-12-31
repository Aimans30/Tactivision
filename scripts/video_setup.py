"""Download the detector and pose weights used by the video worker.

The files are published by OpenMMLab without a stated weight licence (see docs/VIDEO.md).
They are stored under models/video/, which Git ignores, and checked against a pinned
SHA-256.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile

from tactivision.video_analysis import config, models

LIMIT = 200 * 1024 * 1024


def fetch(kind: str) -> None:
    spec = models.WEIGHTS[kind]
    target = models.weight_path(kind)
    if target.is_file() and models.sha256(target) == spec["sha256"]:
        print(f"{target.name}: already present")
        return
    print(f"{target.name}: downloading {spec['url']}")
    with urllib.request.urlopen(spec["url"], timeout=120) as response:
        archive = response.read(LIMIT)
    # Only the single ONNX member is read, and it is written under our own file name.
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        (member,) = [n for n in bundle.namelist() if n.endswith(".onnx")]
        data = bundle.read(member)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(data)
    found = models.sha256(partial)
    if found != spec["sha256"]:
        partial.unlink()
        raise SystemExit(f"{target.name}: checksum mismatch, got {found}")
    partial.replace(target)


def main() -> int:
    for kind in models.WEIGHTS:
        fetch(kind)
    print("weights ready in", config.models_dir())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
