# SPDX-License-Identifier: Apache-2.0
"""Create deterministic submissions, then stage the actual archived bytes for the CLI."""

import hashlib
import sys
import zipfile
from pathlib import Path


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def extract(folder, archive, stage):
    folder, archive, stage = map(Path, (folder, archive, stage))
    files = sorted(p.name for p in folder.iterdir())
    assert set(files) == {"submission.npz"} | {f"angle_k_{i}.kmb" for i in range(len(files) - 1)}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in files:
            meta = zipfile.ZipInfo("dfthcsos/" + name, (2026, 1, 1, 0, 0, 0))
            meta.create_system = 3
            meta.external_attr = 0o100644 << 16
            z.writestr(
                meta,
                (folder / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=5,
            )
    stage.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        for name in files:
            data = z.read("dfthcsos/" + name)
            assert data == (folder / name).read_bytes()
            (stage / name).write_bytes(data)
    print(sha(archive.read_bytes()), archive)


if __name__ == "__main__":
    extract(*sys.argv[1:])
