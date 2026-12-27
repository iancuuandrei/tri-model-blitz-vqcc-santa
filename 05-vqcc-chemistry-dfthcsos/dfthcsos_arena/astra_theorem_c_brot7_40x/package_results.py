# SPDX-License-Identifier: Apache-2.0
"""Package the source and verify published hashes, without copying upstream data."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from receipt import HERE as root, sha


def main():
    literature = ["README.md","METHODS.md","LICENSE","INPUTS.sha256","compact.json","probe.json","lean8.npz.sha256"]
    saved = ["ready3.npz","ready3.json","ready7b.npz","ready7b.json","lean8.npz","lean8.json"]
    files = [root / name for name in literature + saved]
    files += sorted(root.glob("*.py")) + sorted(root.glob("*.ps1")) + sorted(root.glob("*.sh"))
    files += sorted((root / "tests").glob("*.py"))
    files += sorted((root / "runs" / "verification").glob("*"))
    files += sorted(root.glob("mirror-*.sha256"))
    for name in ("submission","lean7","control7"):
        label = "official" if name == "submission" else name
        raw = root / f"{name}.raw.json"
        summary = root / f"{label}_verify_receipt.json"
        stamp = root / f"{name}.sha256"
        receipt = json.loads(summary.read_text())
        data = json.loads(raw.read_text())
        assert data["status"] == "PASS" and receipt["raw_receipt_sha256"] == sha(raw)
        assert all(receipt[key] == value for key,value in data.items())
        for member,h in receipt["sha256"].items():
            assert sha(root/member) == h
        audit = root / f"{name}.audit.json"
        if audit.exists():
            a = json.loads(audit.read_text())
            assert a["submission_sha256"] == data["submission_sha256"]
            assert a["angles_toffoli"] == data["resources"]["angles_toffoli"]
            files.append(audit)
        files.extend((raw,summary,stamp))
        certified = root / f"{label}_dfthcsos.zip"
        with ZipFile(certified) as z:
            assert z.testzip() is None
            assert len(z.namelist()) == data["num_circuits"]+1
    bundle = root / "source_and_grids.zip"
    with ZipFile(bundle,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(files):
            z.write(path,root.name + "/" + path.relative_to(root).as_posix())
    with ZipFile(bundle) as z:
        assert z.testzip() is None
    files += sorted(root.glob("*_dfthcsos.zip")) + [bundle]
    lines = [sha(path) + "  " + path.relative_to(root).as_posix() for path in sorted(files)]
    (root/"SHA256SUMS").write_bytes(("\n".join(lines)+"\n").encode())
    print(*[s for s in lines if s.endswith(".zip")],sep="\n")


if __name__ == "__main__":
    main()
