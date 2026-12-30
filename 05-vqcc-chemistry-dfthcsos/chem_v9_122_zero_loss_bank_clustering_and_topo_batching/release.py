# SPDX-License-Identifier: Apache-2.0
"""Build a deterministic #100 replacement and package only verified payloads."""

from guard import *
import zipfile, shutil


def assemble():
    import compile122 as cc

    p = family("champ_best")
    shutil.copyfile(FILES["champ"], p / "submission.npz")
    for k in range(15):
        for suffix in ["kmb", "json"]:
            dst = p / f"angle_k_{k}.{suffix}"
            shutil.copyfile(
                D / ("B10." + suffix) if k == 10 else family("champ") / dst.name, dst
            )
    cc.recover("champ_best")


def release():
    from dfthcsos import verify as v

    p = family("champ_best")
    src = json.loads((p / "recovered.json").read_text())
    chem = json.loads((p / "chemistry.json").read_text())
    assert (
        chem["invariant"]
        and chem["passed"]
        and chem["file_sha256"] == src["npz_sha256"] == sha(FILES["champ"])
    )
    score = v.score_from_metrics(chem["metrics"], src["resources"])
    assert score < 259432880.4229087
    payload = ["submission.npz", "tree_edges.npy"] + [
        f"angle_k_{k}.kmb" for k in range(15)
    ]
    for k, t in enumerate(src["loaders"]):
        assert sha(p / f"angle_k_{k}.kmb") == t["sha256"]
    assert (
        sha(p / "submission.npz") == src["npz_sha256"]
        and sha(p / "tree_edges.npy") == src["tree_sha256"]
    )
    shutil.copyfile(AST / "release/LICENSE", D / "LICENSE")
    (D / "NOTICE").write_text(
        "V9-TITAN 122, 2026. Apache-2.0. Modified B10 using an affine address transform and new two-block schedule. Other KMBs and numerical payload from #100.\n\n"
        + (AST / "release/NOTICE").read_text(encoding="utf8"),
        encoding="utf8",
    )
    path = D / "best.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name in payload + ["LICENSE", "NOTICE"]:
            z = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            archive.writestr(
                z,
                ((p if name in payload else D) / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    with zipfile.ZipFile(path) as a:
        assert len(a.namelist()) == 19 and a.testzip() is None
        for name in payload:
            assert a.read(name) == (p / name).read_bytes()
    receipt = dict(
        zip_sha256=sha(path),
        submission_sha256=src["submission_sha256"],
        score=score,
        delta=score - 259432880.4229087,
        peak_rss=peak(),
        ccx=src["ccx_pass"],
        files=payload,
    )
    dump("release.json", receipt)
    print(receipt)


if __name__ == "__main__":
    if "assemble" in sys.argv:
        assemble()
    if "pack" in sys.argv:
        release()
