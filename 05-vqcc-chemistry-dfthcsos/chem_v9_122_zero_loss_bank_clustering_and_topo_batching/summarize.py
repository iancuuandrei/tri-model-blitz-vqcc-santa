# SPDX-License-Identifier: Apache-2.0
"""Reconcile receipts to current bytes, independently recompute ranks and price."""

from metrics import *
from dfthcsos import verify as v
from dfthcsos.scoreinfra import circuits as c
import kickmix, zipfile, scipy, math, platform


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


names = [
    "champ",
    "champ_best",
    "champ_row",
    "champ_preserved",
    "champ_cluster",
    "margin",
    "margin_cluster",
    "margin_planes",
    "margin_cells",
    "margin_rank20",
    "F03",
    "F03_cluster",
    "F07",
    "F07_cluster",
    "b24",
    "b24_cluster",
]
cohort = (
    ["champ_repair", "champ_polishrepair", "margin_control", "margin_polishcontrol"]
    + ["margin_repair" + str(k) for k in range(1, 6)]
    + ["margin_multi" + str(k) for k in range(4, 11)]
    + ["margin_polishmulti" + str(k) for k in range(5, 11)]
    + ["margin_locked9", "margin_locked10", "margin_pair20"]
)


def check(name, run=True):
    p = family(name)
    src = p / "submission.npz"
    if name in FILES:
        assert sha(src) == sha(FILES[name])
    with np.load(src) as z:
        a = z["angle_words"]
        e = z["tree_edges"]
        shape = z["W"].shape
        assert np.array_equal(e, np.load(p / "tree_edges.npy"))
    seen = {0}
    for l, r in e:
        assert l in seen and r not in seen
        seen.add(r)
    assert len(seen) == 76
    digest = sha(src)
    m = analyze(a)
    out = dict(
        sha256=digest,
        words_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
        tree_sha256=sha(p / "tree_edges.npy"),
        shape=shape,
        A=len(a),
        structure=m,
        rooted_parent_before_child=True,
    )
    if (p / "plan.json").exists():
        plan = read(p / "plan.json")
        assert plan.get("npz_sha256", digest) == digest
        out["plan"] = plan
    if (p / "chemistry.json").exists():
        chem = read(p / "chemistry.json")
        assert chem["file_sha256"] == digest
        out["chemistry"] = chem
    if not run:
        return out
    rec = read(p / "recovered.json")
    assert (
        rec["npz_sha256"] == digest
        and rec["words_sha256"] == out["words_sha256"]
        and rec["tree_sha256"] == out["tree_sha256"]
    )
    assert rec["shots_per_address"] == 64 and rec["addresses"] == len(a)
    assert len(rec["loaders"]) == 15 and sum(rec["ccx"]) == rec["ccx_pass"]
    assert rec["resources"]["angles_toffoli"] == 2 * rec["ccx_pass"]
    for i, (r, d) in enumerate(zip(rec["loaders"], delta(a).transpose(1, 0, 2))):
        assert sha(p / f"angle_k_{i}.kmb") == r["sha256"]
        assert r["delta_sha256"] == hashlib.sha256(d.tobytes()).hexdigest()
        assert (
            r["nq"] <= 128
            and r["z_pow"] == 0
            and r["mutations_total"] == r["mutations_rejected"] > 0
        )
        assert r["ccx"] == rec["ccx"][i]
    assert all(
        rec[k] == 0
        for k in ("phase_errors", "scratch_errors", "word_errors", "selection_errors")
    )
    if "_" in name and name != "margin_rank20":
        assert chem["invariant"]
    score = v.score_from_metrics(chem["metrics"], rec["resources"])
    assert math.isfinite(score) == chem["passed"]
    out.update(
        verification=rec,
        ccx_pass=rec["ccx_pass"],
        official_score=score if math.isfinite(score) else None,
        official_rejection=v.rejection_reason(chem["metrics"], rec["resources"]),
        mutations=sum(r["mutations_total"] for r in rec["loaders"]),
    )
    return out


def pins():
    obj = [
        v.__file__,
        c.__file__,
        kickmix.__file__,
        VER / "dfthcsos/scoreinfra/costs_prepare.py",
    ]
    for root, files in [
        (
            AST / "src",
            "follow100.py leader.py cache89.py gates77.py columns93.py council96.py follower93.py planes89.cpp",
        ),
        (
            ROOT,
            "audit.py v9_hybrid_compile.py engines.py follow112.py fold112.py planes112.dll",
        ),
        (
            S / "chem_v9_103_dynamic38_compiler",
            "compile_table.py kmb_codec.py dynamic38.dll",
        ),
        (
            S / "chem_v9_108_sub185_nonlinear_compiler",
            "native.py window.py codesign.py bench.py mixed_cubic.py dag82.py banks.py driver.dll",
        ),
    ]:
        obj.extend(root / n for n in files.split())
    return {str(path): sha(path) for path in obj}


def archive_row():
    f = family("champ_row")
    file = D / "reordered_3602.zip"
    with zipfile.ZipFile(D / "best.zip") as archive, zipfile.ZipFile(file, "w") as new:
        for path in archive.namelist():
            content = (
                (f / path).read_bytes()
                if path not in ("LICENSE", "NOTICE")
                else archive.read(path)
            )
            if path == "NOTICE":
                content = (
                    b"Physical variant. The selection permutation also changes all 15 circuit wrappers and numerical row order.\n"
                    + content
                )
            new.writestr(
                zipfile.ZipInfo(path, (2026, 1, 1, 0, 0, 0)),
                content,
                compress_type=zipfile.ZIP_DEFLATED,
            )
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None and len(z.namelist()) == 19
        for n in z.namelist():
            if n not in ("LICENSE", "NOTICE"):
                assert z.read(n) == (f / n).read_bytes()
    return sha(file)


def main():
    out = {}
    peaks = []
    for name in names:
        z = check(name)
        base = out.get(name.split("_")[0], z)
        z["ccx_delta"] = z["ccx_pass"] - base["ccx_pass"]
        z["score_delta"] = (
            None
            if z["official_score"] is None
            else z["official_score"] - base["official_score"]
        )
        out[name] = z
        peaks.extend(
            [z["chemistry"]["rss_peak"], z["verification"]["peak_rss"]]
            + [r["peak_rss"] for r in z["verification"]["loaders"]]
        )
        m = z["structure"]
        print(
            name,
            m["M16"]["total"],
            m["M8"]["total"],
            z["ccx_pass"],
            z["ccx_delta"],
            z["official_score"],
            z["score_delta"],
            z["mutations"],
            flush=True,
        )
    other = {n: check(n, False) for n in cohort}
    archive = read("release.json")
    assert (
        sha("best.zip") == archive["zip_sha256"]
        and archive["score"] == out["champ_best"]["official_score"]
    )
    ref = S / "chem_v9_118_neon_repair_nearmisses_87_doorA_r9/results_nm2.json"
    older = read(ref)
    receipt = dict(
        verdict="REVISE",
        release=archive,
        physical_zip_sha256=archive_row(),
        B10=read("B10.json"),
        families=out,
        probes=other,
        prior118=dict(
            path=str(ref),
            sha256=sha(ref),
            historical={
                k: older[k]["steps"][1] for k in ["attack_2a_M16", "attack_2a_M8"]
            },
        ),
        inputs={n: dict(path=str(p), sha256=sha(p)) for n, p in FILES.items()},
        dependencies=pins(),
        sources={p.name: sha(p) for x in ("*.py", "*.ps1") for p in D.glob(x)},
        environment=dict(
            platform=platform.platform(),
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            hard_working_set_limit_max_bytes=264000000,
            peak_rss_bytes=max(peaks + [peak()]),
            peak_scope="individual native Windows processes, not the sum of concurrent processes",
            cpu_only=True,
            threads_per_library=1,
        ),
        mutation_total=sum(z["mutations"] for z in out.values()),
        loader_executions_per_direction=sum(z["A"] * 15 * 64 for z in out.values()),
    )
    dump("results.json", receipt)
    print(
        receipt["environment"],
        receipt["mutation_total"],
        receipt["loader_executions_per_direction"],
    )


if __name__ == "__main__":
    main()
