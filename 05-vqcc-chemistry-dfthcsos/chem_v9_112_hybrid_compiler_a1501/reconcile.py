# SPDX-License-Identifier: Apache-2.0
"""Reconcile native receipts, table provenance, score inputs and scenario factors."""

from guard import ROOT, peak
from pathlib import Path
import hashlib, json
import numpy as np


def sha(f):
    with open(f, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


D106 = ROOT.parent / "chem_v9_106_gpu_v9_locking_strike"
D100 = ROOT.parent / "chem_astra100_certify_gpu98_260m_allgreen"
O = ROOT.parents[1] / "data/official/verifiers/dfthcsos"
names = ["compressed", "trio", "pair"]
base = load(D100 / "verify_logs/summary.json")["score"]
hand = load(D106 / "loader_handoff.json")["exports"]
tables = {}
fixtures = {}


def confirm(file, r):
    assert sha(file) == r["sha256"]
    assert (
        r["nq"] <= 128
        and r["verified"]
        and not any(
            r[k]
            for k in (
                "selection_errors",
                "word_errors",
                "scratch_errors",
                "phase_errors",
                "z_pow",
            )
        )
    )
    assert r["mutations_total"] == r["mutations_rejected"] > 0
    assert r["simulator_toffoli"] == [r["shots_per_direction"] * r["ccx"]] * 2
    assert r["ccx"] == sum(r["components"].values())
    if r["strict_xor"]:
        assert r["formal_arbitrary_z"] and r["arb_z_probes_passed"] == 4


for name in names:
    p = ROOT / "families" / name
    r = load(p / "summary.json")
    src = Path(r["source"])
    h = hand[src.name]
    assert sha(src) == r["source_sha256"] == sha(p / "submission.npz") == h["sha256"]
    with np.load(src, allow_pickle=False) as z:
        a = z["angle_words"]
        assert np.array_equal(a >> 6, (a >> 5) & 1)
    replay = load(p / "replay.json")
    assert (
        replay["submission_sha256"] == r["submission_sha256"]
        and replay["toffoli_both"] == r["ccx_pass"] * 2
    )
    assert replay["word_sha256"] == hashlib.sha256(a.tobytes()).hexdigest()
    r["whole_family_replay"] = replay
    for line in (p / "SHA256SUMS.txt").read_text().splitlines():
        digest, file = line.split("  ")
        assert sha(p / file) == digest
    assert len(r["loaders"]) == 15
    for k, v in enumerate(r["loaders"]):
        assert v["k"] == k and v["strict_xor"] and v["shots_per_direction"] == 96064
        assert v["tournament"]["rank16"] == h["M16"][k]["rank"]
        confirm(p / f"angle_k_{k}.kmb", v)
        assert v == load(p / f"angle_k_{k}.json") | dict(k=k)
        v["rank8"] = h["M8"][k]["rank"]
        v["rank16"] = h["M16"][k]["rank"]
    P = sum(v["ccx"] for v in r["loaders"])
    L = r["metrics"]["lambda_eff"]
    assert P == r["ccx_pass"] and L * (5751 + 2 * P) * 405 == r["score"]
    assert (
        L * (5751 + 2 * r["beat_limit"]) * 405
        < base
        <= L * (5753 + 2 * r["beat_limit"]) * 405
    )
    r.update(delta_to_100=r["score"] - base, ccx_over_limit=P - r["beat_limit"])
    tables[name] = r
for path in sorted((ROOT / "fixtures").glob("*.kmb")):
    v = load(path.with_suffix(".json"))
    confirm(path, v)
    if path.with_suffix(".npz").exists():
        with np.load(path.with_suffix(".npz")) as z:
            assert (
                hashlib.sha256((z["prev"] ^ z["nxt"]).tobytes()).hexdigest()
                == v["delta_sha256"]
            )
    fixtures[path.stem] = v
allrows = [v for r in tables.values() for v in r["loaders"]]
assert len(allrows) == 45
ranks = [30, 24, 22, 20, 16]
cost = {}
for m in ranks:
    obs = [v["ccx"] for v in allrows if v["rank16"] == m]
    cost[m] = dict(
        min=min(obs), max=max(obs), values=obs, omit=fixtures[f"A1501_m{m}_omit"]["ccx"]
    )
scenarios = []
for m in ranks[1:]:
    for omit in (False, True):
        for F in (7, 9, 10, 11):
            P = (15 - F) * cost[30]["min"] + F * cost[m]["omit" if omit else "min"]
            factor = 405 * (5751 + 2 * P)
            scenarios.append(
                dict(
                    followers=F,
                    m=m,
                    omitted=omit,
                    ccx_pass=P,
                    score_per_unit_lambda=factor,
                    lambda_must_be_less_than_for_240M=240000000 / factor,
                )
            )
peak_comp = max(v["peak_rss"] for v in allrows + list(fixtures.values()))
files = [
    *ROOT.glob("*.py"),
    ROOT / "planes112.dll",
    D100 / "src/planes89.cpp",
    D106 / "loader_handoff.json",
    D106 / "raw_replay.json",
    O / "verify.py",
    O / "scoreinfra/costs_prepare.py",
    O / "scoreinfra/circuits.py",
]
for match, options in [
    ("chem_v9_103*", ["dynamic38.dll", "compile_table.py", "kmb_codec.py"]),
    (
        "chem_v9_108*",
        [
            "window.py",
            "native.py",
            "banks.py",
            "driver.dll",
            "codesign.py",
            "bench.py",
            "mixed_cubic.py",
            "dag82.py",
        ],
    ),
]:
    root = next(ROOT.parent.glob(match))
    files.extend(root / n for n in options)
summary = dict(
    license="Apache-2.0",
    baseline=base,
    beat_baseline=any(r["score"] < base for r in tables.values()),
    best=min(names, key=lambda n: tables[n]["score"]),
    families=tables,
    fixtures=fixtures,
    verified_loaders=len(allrows),
    mutations=sum(v["mutations_total"] for v in allrows),
    shots_each_direction=sum(v["shots_per_direction"] for v in allrows),
    matrix_1501=cost,
    scenario_assumption="Reuse minimum strict dense leader and one measured follower price. No #111 chemistry score.",
    scenarios=scenarios,
    chemistry="SHA256 matched #106 unmodified raw replay records. No FCIDUMP parse in #112.",
    limits=dict(
        cpu_only=True,
        threads_per_worker=1,
        max_concurrent_workers=2,
        chunk_shots=12,
        wsl=False,
        upload=False,
        preliminary_103_calibration_peak_rss_bytes=3278835712,
        cap_bytes=350000000,
        entire_task_cap_met=False,
        compiler_peak_rss_bytes=peak_comp,
        build=load(ROOT / "build.json"),
        whole_family_peak_bytes=max(
            r["whole_family_replay"]["peak_rss"] for r in tables.values()
        ),
    ),
    sources={
        str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f): sha(f) for f in files
    },
)
(ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
for name in names:
    r = tables[name]
    print(
        name,
        r["score"],
        r["ccx_pass"],
        r["beat_limit"],
        r["submission_sha256"],
        [v["ccx"] for v in r["loaders"]],
    )
print("Peak", peak_comp, peak(), summary["mutations"], summary["shots_each_direction"])
print("prices", cost)
for row in scenarios:
    if row["followers"] == 7:
        print(
            row["m"],
            row["omitted"],
            [
                s["ccx_pass"]
                for s in scenarios
                if (s["m"], s["omitted"]) == (row["m"], row["omitted"])
            ],
        )
