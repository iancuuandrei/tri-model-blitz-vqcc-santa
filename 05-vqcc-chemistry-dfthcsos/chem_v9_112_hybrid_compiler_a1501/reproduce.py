# SPDX-License-Identifier: Apache-2.0
"""Reproduce the audited #106 suites, rank fixtures, and independent carrier trial."""

from v9_hybrid_compile import (
    ROOT,
    D106,
    NAMES,
    read_table,
    compete,
    summarize,
    carrier_plan,
    cached,
)
from audit import verify, save, ends, sha
from engines import w, np, leader, tensor, codec
from follow112 import model, sparse_fixture
import sys, json
import traceback


def get(name):
    return D106 / f"exports/15_95_29_{name}.npz"


def suite(names=NAMES):
    for name in names:
        src = get(name)
        a = read_table(src)
        out = ROOT / "families" / name
        hand = json.loads((D106 / "loader_handoff.json").read_text())["exports"][
            src.name
        ]
        assert hand["sha256"] == sha(src.read_bytes()) and np.array_equal(
            a >> 6, (a >> 5) & 1
        )
        for k in range(15):
            dst = out / f"angle_k_{k}.kmb"
            x, y = ends(a, k)
            if (
                cached(dst, x, y)
                and "folded38_error" not in cached(dst, x, y)[1]["tournament"]
            ):
                continue
            for M in (8, 16):
                assert len(tensor(x ^ y, M)[1]) == hand[f"M{M}"][k]["rank"]
            try:
                compete(
                    x, y, dst, cache=ROOT / "dynamic" / name / dst.name, carrier=True
                )
            except Exception:
                traceback.print_exc()
        if len(list(out.glob("angle_k_*.json"))) == 15:
            summarize(src, out, D106 / "raw_replay.json")


def fixture(name, x, y, **kwargs):
    out = ROOT / "fixtures"
    out.mkdir(exist_ok=True)
    dst = out / (name + ".kmb")
    if (
        dst.exists()
        and dst.with_suffix(".json").exists()
        and "folded38_error" not in dst.with_suffix(".json").read_text()
    ):
        return
    np.savez(out / (name + ".npz"), prev=x, nxt=y)
    compete(x, y, dst, **kwargs)


def prices():
    for m, name, k in [
        (16, "pair", 14),
        (20, "compressed", 14),
        (22, "compressed", 10),
        (24, "compressed", 8),
        (30, "compressed", 0),
    ]:
        x, y = ends(read_table(get(name)), k)
        f = sparse_fixture(x ^ y)
        assert len(model(f)[1]) == m
        fixture(f"A1501_m{m}_omit", x, x ^ f)


def other():
    a = read_table(D106 / "checks/b2joint_3.npz")
    x, y = ends(a, 1)
    fixture("A1588_actual_leader", x, y)
    for m in [16, 20, 22, 24]:
        x, y = w.synth(1588, m)
        fixture(f"A1588_m{m}", x, y)
        fixture(f"A1588_m{m}_omit", x, x ^ sparse_fixture(x ^ y))


def controls():
    for A in [1501, 1588]:
        x, y = w.synth(A, 30)
        r = np.random.default_rng(A).integers(0, 2, ((A + 15) // 16, 5), dtype="u1")
        bias = np.repeat(r, 16, axis=0)[:A] << 6
        x ^= bias
        y ^= bias
        dir = ROOT / "fixtures"
        dir.mkdir(exist_ok=True)
        dst = dir / f"A{A}_carrier.kmb"
        if dst.exists():
            continue
        raw, r = carrier_plan(x, y)
        v = verify(raw, x, y, seed=217, strict=False)
        save(dst, raw, r | v)
        np.savez(dst.with_suffix(".npz"), prev=x, nxt=y)
        print(dst.name, r["components"], v["ccx"], flush=True)


def tail():
    x, y = ends(read_table(get("compressed")), 6)
    e, m = leader(x ^ y, seed=112, speed=3, terminal=True, trace=True)
    raw = codec.encode_kmb(e.ops)
    v = verify(raw, x, y, seed=122)
    rec = m | v | dict(engine="terminal38", components=e.stats)
    path = ROOT / "fixtures" / "A1501_terminal.kmb"
    save(path, raw, rec)
    print("tail", rec, flush=True)
    dst = ROOT / "dynamic" / "compressed" / "angle_k_6.kmb"
    if v["ccx"] < cached(dst, x, y)[1]["ccx"]:
        save(dst, raw, rec)
        f = ROOT / "families" / "compressed" / dst.name
        if f.exists() and v["ccx"] < cached(f, x, y)[1]["ccx"]:
            compete(x, y, f, cache=dst, carrier=True)


if __name__ == "__main__":
    for action in sys.argv[1:]:
        try:
            if action in NAMES:
                suite([action])
            else:
                dict(
                    suite=suite,
                    prices=prices,
                    other=other,
                    controls=controls,
                    tail=tail,
                )[action]()
        except Exception:
            traceback.print_exc()
