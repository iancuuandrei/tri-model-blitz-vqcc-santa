# SPDX-License-Identifier: Apache-2.0
"""Byte replay or independent official simulation, with no writes to upstream trees."""

from base import *
from trials import run, case, stream, d
from sweep import ordered
import mixed, exact, evict, bridge, audit, benchmark
from contextlib import contextmanager


@contextmanager
def scheduling(legacy, cubic):
    prev = d.combo_hmr_schedule
    orig = stream.LEGACY
    try:
        stream.LEGACY = legacy
        if cubic:
            d.combo_hmr_schedule = bridge.terminal
        yield
    finally:
        d.combo_hmr_schedule = prev
        stream.LEGACY = orig


def sources(folder):
    n = folder.name
    z = load(folder / "audit.json")
    meta = z["details"]
    if n in ("release", "original100", "hybrid1219", "original115"):
        a = z["A"]
        w = read(a)
        paths = (
            [D100 / f"release/angle_k_{k}.kmb" for k in range(15)]
            if a == 1473
            else prev1219()
        )
        for k, p in enumerate(paths):
            if n == "release" and k == 10:
                raw, _ = exact.solve(k)
            elif n == "hybrid1219" and str(k) in meta:
                ops, _ = run(*meta[str(k)]["config"], override=ordered)
                raw = audit.encode(ops, 11)
            else:
                raw = p.read_bytes()
            yield k, raw, w
        return
    with np.load(folder / "pair.npz") as data:
        x, y = data["prev"], data["nxt"]
    if n.startswith(("prior", "omit")) or n == "projection115":
        path = Path(meta["input"])
        assert path.parent in (
            D112 / "fixtures",
            D112 / "families/compressed",
            D115 / "steered/1219_J5_r30_K0",
        )
        yield 0, path.read_bytes(), x ^ y
        return
    if n.startswith(("steer", "control", "exact44", "full1219")):
        xx, yy, ops, _ = mixed.replay(*meta["config"])
        assert np.array_equal(xx, x) and np.array_equal(yy, y)
    elif n.startswith(("stage", "cczif", "held", "redo")):
        ops, _ = evict.emit(
            x, y, meta["groups"], meta["mode"], meta["seed"], bool(meta["carriers"])
        )
    elif n == "projection121":
        e, _ = stream.leader(
            y, seed=184, cap=15, speed=0.8, override=ordered, locksize=16
        )
        ops = e.ops
    else:
        cfg = meta.get("configuration", meta)["config"]
        with scheduling(n.startswith(("borrow", "dynamic")), n.startswith("bridge")):
            ops, _ = run(
                *cfg,
                override=ordered
                if n.startswith("joint") or n == "bridge1501"
                else None,
            )
    yield 0, audit.encode(ops, z["ns"]), x ^ y


def replay(n, simulate=False):
    folder = ROOT / n
    z = load(folder / "audit.json")
    for k, raw, w in sources(folder):
        p = folder / f"angle_k_{k}.kmb"
        assert sha(raw) == z["records"][k]["sha256"], (n, k, "non-identical build")
        if not p.exists():
            p.write_bytes(raw)
        assert raw == p.read_bytes()
    if simulate:
        strict = "auto" if len(z["records"]) > 1 else z["records"][0]["strict_xor"]
        if (folder / "actual.json").exists():
            if n == "borrow1588":
                x, y = ends(1588, 1)
            else:
                with np.load(folder / "pair.npz") as pair:
                    x, y = pair["prev"], pair["nxt"]
            benchmark.actual(p, x, y)
        info = audit.verify(folder, w, strict, z["details"])
        assert info["observed_mean_pass"] == z["observed_mean_pass"]
    print(n, "byte-identical", len(z["records"]), peak(), flush=True)
    return len(z["records"])


if __name__ == "__main__":
    names = [x for x in sys.argv[1:] if x != "--simulate"] or ["release"]
    if names == ["all"]:
        names = [p.parent.name for p in sorted(ROOT.glob("*/audit.json"))]
    checks = {n: replay(n, "--simulate" in sys.argv) for n in names}
    if len(checks) > 10:
        save(
            "rebuild.json",
            dict(checked=checks, peak=peak(), simulate="--simulate" in sys.argv),
        )
