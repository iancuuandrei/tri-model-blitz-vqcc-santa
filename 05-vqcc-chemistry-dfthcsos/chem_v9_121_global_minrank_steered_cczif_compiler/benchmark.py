# SPDX-License-Identifier: Apache-2.0
from audit import *
from trials import case
from exact import kc


def isolated(name, p, x, y, extra=None):
    z = decode(p.read_bytes(), (len(x) - 1).bit_length())
    if (ROOT / name / "audit.json").exists():
        info = load(ROOT / name / "audit.json")
        assert info["records"][0]["sha256"] == sha(p.read_bytes())
        return info
    return fixture(
        name,
        x,
        y,
        z,
        dict(input=str(p), source_hash=sha(p.read_bytes()), configuration=extra),
    )


def small():
    for a in [1016, 1021]:
        for r in [16, 20, 24, 30]:
            p = next((ROOT / "pool").glob(f"{a}_{r}_1_0_False_112_14*.kmb"))
            x, y, m = case(a, r)
            isolated(f"dynamic{a}_{r}", p, x, y, load(p.with_suffix(".json")))


def other():
    for a, r, k, p in [
        (1501, 30, 1, D112 / "families/compressed/angle_k_1.kmb"),
        (1501, 20, 14, D112 / "families/compressed/angle_k_14.kmb"),
        (1588, 30, 1, D112 / "fixtures/A1588_actual_leader.kmb"),
        (1588, 20, 1, D112 / "fixtures/A1588_m20.kmb"),
        (1588, 16, 1, D112 / "fixtures/A1588_m16.kmb"),
    ]:
        x, y, m = case(a, r, k)
        assert sha(p.read_bytes()) == load(p.with_suffix(".json"))["sha256"]
        isolated(f"prior{a}_{r}", p, x, y, m)
    for a in [1501, 1588]:
        for r in [16, 20]:
            path = D112 / f"fixtures/A{a}_m{r}_omit.npz"
            z = np.load(path)
            isolated(
                f"omit{a}_{r}",
                path.with_suffix(".kmb"),
                z["prev"].astype("u1"),
                z["nxt"].astype("u1"),
                dict(pair_sha256=sha(path.read_bytes())),
            )


def borrowed():
    name = "borrow1588"
    folder = ROOT / name
    folder.mkdir(exist_ok=True)
    p = next((ROOT / "pool").glob("1588_30_1_4_False_112_19_*.kmb"))
    x, y, _ = case(1588, 30)
    np.savez(folder / "pair.npz", prev=x, nxt=y)
    (folder / "angle_k_0.kmb").write_bytes(p.read_bytes())
    # This isolated involution also works on zero and the XOR difference
    # because both have zero sign parity. Test the actual pair separately.
    verify(folder, x ^ y, False, load(p.with_suffix(".json")))
    actual(p, x, y)


def actual(p, x, y):
    z = circ(p)
    raw = p.read_bytes()
    ns = (len(x) - 1).bit_length()
    ops = decode(raw, ns)
    proof(ops, z.num_qubits, x, y, False)
    proof(ops, z.num_qubits, y, x, False)
    L = c.register_layout([z])
    a = len(x)
    totals = [0, 0]
    for i in range(4):
        addr = np.tile(np.arange(a), 16)
        bits = ((addr[None, :] >> np.arange(ns)[:, None]) & 1).astype(bool)
        sim = km.Simulator(
            batch_size=len(addr),
            debug_print=False,
            counting_operations=True,
            seed=i + 12012,
        )
        sim.use_same_registers_as(z)
        for di, (u, v) in enumerate(((x, y), (y, x))):
            sim.clear_for_shot()
            sim.clear_operation_statistics()
            sim.write_across_shots(L.selection, bits)
            for j, w in enumerate(L.words):
                sim.write_across_shots(
                    w, ((u[addr, j][None, :] >> np.arange(7)[:, None]) & 1).astype(bool)
                )
            sim.do(z)
            c._check_state(sim, z, L, bits, "actual")
            for j, w in enumerate(L.words):
                assert np.array_equal(
                    sim.read_across_shots(w),
                    ((v[addr, j][None, :] >> np.arange(7)[:, None]) & 1).astype(bool),
                )
            totals[di] += int(sim.operation_statistics().num_toffoli_like)
        del sim
    mu = sum(v[0] == "CCX" for v in ops) + 0.5 * sum(v[0] == "CCZ" for v in ops)
    assert all(abs(t / (64 * a) - mu) < 0.02 for t in totals)
    t = dict(
        sha256=sha(raw),
        prev=sha(x.tobytes()),
        nxt=sha(y.tobytes()),
        shots_each=64 * a,
        totals=totals,
        errors=0,
        peak=peak(),
    )
    save(
        (p.parent if p.parent.name != "pool" else ROOT / "borrow1588") / "actual.json",
        t,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        dict(small=small, other=other, borrowed=borrowed)[name]()
