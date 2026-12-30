# SPDX-License-Identifier: Apache-2.0
from base import *
from exact import transform, each, Lin, dot, pack, d, kc
import guard

guard.ROOT = D112
import engines as E

guard.ROOT = ROOT
import stream
from audit import proof, encode
from bench import synth

D111 = S / "chem_v9_111_gpu_15x95_deepfollowers_and_24x63"


def case(a, r, k=1):
    if a <= 1024:
        return (*synth(a, r), dict(source="synthetic108", seed=a * 10 + r))
    if a == 1501 and r == 16:
        file = next((D111 / "exports").glob("*F02_L12_fit_one20*"))
        r0 = next(
            z
            for z in load(D111 / "raw_replay.json")["checks"]
            if z["file"] == str(file)
        )
        assert r0["strict_pass"] and r0["sha256"] == sha(file.read_bytes())
        w = np.load(file)["angle_words"].astype("u1")
        return w[:, 65:70], w[:, 70:75], r0 | dict(k=14)
    if a == 1588 and r != 30:
        path = D112 / f"fixtures/A1588_m{r}.npz"
        z = np.load(path)
        return (
            z["prev"].astype("u1"),
            z["nxt"].astype("u1"),
            dict(source=str(path), sha256=sha(path.read_bytes())),
        )
    if a == 1501 and r == 20:
        k = 14
    return (*ends(a, k), dict(source=str(a), k=k))


def run(
    a,
    r,
    k=1,
    borrow=0,
    terminal=False,
    seed=112,
    cap=14,
    trace=False,
    nseeds=1,
    locksize=11,
    speed=0.7,
    override=None,
):
    p, n, meta = case(a, r, k)
    t = time.time()
    cx = [("CX", 16 + 7 * j, 17 + 7 * j) for j in range(5)]
    z = p ^ n
    if borrow:
        z = transform(z)
    e, m = stream.leader(
        z,
        seed=seed,
        terminal=terminal,
        trace=trace,
        borrow=borrow,
        nseeds=nseeds,
        cap=cap,
        locksize=locksize,
        speed=speed,
        override=override,
    )
    ops = e.ops
    if borrow:
        ops = cx + ops + cx
    if a <= 1024:

        def move(q):
            return 127 if q == 10 else q if q < 10 else q - 1

        ops = [
            (op[0], *(move(v) for v in op[1:]))
            if op[0] in ("CX", "CCX", "X")
            else (op[0], *(move(v) for v in op[1:-1]), op[-1])
            for op in ops
        ]
    proof(ops, 128, p, n, not borrow)
    if borrow:
        proof(ops, 128, n, p, False)
    m.update(
        config=[a, r, k, borrow, terminal, seed, cap, False, nseeds, locksize, speed],
        fixture=meta,
        stats=e.stats,
        seconds=time.time() - t,
        peak=peak(),
    )
    return ops, m


def attempt(
    a,
    r,
    k=1,
    borrow=0,
    terminal=False,
    seed=112,
    cap=14,
    trace=False,
    nseeds=1,
    locksize=11,
    speed=0.7,
    override=None,
    name=None,
):
    cfg = [a, r, k, borrow, terminal, seed, cap, trace, nseeds, locksize, speed]
    print("trial", cfg, flush=True)
    ops, m = run(*cfg, override=override)
    path = ROOT / "pool" / ((name or "_".join(map(str, cfg))) + ".kmb")
    path.parent.mkdir(exist_ok=True)
    raw = encode(ops, (a - 1).bit_length())
    path.write_bytes(raw)
    m.update(sha256=sha(raw))
    save(path.with_suffix(".json"), m)
    print("symbolic", path.stem, m["stats"], m["seconds"], peak(), flush=True)


def many(configs):
    import traceback

    for cfg in configs:
        try:
            attempt(*cfg)
        except Exception:
            traceback.print_exc()
        gc.collect()


if __name__ == "__main__":
    if "small" in sys.argv:
        many([(a, r) for a in (1016, 1021) for r in (30, 24, 20, 16)])
    if "large" in sys.argv:
        many(
            [
                (1588, 30, 1, 4, False, 112, 13, True),
                (1501, 30, 1, 4, True, 112, 14, True),
                (1219, 30, 0, 0, True, 112, 15),
                (1473, 30, 0, 0, True, 112, 14),
            ]
        )
