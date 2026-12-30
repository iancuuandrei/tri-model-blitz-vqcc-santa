# SPDX-License-Identifier: Apache-2.0
"""Family compiler and byte-checked replay for V10 #124, A1473 enabled by #129."""

from atlas import synthetic
from stream47 import *
from wide import global_variant
from verify47 import audit, chunks, serialize
import argparse, gc


def variants(z, mode, seed=124, try_cubic=False):
    if mode == "sign":
        assert signok(z)
    v = z ^ ((z & 32) << 1) if mode == "sign" else z
    m = contract(v)
    L = m[-1]
    r = len(m[1])
    if r <= 16 or (L <= 10 and r <= 20):
        q = global_variant(z, mode, seed)
        if q:
            yield q
    if try_cubic and L == 15 and r >= 20:
        cubic_plan = plan(m, "cubic", seed)
        for setting in (False, True):
            yield emit(v, m, "cubic", cubic_plan, mode == "sign", seed, setting)
    keys = [DEFAULT[L]]
    if L == 10:
        keys += ["64"]
    if L == 15 and r <= 24:
        keys += ["78"]
    if L == 8:
        keys += ["8"]
    for key in keys:
        stages = plan(m, key, seed)
        yield emit(v, m, key, stages, mode == "sign", seed)
        if len(stages) > 1:
            yield emit(v, m, key, stages, mode == "sign", seed, True, True)


def best(z, mode, seed=124, try_cubic=False):
    return min(variants(z, mode, seed, try_cubic), key=lambda q: (q[1]["expected"], len(q[0].ops)))


def read_words(path):
    path = safe(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            x = data["angle_words"]
    elif path.suffix == ".npy":
        x = np.load(path, allow_pickle=False)
    else:
        raise ValueError("use .npz with angle_words or .npy")
    if (
        x.ndim != 2
        or len(x) not in (1473, 1501, 1588, 1714)
        or x.shape[1] != 75
        or x.dtype.kind not in "ui"
        or x.min() < 0
        or x.max() > 127
    ):
        raise ValueError("expected (1473/1501/1588/1714,75) integer seven-bit words")
    return x.astype("u1")


def family(words, j, mode, out, src, seed=124, repeats=16, try_cubic=False):
    if mode == "sign" and not signok(words):
        raise ValueError("sign borrowing requires bit 6 == bit 5")
    folder = directory(out)
    if any(folder.iterdir()):
        raise ValueError("choose a new output directory to avoid mixing families")
    np.save(folder / "words.npy", words)
    meta = []
    for k, x, y in chunks(words, j):
        e, info = best(x ^ y, mode, seed, try_cubic)
        (folder / f"angle_k_{k}.kmb").write_bytes(serialize(e.ops, j))
        meta.append(info)
        del e
        gc.collect()
        print(folder.name, "emitted", k, info["plan"], peak(), flush=True)
    save(folder / "plans.json", dict(meta=meta, identity=src, J=j, mode=mode))
    z = audit(folder, words, j, mode, meta, src, repeats=repeats)
    print(
        folder.name,
        "VERIFIED",
        z["expected_one_way"],
        z["observed_mean_one_way"],
        peak(),
        flush=True,
    )
    return z


def synth_family(j):
    a = 1588
    prev = np.zeros((a, j), "u1")
    cols = []
    # Full mixed rank at B0. For J=4 keep its fourth field within L8,
    # enabling the final three-word batch to clear that lane with L8 too.
    for k in range((75 + j - 1) // j):
        r, L = (6 * j, 15) if k == 0 else (12, 12 if j == 5 else 8)
        _, delta, _ = synthetic(a, j, r, L, k + 1)
        if j == 4 and not k:
            delta[:, 3] = synthetic(a, j, 24, 8, 1)[1][:, 3]
        if j == 4 and k == 18:
            last = prev[:, 3]
            extra = synthetic(a, j, 24, 8, 19)[1][:, 0]
            delta = np.column_stack([extra, extra ^ last, extra ^ ((last & 15) << 1), last])
        m = contract(delta)
        assert len(m[1]) == r and m[-1] == L and signok(delta)
        prev = prev ^ delta
        cols.append(prev)
    w = np.concatenate(cols, axis=1)
    assert not w[:, 75:].any()
    return w[:, :75].copy()


def replay(folder, repeats=None):
    f = (ROOT / folder).resolve()
    assert f.is_relative_to(ROOT) and f != ROOT
    old = load(f / "audit.json") if (f / "audit.json").is_file() else None
    if old:
        j, mode, identity = old["J"], old["mode"], old["identity"]
        meta = [r["plan"] for r in old["records"]]
        for r in old["records"]:
            assert sha((ROOT / r["path"]).read_bytes()) == r["sha256"]
        repeats = repeats or old["recovery"][0]["repeats"]
    else:
        z = load(f / "plans.json")
        j, mode, identity, meta = z["J"], z["mode"], z["identity"], z["meta"]
    if (f / "pair.npz").exists():
        with np.load(f / "pair.npz", allow_pickle=False) as p:
            words = p["prev"] ^ p["nxt"]
    else:
        words = read_words(f / "words.npy")
    z = audit(f, words, j, mode, meta, identity, write=not old, repeats=repeats or 16)
    if old:
        for key in ("words_sha256", "digest_kmb", "expected_one_way"):
            assert z[key] == old[key]
        if old["recovery"][0]["repeats"] == repeats:
            assert z["observed_mean_one_way"] == old["observed_mean_one_way"]
    print(f.name, "VERIFIED replay", z["observed_mean_one_way"], peak(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    for name in ("compile", "synthetic", "replay"):
        p = sub.add_parser(name)
        if name == "replay":
            p.add_argument("folder")
            continue
        if name == "compile":
            p.add_argument("path", type=Path)
        p.add_argument("--J", type=int, choices=[4, 5], required=True)
        p.add_argument("--mode", choices=["strict", "sign"], default="strict")
        p.add_argument(
            "--try-cubic",
            action="store_true",
            help="also try a transient quadratic and conditional CCZ on dense rank >=20",
        )
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=124)
        p.add_argument("--chunk", type=int, choices=[4, 8, 16], default=16)
    args = parser.parse_args()
    if args.task == "replay":
        return replay(args.folder)
    if args.task == "compile":
        words = read_words(args.path)
        src = dict(
            kind="user_export", path=str(args.path.resolve()), sha256=sha(args.path.read_bytes())
        )
    else:
        words = synth_family(args.J)
        src = dict(
            kind="synthetic_family", description="B0 dense and remaining r12 L12 at J5 or L8 at J4"
        )
    family(words, args.J, args.mode, args.out, src, args.seed, args.chunk, args.try_cubic)

