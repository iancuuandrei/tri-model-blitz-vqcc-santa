# SPDX-License-Identifier: Apache-2.0
"""Matched pricing on exports, previous paired fixtures, and nested synthetic ANFs."""

from stream47 import *
from verify47 import audit, chunks, serialize

S = ROOT.parent
D106 = S / "chem_v9_106_gpu_v9_locking_strike"
D111 = S / "chem_v9_111_gpu_15x95_deepfollowers_and_24x63"
D112 = S / "chem_v9_112_hybrid_compiler_a1501"
real = {
    "compressed": D106 / "exports/15_95_29_compressed.npz",
    "F02": D111 / "exports/15_95_29_F02_L12_fit_one20_2_1.npz",
    "diagnostic": D106 / "checks/b2joint_3.npz",
}


def reference(name, j, k):
    src = real[name]
    r = next(r for r in load(src.parents[1] / "raw_replay.json")["checks"] if r["file"] == str(src))
    assert r["sha256"] == sha(src.read_bytes()) and r["chemistry_pass"] == (name != "diagnostic")
    with np.load(src, allow_pickle=False) as data:
        w = data["angle_words"].astype("u1")
    _, x, y = list(chunks(w, j))[k]
    return (
        x,
        y,
        dict(
            kind=name,
            batch=k,
            source=r["file"],
            sha256=r["sha256"],
            prior_chemistry_pass=r["chemistry_pass"],
            prior_metrics=r["official"],
            receipt_sha256=sha((src.parents[1] / "raw_replay.json").read_bytes()),
        ),
    )


def fixture(name):
    path = D112 / "fixtures" / (name + ".npz")
    with np.load(path, allow_pickle=False) as pair:
        return (
            pair["prev"].astype("u1"),
            pair["nxt"].astype("u1"),
            dict(kind="fixture112", source=str(path), sha256=sha(path.read_bytes())),
        )


def synthetic(a, j, r, L, offset=0):
    # Schedule-independent random high coefficients, full rank fanout, and
    # independent pure high biases, so fixed ranks do not make output bits dead.
    seed = 12400000 + 100 * a + r + offset * 1000000
    rng = np.random.default_rng(seed)
    H = (a + 15) // 16
    w = j * 6
    M = rng.integers(0, 2, (H, 16, r), dtype="u1")
    M[:, [i for i in range(16) if i not in MASKS[L]]] = 0
    basis = np.hstack([np.eye(r, dtype="u1"), rng.integers(0, 2, (r, w - r), dtype="u1")])
    basis = basis[:, rng.permutation(w)]
    z = M @ basis & 1
    z[:, 0] = rng.integers(0, 2, (H, w), dtype="u1")
    for b in (1, 2, 4, 8):
        for i in range(16):
            if i & b:
                z[:, i] ^= z[:, i ^ b]
    bits = z.reshape(-1, j, 6)[:a]
    y = np.packbits(bits, axis=-1, bitorder="little")[:, :, 0]
    y |= (y & 32) << 1
    return np.zeros_like(y), y, dict(kind="synthetic", seed=seed, offset=offset)


def case(a, j, r, L):
    if (r, L) == (6 * j, 15):
        if a == 1588:
            return reference("diagnostic", j, 1)
        if a == 1501:
            return reference("compressed", j, 1)
    if a == 1501 and j == 5:
        if (r, L) == (20, 15):
            return reference("compressed", j, 14)
        if (r, L) == (16, 12):
            return reference("F02", j, 14)
        if (r, L) == (20, 12):
            return fixture("A1501_m20_omit")
    if a == 1588 and j == 5 and r in (16, 20, 24) and L in (12, 15):
        return fixture(f"A1588_m{r}" + ("_omit" if L == 12 else ""))
    return synthetic(a, j, r, L)


def choose(z, mode, seed=124, plans=None):
    if mode == "sign":
        assert signok(z)
    v = z ^ ((z & 32) << 1) if mode == "sign" else z
    m = contract(v)
    L = m[-1]
    r = len(m[1])
    if not plans:
        plans = [DEFAULT[L]]
        if L == 15 and r <= 24:
            plans.append("78")
        if L == 8 and r >= 12:
            plans.append("8")
    contenders = []
    for key in plans:
        p = plan(m, key, seed)
        e, info = emit(v, m, key, p, mode == "sign", seed)
        contenders.append((e, info))
    return min(contenders, key=lambda q: (q[1]["expected"], len(q[0].ops)))


def isolated(tag, x, y, src, mode, r=None, L=None, plans=None):
    folder = directory(Path("cases") / (tag + "_" + mode))
    z = x ^ y
    assert signok(x) and signok(y)
    if (folder / "audit.json").is_file():
        result = load(folder / "audit.json")
        assert result["words_sha256"] == sha(z.tobytes()) and result["records"][0]["sha256"] == sha(
            (folder / "angle_k_0.kmb").read_bytes()
        )
        return result
    e, info = choose(z, mode, plans=plans)
    assert (r is None or r == info["rank"]) and (L is None or L == info["L"]), (r, L, info)
    (folder / "angle_k_0.kmb").write_bytes(serialize(e.ops, z.shape[1]))
    np.savez(folder / "pair.npz", prev=x, nxt=y)
    src = src | dict(
        prev_sha256=sha(x.tobytes()),
        nxt_sha256=sha(y.tobytes()),
        recovery_basis="zero to XOR delta and back",
    )
    result = audit(folder, z, z.shape[1], mode, [info], src)
    print(
        tag,
        mode,
        info["plan"],
        info["components"],
        result["observed_mean_one_way"],
        round(result["seconds"], 2),
        peak(),
        flush=True,
    )
    return result


def grid():
    for a in (1588, 1501, 1714):
        for j in (5, 4):
            for r in [6 * j] + ([24] if j == 5 else []) + [20, 16, 14, 12]:
                for L in [15, 12, 8, 10] if r in (12, 14, 16, 20) else [15, 12, 8]:
                    yield a, j, r, L


def run():
    rows = list(grid())
    rows.sort(
        key=lambda t: (
            0
            if t[0] == 1588
            else 1
            if t[0] == 1501 and t[1] == 5 and t[2:] in [(30, 15), (16, 12), (20, 15), (20, 12)]
            else 2
            if t[0] == 1714
            else 3,
            0
            if t[3] == 15 and t[2] == 6 * t[1]
            else 1
            if t[3] == 8 and t[2] == 12
            else 2
            if t[3] in [12, 15]
            else 3,
        )
    )
    for a, j, r, L in rows:
        tag = f"A{a}_J{j}_r{r}_L{L}"
        try:
            x, y, src = case(a, j, r, L)
            for mode in ("strict", "sign"):
                isolated(tag, x, y, src, mode, r, L)
        except Exception:
            import traceback

            print("ERROR", tag, flush=True)
            traceback.print_exc()
    for mode in ("strict", "sign"):
        isolated("F02_B12", *reference("F02", 5, 12), mode, 20, 15)


if __name__ == "__main__":
    run()
