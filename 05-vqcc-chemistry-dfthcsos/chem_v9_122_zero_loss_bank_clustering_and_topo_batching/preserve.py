# SPDX-License-Identifier: Apache-2.0
"""A complete #100 reordering that retains all seven trained followers."""

from guard import *


def plan():
    from optimizer import save_variant, topo, analyze

    z = np.load(FILES["champ"])
    q = z["angle_words"]
    e = z["tree_edges"]
    i = np.arange(len(q))
    # Enumerate high-bit transvections preserving every physical group.
    group = np.maximum(-1, (i - 76) // 127)
    wins = []
    for j in (4, 5, 6, 7, 8, 9, 10):
        for m in range(16, 4096, 16):
            if (m >> j) & 1:
                continue
            ix = i ^ (((np.bitwise_count((i | 2048) & m) & 1).astype(int)) << j)
            if ix.max() >= len(q) or not np.array_equal(group, group[ix]):
                continue
            # Preserve the M16 basis. Prefer smaller Gray distances between
            # adjacent full banks, with a tie break by the address masks.
            g = q[ix] ^ (q[ix] >> 1)
            obj = int(np.bitwise_count(g[16:] ^ g[:-16]).sum())
            wins.append((obj, j, m))
    _, j, m = min(wins)
    ix = i ^ (((np.bitwise_count((i | 2048) & m) & 1).astype(int)) << j)
    ops = [("CX", k, j) for k in range(11) if m >> k & 1]
    if m >> 11:
        ops.append(("X", j))
    perm, log = topo(q[ix], e, list(range(1, 15)), same_lane=True)
    flips = (np.add.reduceat(q[ix, 0] >> 6, np.arange(0, len(q), 16)) > 8)[i // 16]
    save_variant(
        "champ",
        "champ_preserved",
        ix,
        perm,
        flips,
        dict(candidates=wins, ops=ops, topo=log),
    )
    a = analyze(q[ix][:, perm])
    assert a["M16"]["total"] == 368 and list(a["L12"]) == [10, 12, 14]


def emit(name="champ_preserved"):
    import compile122 as cc

    folder, a = cc.base(name)
    old = np.load(FILES["champ"])["angle_words"]
    rec = json.loads((folder / "plan.json").read_text())
    ix = np.array(rec["row_new_to_old"])
    ops = [tuple(o) for o in rec["ops"]]
    for k in range(15):
        dst = folder / f"angle_k_{k}.kmb"
        x, y = cc.ends(a, k)
        u, v = cc.ends(old[ix], k)
        if dst.exists() and dst.with_suffix(".json").exists():
            s = json.loads(dst.with_suffix(".json").read_text())
            if s["sha256"] == sha(dst) and s["delta_sha256"] == cc.hc.sha(
                (x ^ y).tobytes()
            ):
                continue
        if not np.array_equal(x ^ y, u ^ v):
            cc.hc.compete(x, y, dst, seed=112, trials=3, carrier=k > 0)
            continue
        # Each unchanged follower is a word-controlled #100 transition. A
        # row permutation changes the address at entry and is undone on exit.
        raw = (family("champ_best") / dst.name).read_bytes()
        codec = cc.hc.codec
        trace = codec.decode_kmb(raw)[2]
        raw = codec.encode_kmb(ops + trace + ops[::-1])
        s = codec.verify_kmb_full(
            raw, len(x), x, y, strict_xor=False, run_mutations=False, run_kickmix=False
        )
        nq, nb, program = codec.decode_kmb(raw)
        mut = 0
        for bad in [
            ("X", 0),
            ("X", 11),
            ("X", 46),
            ("Z", 0, 0),
            ("HMR", 11, 0),
            ("Z_POW", 0, 0.5),
        ]:
            try:
                codec.simulate_symbolic(program + [bad], nq, nb, len(x), 11, 7, 5, x, y)
            except (AssertionError, IndexError):
                mut += 1
        assert mut == 6
        cc.save(
            dst,
            raw,
            s
            | dict(
                peak_rss=peak(),
                engine="100 affine selection",
                mutations_total=mut,
                mutations_rejected=mut,
                delta_sha256=cc.hc.sha((x ^ y).tobytes()),
            ),
        )
        print(k, s["ccx"], peak(), flush=True)


if __name__ == "__main__":
    if "plan" in sys.argv:
        plan()
    if "emit" in sys.argv:
        emit()
    if "row" in sys.argv:
        from optimizer import save_variant

        rec = json.loads((family("champ_preserved") / "plan.json").read_text())
        save_variant(
            "champ",
            "champ_row",
            np.array(rec["row_new_to_old"]),
            np.arange(75),
            np.zeros(1473, bool),
            dict(ops=rec["ops"]),
        )
        emit("champ_row")
