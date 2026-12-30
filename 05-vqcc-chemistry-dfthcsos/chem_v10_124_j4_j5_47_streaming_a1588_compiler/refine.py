# SPDX-License-Identifier: Apache-2.0
"""A second, fixed search on matched inputs. Preserve every first-pass receipt."""

from compile47 import *
from atlas import grid, case, reference
from wide import global_variant
import traceback

D121 = ROOT.parent / "chem_v9_121_global_minrank_steered_cczif_compiler"


def record(tag, x, y, src, mode, e, info, raw=None):
    f = directory(tag)
    if (f / "audit.json").is_file():
        z = load(f / "audit.json")
        assert z["words_sha256"] == sha((x ^ y).tobytes()) and z["records"][0]["sha256"] == sha(
            (f / "angle_k_0.kmb").read_bytes()
        )
        return z
    assert signok(x) and signok(y)
    (f / "angle_k_0.kmb").write_bytes(raw if raw is not None else serialize(e.ops, x.shape[1]))
    np.savez(f / "pair.npz", prev=x, nxt=y)
    src = src | dict(
        prev_sha256=sha(x.tobytes()),
        nxt_sha256=sha(y.tobytes()),
        recovery_basis="zero to XOR delta and back",
    )
    z = audit(f, x ^ y, x.shape[1], mode, [info], src, repeats=8)
    print(
        tag,
        mode,
        info["plan"],
        z["expected_one_way"],
        z["observed_mean_one_way"],
        peak(),
        flush=True,
    )
    return z


def controls():
    for name, r, L in [
        ("bridge1501", 30, 15),
        ("stage1501_20_1", 20, 15),
        ("stage1501_16_0", 16, 12),
        ("omit1501_20", 20, 12),
        ("borrow1588", 30, 15),
        ("prior1501_30", 30, 15),
    ]:
        a = 1588 if "1588" in name else 1501
        x, y, src = case(a, 5, r, L)
        folder = D121 / name
        raw = (folder / "angle_k_0.kmb").read_bytes()
        rec = load(folder / "audit.json")["records"][0]
        assert sha(raw) == rec["sha256"] and sha((x ^ y).tobytes()) == rec["delta_sha256"]
        mode = "strict" if rec["strict_xor"] else "sign"
        record(
            "controls/" + name,
            x,
            y,
            src | dict(inherited_kmb=str(folder / "angle_k_0.kmb")),
            mode,
            None,
            dict(expected=rec["expected"], plan="inherited #121 " + name, rank=r, L=L),
            raw,
        )
    x, y, src = case(1588, 5, 30, 15)
    v = x ^ y
    m = contract(v)
    stages = plan(m, "cubic")
    for style in [True, "redo", False]:
        e, info = emit(v, m, "cubic", stages, cubic=style)
        record("controls/cubic_" + str(style), x, y, src, "strict", e, info)


def improve(row, mode):
    a, j, r, L = row
    tag = f"A{a}_J{j}_r{r}_L{L}_{mode}"
    old = ROOT / "cases" / tag / "audit.json"
    if not old.exists():
        return False
    if (ROOT / "refined" / tag / "audit.json").exists():
        return True
    z = load(old)
    baseline = z["expected_one_way"]
    x, y, src = case(*row)
    assert sha((x ^ y).tobytes()) == z["words_sha256"]
    v = x ^ y
    if mode == "sign":
        v ^= (v & 32) << 1
    m = contract(v)
    picks = []
    if r <= 16 or (L <= 10 and r == 20):
        q = global_variant(x ^ y, mode)
        if q:
            picks.append(q)
    if L in (12, 15) and (r >= 16 or (L == 12 and r == 14)):
        key = z["records"][0]["plan"]["plan"]
        stages = plan(m, key)
        picks.append(emit(v, m, key, stages, mode == "sign", 124, True, True))
    if L == 10 and r == 20:
        stages = plan(m, "64")
        picks.append(emit(v, m, "64", stages, mode == "sign", 124, True, False))
    if picks:
        e, info = min(picks, key=lambda q: (q[1]["expected"], len(q[0].ops)))
        if info["expected"] < baseline:
            record("refined/" + tag, x, y, src, mode, e, info)
    return True


def key(t):
    a, j, r, L = t
    if a == 1501 and j == 5 and (r, L) in [(16, 12), (30, 15), (20, 15), (20, 12)]:
        return 0
    if a == 1588 and r in (12, 14, 16) and L in (12, 8, 10):
        return 1
    if a == 1588 and r == 6 * j and L == 15:
        return 2
    if a == 1714 and (r == 6 * j or r <= 16):
        return 3
    if a == 1588 and r == 20:
        return 4
    return 5


def main():
    if "controls" in sys.argv:
        controls()
        return
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    for row in sorted(grid(), key=lambda row: (key(row), row[2], -row[1], -row[3])):
        if part == "early" and key(row) > 2:
            continue
        if part == "late" and key(row) <= 2:
            continue
        if key(row) > 2:
            a, j, r, L = row
            # Reserve the second search for dense leaders and followers near
            # the price frontier. The baseline includes every grid point.
            if not (
                (L == 15 and r == 6 * j)
                or (L in (8, 10, 12) and r in (12, 14, 16))
                or (a == 1588 and r == 20 and L in (8, 10, 12, 15))
            ):
                continue
        for mode in ("strict", "sign"):
            try:
                if not improve(row, mode):
                    print("PENDING", *row, mode, flush=True)
            except Exception:
                print("ERROR", *row, mode, flush=True)
                traceback.print_exc()
    print("finished", peak(), peak_commit(), flush=True)


if __name__ == "__main__":
    main()
