# SPDX-License-Identifier: Apache-2.0
"""Terminal HMR via a cubic relation when no quadratic extension exists."""

from trials import *
import itertools


def terminal(base, full, H):
    live = base.copy()
    q = full.copy()
    left = [w for w in q if w not in live]
    S = {}
    terms = []
    cx = []
    repair = []
    for j in live:
        d._extend_quad_basis(S, terms, live, j, H)
    shift = H + 1
    mask = (1 << shift) - 1
    while left:
        R = S.copy()
        extra = []
        for w in left:
            code = d._add(R, q[w], 1 << (shift + w))
            if code is not None:
                break
        else:
            if any(any(len(z) == 3 for z in v[2]) for v in repair):
                return None
            for u, v, t in itertools.combinations([j for j in live if j != 128], 3):
                code = d._solve(R, live[u] & live[v] & live[t])
                if code is not None and code >> shift:
                    extra = [(u, v, t)]
                    w = next(each(code >> shift))
                    break
            else:
                return None
        for j in each((code >> shift) ^ (1 << w)):
            cx.append(("C", j, w))
            q[w] ^= q[j]
        live[w] = q[w]
        left.remove(w)
        repair.append(("M", w, [terms[j] for j in each(code & mask)] + extra))
        d._extend_quad_basis(S, terms, live, w, H)
    return cx + repair[::-1]


if __name__ == "__main__":
    from sweep import ordered
    from audit import fixture

    d.combo_hmr_schedule = terminal
    for a, seed, speed, cap, b, nsd in [
        (1501, 112, 6, 18, 0, 1),
        (1588, 112, 4, 19, 4, 3),
    ]:
        ops, m = run(
            a,
            30,
            1,
            b,
            a == 1501,
            seed,
            cap,
            False,
            nsd,
            16 if not b else 12,
            speed,
            override=ordered if not b else None,
        )
        x, y, _ = case(a, 30)
        print(a, m["stats"], sum(o[0] == "CCZ" for o in ops), peak(), flush=True)
        if b:
            from benchmark import actual

            z = ROOT / f"bridge{a}"
            z.mkdir(exist_ok=True)
            p = z / "angle_k_0.kmb"
            p.write_bytes(encode(ops, 11))
            # Native checks on the actual pair as well as official isolated recovery.
            actual(p, x, y)
        fixture(f"bridge{a}", x, y, ops, m, strict=not b)
