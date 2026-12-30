# SPDX-License-Identifier: Apache-2.0
"""Astra 134. Adaptation of #125 hunt_100_176.py for the three chosen maps."""
import random
import numpy as np
from gl11_ops import apply_affine_vec,synthesize_affine_ops,mat_from_rows
import follow100

def staged_pairs_dt8(block: np.ndarray, fan: list[int], seed: int, dt: int):
    """Exact generalization of follow100.staged_pairs to dt in (4, 6, 8) (44 pairs for dt=8!).

    For dt=8 on (92, 6, 16): nullspace has >= 8 rows in 96 bits.
    For any pair (a, b), eq[a] + eq[b] gives 16 linear equations on 16-bit fanout s.
    ~71% of pairs (a, b) have rank <= 15 (giving >= 1 nonzero solution s in ker!),
    and we greedily pick 44 linearly independent paired columns (88 cols = 96 - 8)!
    """
    import follower93 as f
    import leader as l
    from columns93 import bits, xor

    assert block.shape == (92, 6, 16) and dt in (4, 6, 8)
    mat = block[1:].reshape(91, 96)
    null = l._gf2_nullspace(mat)
    assert len(null) >= dt, f"Nullity {len(null)} < {dt}"
    rng = random.Random(seed)
    need = (96 - dt) // 2

    # Pre-enumerate all unordered pairs (a, b) with a < b < (a^b)
    for attempt in range(40):
        cols = [f.pack(row) for row in null]
        orth = cols[:dt] if attempt == 0 else [cols[i] for i in rng.sample(range(len(cols)), dt)]
        eq = [
            [xor([(r >> (16 * i)) & 65535 for i in range(6)], a) for r in orth]
            for a in range(64)
        ]
        span = {}
        ps = []
        # For P block (first group), all 6 coordinates are live in 1 stage (no late-wire constraint needed!),
        # while for Q block (second group), keep the exact width staging (4->10, 5->18, 6->need)!
        stages_cfg = (
            ((6, need),) if dt == 8 else ((4, 10), (5, 18), (6, need))
        )
        for width, goal in stages_cfg:
            choices = [
                (a, b)
                for a in range(1, 1 << width)
                for b in range(a + 1, 1 << width)
                if (a ^ b) > b
            ]
            rng.shuffle(choices)
            for a, b in choices:
                if len(ps) >= goal:
                    break
                B = l._span(eq[a] + eq[b])
                free = [i for i in range(16) if i not in B]
                if not free:
                    continue
                for _ in range(min(8, (1 << len(free)) - 1)):
                    v = rng.randrange(1, 1 << len(free))
                    s = sum(1 << free[i] for i in bits(v))
                    for j in sorted(B):
                        if (B[j][0] & s).bit_count() % 2:
                            s |= 1 << j
                    if s == 0:
                        continue
                    t = span.copy()
                    if any(
                        l._add(t, sum(s << (16 * i) for i in bits(x))) is not None
                        for x in (a, b)
                    ):
                        continue
                    span = t
                    ps.append((s, a, b))
                    break
        if len(ps) == need:
            break
    else:
        raise ValueError(f"incomplete paired basis for dt={dt} (got {len(ps)}/{need})")

    Bmat = np.array(
        [
            np.outer(f.unpack(z, 6), f.unpack(s, 16)).ravel()
            for s, a, b in ps
            for z in (a, b)
        ],
        "u1",
    ).T
    V = l._gf2_solve_mat(Bmat, mat.T)
    assert V is not None and np.array_equal((Bmat @ V) & 1, mat.T)
    expanded = [
        (s, a, b, f.pack(V[2 * i]) << 1, f.pack(V[2 * i + 1]) << 1)
        for i, (s, a, b) in enumerate(ps)
    ]
    f.matcheck(block, expanded)
    return [(xor(fan, s), a, b, F, G) for s, a, b, F, G in expanded]


def build_gl11_from_hit(M4: np.ndarray, a0: int, a3: int) -> tuple[np.ndarray, int]:
    """Build exact 11x11 M and constant c for:
        h' = h
        l' = M4 * l ^ (a0 . (h ^ 92), 0, 0, a3 . (h ^ 92))
    Guarantees pi(1472) == 1472 and pi([0..1471]) == [0..1471]!
    """
    M = np.eye(11, dtype=np.uint8)
    M[:4, :4] = M4
    for hb in range(7):
        if (a0 >> hb) & 1:
            M[0, 4 + hb] = 1
        if (a3 >> hb) & 1:
            M[3, 4 + hb] = 1
    c = ((bin(a0 & 92).count("1") & 1) << 0) | ((bin(a3 & 92).count("1") & 1) << 3)
    ap = apply_affine_vec(M, c, np.arange(1473, dtype=np.int64))
    assert ap[1472] == 1472 and int(ap.max()) == 1472 and len(np.unique(ap)) == 1473
    return M, c


def compile125(words,row):
    assert row['k'] in (10,12,14) and row['codim']==[8,6]
    M,c=build_gl11_from_hit(mat_from_rows(row['rows4'],4),row['a0'],row['a3'])
    perm=apply_affine_vec(M,c,np.arange(1473,dtype=np.int64))
    rotated=words[np.argsort(perm)]
    bracket=synthesize_affine_ops(M,c)
    assert all(o[0] in ('CX','X') for o in bracket)
    ops,meta=follow100.compile100(rotated,dict(row,method='priority_66',dt8=True))
    assert meta['tail_functional']==row['T'] and meta['late_writes']==row['late_writes']
    assert (meta['lo'],meta['hi'],meta['W'])==(8,79,89)
    return bracket+ops+bracket[::-1],meta
