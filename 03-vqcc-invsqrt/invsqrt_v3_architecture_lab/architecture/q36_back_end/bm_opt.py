# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC Q36 m=7 backend architecture.
"""Drop-in Q36 (m = 7) BM_HEAD + BM + BM_TAIL module with parameterized 0-T idle taps and fmask.

Preserves exact wire compatibility with architecture/council58/skip (U: 20 wires, v: 7 wires,
F: 3 saturated scale wires, 6 clean free wires -> peak Q = 36).

Key capabilities:
  - Parameterized `taps` dict over all 214 K.Sim-verified 100%-reversible 0-T GF(2) tap keys
    (GF(2) rank = 160, +11 new independent dimensions over council58/skip's 149 via `k[0..2]`
    and `post1[1..10]`, with zero changes to BM_HEAD/BM/BM_TAIL Toffoli cost!).
  - Parameterized `fmask` (3-bit mask on saturated F[0..2]) for the bit-0 phase rotation
    emitted at the end of BM_TAIL (`0.00 T`).
  - Side-effect-free: never mutates council58/skip global state (`idle.TAPS`).
"""

import sys
from pathlib import Path
import numpy as np

SKIP_ROOT = Path(__file__).resolve().parent.parent / "council58" / "skip"
for _p in (str(SKIP_ROOT), str(SKIP_ROOT / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import ONE, NW, row, plus  # noqa: E402
from head import init as head_init  # noqa: E402
from program import via, program  # noqa: E402
from reduced import SPEC, rotate  # noqa: E402
from formulae import frame16, frame15, frame14  # noqa: E402
from numeric import main as numeric_main  # noqa: E402
from idle import TAPS as SKIP_TAPS  # noqa: E402

# Non-reversible tap keys excluded by reduced.py reverse frame:
FORBIDDEN_TAPS = {
    ("orient16", 22), ("orient15", 22), ("orient14", 22),
    ("init", 23), ("post16", 23), ("post15", 23),
}

# Verified 3.13M Q36 m=7 champion taps (margin = 40,032,813 vs skip's 38,669,880 -> -0.2309 T = -8.31 pts at 0.00 T arith):
DEFAULT_TAPS = {
    "const": (0,),
    "seed": (1, 4, 5, 6, 8, 9, 11, 19),
    "v": (1, 2, 4, 5),
    "init": (21, 22),
    "post16": (18, 22),
    "post15": (20,),
    "orient14": (14,),
    "post14": (17, 22, 23),
    "post13": (15, 16, 18, 19, 20, 22),
    "post12": (15, 16, 18, 19),
    "post11": (15, 16, 17, 18, 19),
    "post10": (12, 14, 16, 17, 19),
    "post9": (13, 14, 15, 17),
    "post8": (10, 11, 12, 13, 14, 15, 16, 17),
    "post7": (10, 13, 15),
    "post6": (15,),
    "post5": (10,),
    "post4": (8, 10, 11),
    "post3": (6, 9, 10, 11),
    "post2": (4, 7, 8, 9, 10),
    "post1": (3, 4, 6, 7, 9, 10),
}
DEFAULT_FMASK = 3


def validate_taps(taps):
    """Verify every (stage, bit) key in `taps` is 100%-reversible in reduced.py + bm.py."""
    for st, bits in taps.items():
        for b in bits:
            if (st, int(b)) in FORBIDDEN_TAPS:
                raise ValueError(f"Non-reversible tap ({st!r}, {b}) in BM_HEAD reverse")
            if st == "seed" and not (1 <= int(b) <= 19):
                raise ValueError(f"Illegal seed tap bit {b}")
            if st == "k" and not (0 <= int(b) <= 2):
                raise ValueError(f"Illegal k tap bit {b}")
            if st == "v" and not (0 <= int(b) <= 6):
                raise ValueError(f"Illegal v tap bit {b}")
            if st != "const" and st not in ("v", "k") and int(b) == 0:
                raise ValueError(f"Self-tap reg[0] forbidden at {st}")


def tap_with(c, taps, key, reg, v, F):
    """Emit 0-T CNOT/X taps into reg[0] from the explicit `taps` dictionary."""
    for i in taps.get(key, ()):
        if key == "const":
            c.x(reg[0])
        else:
            c.cx((v if key == "v" else F if key == "k" else reg)[i], reg[0])


def folded_bit(q, u, k, taps=None):
    """Exact classical bit XORed into u[0] by `taps` across BM_HEAD + BM."""
    if taps is None:
        taps = DEFAULT_TAPS
    d = 2 * q + 1
    out = np.zeros_like(u)

    def take(name, x, frame=None):
        for i in taps.get(name, ()):
            out[:] ^= (x >> i) & 1
            if frame is not None and i < 23:
                out[:] ^= frame

    take("const", 1)
    take("seed", u)
    take("v", q)
    take("k", np.minimum(k, 7))
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    take("init", rem)
    for t in (16, 15, 14):
        s = (rem >= 0).astype(np.int64)
        take("orient" + str(t), rem, s)
        rem = rem - (2 * s - 1) * (d << t)
        take("post" + str(t), rem, s)
    for t in range(13, 0, -1):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
        take("post" + str(t), rem)
    return out


def adjusted(q, u, k, taps=None):
    """Compute (y, r) produced by BM_HEAD + BM + BM_TAIL under `taps`."""
    return numeric_main(q, u ^ folded_bit(q, u, k, taps=taps))


def prefix_opt(c, v, F, reg, src, taps):
    """Parameterized 24-bit entry / 23-bit reverse BM_HEAD prefix (exact 47.0 fwd + 55.25 rev)."""
    tables = {16: frame16, 15: frame15, 14: frame14}
    z = reg[23]
    debts = {}
    start = len(c.ops)
    head_init(c, v, reg)
    tap_with(c, taps, "init", reg, v, F)

    def frame(p, ins, flip):
        q = reg[14]
        for w in reg[15:23]:
            c.cx(q, w)
        if flip:
            c.x(q)
        via(c, ins, q, p, reg[:3], initial_zero=False)
        for w in reg[15:23]:
            c.cx(q, w)

    for t in (16, 15, 14):
        frame(tables[t], v[::-1][:4] + [z], t == 16)
        tap_with(c, taps, "orient" + str(t), reg, v, F)
        debts[t] = NW.fwd(c, src, reg[t:], None)
        tap_with(c, taps, "post" + str(t), reg, v, F)
    c.x(z)
    frame(program("w23"), v[::-1][:5] + [z], False)
    c.x(z)
    for w in reg[13:23]:
        c.xor(w, ONE, z)
    debts[13] = NW.fwd(c, src, reg[13:23], None)
    for w in reg[13:23]:
        c.xor(w, ONE, z)
    tap_with(c, taps, "post13", reg, v, F)
    top = c.bit()
    c.join_sign = c.bit()

    def reverse():
        c.free_([z])
        tap_with(c, taps, "post13", reg, v, F)
        transfer = 23 in taps.get("post14", ())
        if transfer:
            c.x(reg[0])
        pivot = reg[13]

        def frame_side():
            for w in reg[14:22]:
                c.cx(pivot, w)
            c.z(pivot, top)
            for a in (v[3], v[4], reg[22]):
                c.cz(pivot, a, c.join_sign)
            if transfer:
                c.cx(pivot, reg[0])

        frame_side()
        c.x(reg[22])
        via(c, v[::-1][:6] + [reg[22]], pivot, program("w22"), reg[:3], initial_zero=False)
        c.x(reg[22])
        frame_side()
        assert len(c.free) == 3
        for t in (13, 14, 15, 16):
            if t != 13:
                for i in taps.get("post" + str(t), ()):
                    if i != 23:
                        c.cx(reg[i], reg[0])
            tgt = reg[t:23]
            debt = debts[t]
            last = debt.get(len(tgt) - 1)
            c.flip(tgt)
            NW.game_add(c, src, tgt, None, debt, 3, last_debt=last)
            c.flip(tgt)
            if t != 13:
                tap_with(c, taps, "orient" + str(t), reg, v, F)
            charges = [m for j, m in c.owed.items() if t >= j]
            correct = sum(22 in taps.get("post" + str(j), ()) for j in range(14, t + 1)) & 1
            q = reg[13]

            def side():
                for w in reg[14:22]:
                    c.cx(q, w)
                for m in charges:
                    c.z(q, m)
                if correct:
                    c.cx(q, reg[0])

            side()
            g = SPEC[t]
            rotate(c, v[8 - g[1] :] + [reg[22]], q, g)
            if t == 16:
                c.x(q)
            side()
        assert 23 not in taps.get("init", ())
        tap_with(c, taps, "init", reg, v, F)
        i = len(c.ops)
        head_init(c, v, reg[:23])
        undo = c.rev(c.ops[i:])
        del c.ops[i:]
        c.ops.extend(undo)
        c.reclaim([z])

    c.install(start, reverse)
    c.extra.append(z)
    return z, top


def mainstage(c, U, v, F, coeff, taps=None, fmask=None, drop_bit0=None):
    """Drop-in BM_HEAD + BM + BM_TAIL with explicit `taps`, `fmask`, and `drop_bit0` (32-rot) hooks."""
    if taps is None:
        taps = coeff.get("taps", DEFAULT_TAPS)
    if fmask is None:
        fmask = int(coeff.get("fmask", DEFAULT_FMASK))
    if drop_bit0 is None:
        drop_bit0 = bool(coeff.get("drop_bit0", False))
    validate_taps(taps)

    c.tag("BM_HEAD")
    reg = U + c.alloc(4)
    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]

    for name in ("const", "seed", "v", "k"):
        tap_with(c, taps, name, reg, v, F)
    z, top_measure = prefix_opt(c, v, F, reg, src, taps)

    c.tag("BM")
    for t in range(12, -1, -1):
        row(c, reg[t + 10], src, reg[t : t + 10])
        if t > 0:
            tap_with(c, taps, "post" + str(t), reg, v, F)

    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win:
            c.xor(w, ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        else:
            if j == 2:
                c.x(s)
            plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2:
                c.x(s)
        for w in win:
            c.xor(w, ONE, s)

    start = len(c.ops)
    s_offset = c.alloc()[0]
    c.x(s_offset)
    c.zp(s_offset, 1 << 62)
    c.x(s_offset)
    c.free_([s_offset])
    if not drop_bit0:
        assert not coeff["mask"][0]
        a = reg[2]
        f_taps = [F[i] for i in range(3) if (fmask >> i) & 1]
        c.xor(a, ONE, *f_taps)
        c.zp(a, coeff["angles"][0])
        c.xor(a, ONE, *f_taps)
    c.install(start, lambda: None)
    c.extra = []
    c.top_measure = top_measure

    def finish():
        assert z in c.free

    return reg, finish
