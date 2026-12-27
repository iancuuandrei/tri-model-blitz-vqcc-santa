# SPDX-License-Identifier: Apache-2.0
# Modified for this study. Search actual reversible schedules, including scale decoding.
"""Build a closed circuit exclusively from Python arithmetic and Boolean formula data."""

from front import *
from h1 import h1, correction
from bm import mainstage
from scale import saturate, CODE
from endpoint import endpoint
import json, hashlib, argparse


def make(coeff, width=37, folded=True, signed=True, packed=False):
    c = Tape(width)
    c.signed_lift=signed
    c.packed=packed
    F, d, v = front_start(c)
    D = div1(c, d, v)
    P = div2(c, D, v)
    if folded:
        F = saturate(c, F, P, v)
    else:
        c.tag("EXPLICIT_SCALE")
        a,b,d,g = F
        c.x(b)
        c.ccx(g,b,P[0])
        c.x(b)
        c.cx(a,b)
        c.ccx(g,b,P[1])
        c.cx(a,b)
    U = h1(c, P)
    reg, finish = mainstage(c, U, v)
    undo = c.rev(c.ops)
    ledger = endpoint(c, F, v, reg, coeff)
    finish()
    stages = c.summary()
    c.ops.extend(undo)
    return c, dict(stages=stages, endpoint=ledger, estimate=c.toffolis_exp(), rows=c.rows)


def sample(c, coeff):
    from numeric import frontend, main

    x = np.arange(25000, dtype=np.int64) + 1
    x[256:] = np.random.default_rng(42).integers(1, 3133453, len(x) - 256)
    k, q, p = frontend(x)
    p ^= np.array(CODE)[np.maximum(0, k - 7)]
    u = 2 * p + correction()[(p >> 7) + 2048]
    y, _ = main(q, u)
    w = y << k
    v = w | ((w >> 26) & (~127 if coeff["complement"] else -1))
    s = K.Sim(len(x), c.cap)
    s.set_word(range(22), x)
    start = s.q.copy()
    s.fire = []
    s.run(c.ops)
    print(
        "sample", np.sum(s.q != start), np.sum(s.sign), np.sum(s.q[22:]), "rotations", len(s.fire)
    )
    assert np.array_equal(start, s.q)
    expected = np.zeros(len(x), np.uint64)
    for i in range(36):
        delta = coeff["delta"][i] if i < 33 else 0
        expected += np.uint64(1 << (28 + i)) * ((w >> i) & 1).astype(np.uint64)
        if i < 33:
            expected += np.asarray(
                (((v >> i) & 1) ^ int(coeff["complement"])) * delta, dtype=np.uint64
            )
    expected += np.uint64(coeff["bias"] % (1 << 64))
    expected += ((w >> 26) & ~127).astype(np.uint64) << 28
    diff = (s.ang + (s.sign.astype(np.uint64) << 63) - expected).view(np.int64)
    idx = np.flatnonzero(diff)
    print("phase mismatches", len(idx), [(int(x[i]), int(k[i]), int(diff[i])) for i in idx[:8]])
    if len(idx):
        for op, f in zip([op for op in c.ops if op[0] == "ZP"], s.fire):
            ang = op[2]
            j = next((k for k, q in enumerate(coeff["angles"]) if ang in (q, (-q) % (1 << 64))), -1)
            if j < 0:
                continue
            ix = np.flatnonzero((((v >> j) & 1) ^ int(j < 33 and coeff["mask"][j])) != f)
            if len(ix):
                print(
                    "badmask",
                    j,
                    len(ix),
                    [(int(x[i]), int(y[i]), int(f[i]), int(v[i])) for i in ix[:6]],
                )
    assert not len(idx)


def simplify(lines):
    out = []
    for line in lines:
        op, *args = line.split()
        if "if" in args or op not in ("X", "CX", "CCX", "CSWAP"):
            out.append((line, None, None))
            continue
        targets = set(args[-2:] if op == "CSWAP" else args[-1:])
        reads = set(args) if op == "CSWAP" else set(args[:-1])
        for i in range(len(out) - 1, -1, -1):
            s, r, w = out[i]
            if s == line:
                del out[i]
                break
            if r is None or reads & w or targets & r:
                out.append((line, reads, targets))
                break
        else:
            out.append((line, reads, targets))
    return [s for s, _, _ in out]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(folder="output", test=True):
    out = (ROOT / folder).resolve()
    assert out.is_relative_to(ROOT)
    out.mkdir(exist_ok=True, parents=True)
    coef = json.loads((ROOT / "analysis/oriented135.json").read_text())
    c, data = make(coef, **selected())
    print(data["stages"], data["endpoint"], data["estimate"], flush=True)
    if test:
        sample(c, coef)
    kmx = K.kmx_text(c, list(range(22)))
    raw = out / "parent.kmx"
    raw.write_text(kmx, encoding="ascii", newline="\n")
    lines = kmx.splitlines()
    while True:
        a = simplify(lines)
        if len(a) == len(lines):
            break
        lines = a
    p = out / "invsqrt.kmx"
    p.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    data.update(peak=c.peak, kmx_sha256=sha(p), raw_sha256=sha(raw), operations=len(lines) - 23)
    (out / "build.json").write_text(json.dumps(data, indent=2) + "\n")
    print("built", p, sha(p), len(lines) - 23, flush=True)


def selected():
    return json.loads((ROOT / "analysis/choice.json").read_text())["args"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="output")
    ap.add_argument("--skip-sample", action="store_true")
    a = ap.parse_args()
    build(a.folder, not a.skip_sample)
