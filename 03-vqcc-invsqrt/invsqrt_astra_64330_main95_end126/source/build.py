# SPDX-License-Identifier: Apache-2.0
"""Build a closed circuit exclusively from Python arithmetic and Boolean formula data."""

from front import *
from folded import h1, correction
from bm import mainstage
from scale import saturate, CODE
from endpoint import endpoint
import json, hashlib, argparse


def make(coeff,variant='root'):
    c = Tape(36)
    c.variant=variant
    F, d, v = front_start(c)
    assert variant=='root'
    D=div1(c,d,v)
    P=div2(c,D,v)
    F=saturate(c,F,P,v)
    U=h1(c,P)
    reg, finish = mainstage(c, U, v)
    undo = c.rev(c.ops)
    ledger = endpoint(c, F, v, reg, coeff)
    finish()
    stages = c.summary()
    c.ops.extend(undo)
    return c, dict(variant=variant,stages=stages, endpoint=ledger, estimate=c.toffolis_exp(), rows=c.rows)


def sample(c, coeff):
    from oracle import words

    x = np.arange(25000, dtype=np.int64) + 1
    x[256:] = np.random.default_rng(42).integers(1, 3133453, len(x) - 256)
    k,q,p,u,y,_=words(x,c.variant)
    w = y << k
    from router import observable
    if coeff.get('mode')==4:
        w=observable(y,k)
        v=w
    else:
        v = w | ((w >> 26) & (~127 if coeff["complement"] else -1))
    s = K.Sim(len(x), 36)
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
    if coeff.get("mode")!=4:expected += ((w >> 26) & ~127).astype(np.uint64) << 28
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


def build(folder="output", test=True, variant="root"):
    from oracle import config
    out = (ROOT / folder).resolve()
    assert out.is_relative_to(ROOT)
    out.mkdir(exist_ok=True, parents=True)
    coef=config(variant)
    coef.setdefault('complement',False)
    assert coef['codes']==list(CODE)
    c, data = make(coef,variant)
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
    if variant=='root':
        from affine_erase import find,rewrite
        hits=find(lines)
        data["affine_rewrites"]=hits
        lines=rewrite(lines,hits)
        print("Affine rewrites",len(hits),flush=True)
        from clifford import reduce_circuit
        lines,data["quadratic"]=reduce_circuit(lines)
        print("Quadratic rewrites", data["quadratic"],flush=True)
    p = out / "invsqrt.kmx"
    p.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    data.update(peak=c.peak, kmx_sha256=sha(p), raw_sha256=sha(raw), operations=len(lines) - 23)
    (out / "build.json").write_text(json.dumps(data, indent=2) + "\n")
    print("built", p, sha(p), len(lines) - 23, flush=True)
    from binary import write
    write(folder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="output")
    ap.add_argument("--skip-sample", action="store_true")
    ap.add_argument("--variant",choices=['root'],default='root')
    ap.add_argument('--four-bank',action='store_true',help='Use a separate folder for the higher-cost measured-sign experiment.')
    a = ap.parse_args()
    if a.four_bank:
        assert a.folder != 'output'
        Tape.fourbank=True
    build(a.folder, not a.skip_sample, a.variant)
