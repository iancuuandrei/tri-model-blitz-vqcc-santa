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
    F=saturate(c,F,D,v)
    P=div2(c,D,v)
    U=h1(c,P)
    reg, finish = mainstage(c, U, v, F, coeff)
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
    f0=(w&1)*(k<5)
    f1=((w>>1)&1)*(k<5)
    v0=(w>>30)&7
    a,b,d=[v0>>i&1 for i in range(3)]
    p=b&d;z=p&a
    b0=b^d^z^f0;b1=d^f1
    v=((w>>2)&((1<<28)-1))|((a^p^f0)<<28)|(b0<<29)|((b^p^z^f1)<<30)|(b1<<31)
    from exception import offset
    expected=(((w&~3)|b0|(b1<<1)).astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    for i,m in enumerate([4869238, -2861605, 22261314, -9909972, 9824224, 774133, 15712634, 12815944, -19588424, -882880, 16653810, -6723993, 25634486, -1209011, 855122, -4826354, 7273816, 1493063, 7225156, -9102922, 5349229, 11271976, 48159409, 62701354, -25124790, -12520008, -145611865, 925242636, -2718329423, 2670674019, -2991865695, 2979592365]):expected+=(((v>>i)&1)*m).astype(np.uint64)
    assert np.array_equal(expected,s.ang+(s.sign.astype(np.uint64)<<63)),"signed selector drift"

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
    a = ap.parse_args()
    build(a.folder, not a.skip_sample, a.variant)
