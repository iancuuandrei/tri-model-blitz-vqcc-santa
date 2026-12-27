# SPDX-License-Identifier: Apache-2.0
"""Build a closed circuit exclusively from Python arithmetic and Boolean formula data."""

from core import *
from front import emit
from bm import mainstage
from scale import saturate
from endpoint import endpoint
from oracle import config,setup,words,correction
from polynomial_dd import plan
import lift,json,hashlib,argparse

def make(coeff,tag):
    row=setup(tag);m=row["m"]
    c=Tape(29+m);c.variant=tag
    F,v,P=emit(c,m,**{j:row[j] for j in ('neg','rule','f1','f2','off2')})
    if row['pre']:F=saturate(c,F,P,v)
    design=plan(dict(correction(tag)[0]),row['mid'])
    assert design
    U=lift.emit(c,P,design)
    for j in range(len(U)-row["L"]):
        if row.get("parity",0)>>j&1:c.cx(U[row["L"]+j],U[0])
    if not row['pre']:F=saturate(c,F,U,v)
    reg,finish=mainstage(c,U,v)
    undo=c.rev(c.ops)
    ledger=endpoint(c,F,v,reg,coeff)
    finish()
    stages=c.summary()
    c.ops.extend(undo)
    return c,dict(variant=tag,stages=stages,endpoint=ledger,estimate=c.toffolis_exp(),rows=c.rows,synthesis=design)

def sample(c,coeff):
    from router import observable
    from angles import scatter
    k0=33-coeff['bits']
    x=np.r_[np.arange(1,2049),np.arange(1,1771)**2,np.random.default_rng(42).integers(1,3133453,12000)]
    k,q,p,u,y,r=words(x,c.variant)
    w=observable(y,k)
    expected=((w>>k0).astype(np.uint64)<<(28+k0))+scatter(w,np.array(coeff['delta'],dtype=np.int64)).astype(np.uint64)
    s=K.Sim(len(x),c.cap)
    s.set_word(range(22),x)
    start=s.q.copy()
    for pos,op in enumerate(c.ops):
        try:s.run([op])
        except Exception:
            print('failure',pos,op,[z for z in c.tags if z[0]<=pos][-1],flush=True);raise
    diff=np.flatnonzero(expected!=s.ang+(s.sign.astype(np.uint64)<<63))
    print("sample phase mismatches, dirty wires",len(diff),np.sum(start!=s.q),flush=True)
    assert not len(diff) and np.array_equal(s.q,start),x[diff[:10]]
    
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


def build(folder="output", test=True, variant=7):
    from oracle import config
    out = (ROOT / folder).resolve()
    assert out.is_relative_to(ROOT)
    out.mkdir(exist_ok=True, parents=True)
    coef=config(variant)
    coef.setdefault('complement',False)
    print('compiling',variant,flush=True)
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
    if variant in (6,7,60,71):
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
    ap.add_argument("--variant",type=int,choices=[6,7,60,71],default=7)
    a = ap.parse_args()
    build(a.folder, not a.skip_sample, a.variant)
