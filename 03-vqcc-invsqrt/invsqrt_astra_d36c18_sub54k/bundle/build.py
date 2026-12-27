# SPDX-License-Identifier: Apache-2.0
"""Generate and score the D36 fixed-width arithmetic directly from source."""
import json, hashlib, argparse
from kmb import encode
from core import Tape, K, np, ROOT
import nrc, divider, flags, packed, bm, endpoint, router
from scale import unscale
from model import front,main,fold
from affine import from_config

def make(settings):
    c=Tape(36)
    segments=[]
    def segment(name, fn, reverse=True):
        i=len(c.ops)
        out=fn()
        seq=c.ops[i:]
        segments.append((name,seq,c.rev(seq) if reverse else []))
        return out
    F,R,V=segment("NRC",lambda:nrc.emit_nrc(c))
    flags.prepare(c,settings)
    start=len(segments[0][1])
    P=divider.emit(c,R,V,settings['rule'],settings['mid'])
    mid=next(i for i,s,n in c.tags if s=='DIV2')
    for name,q in [('DIV1',c.ops[start:mid]),('DIV2',c.ops[mid:])]:
        segments.append((name,q,c.rev(q)))
    def nonlinear():
        flags.park9(c,P,V)
        u=packed.emit(c,P,V,settings['config'])
        return u
    U=segment("HO_FWD",nonlinear)
    reg,finish=segment("MAIN",lambda:bm.mainstage(c,U,V))
    ledger={}
    def end():
        i=len(c.ops)
        def record(key):
            nonlocal i
            ledger[key]=c.toffolis_exp(c.ops[i:])
            i=len(c.ops)
        c.tag('END')
        word,restore=endpoint.recode(c,V,reg)
        record('Y35')
        f,close=unscale(c,F,word,V,reg[:2])
        record('recover')
        router.route(c,f,word,settings)
        record('route')
        close()
        record('refold')
        restore()
        finish()
        record('Y35_undo')
    segment("END",end,False)
    parts=[(name,s) for name,s,_ in segments]+[(name.replace('_FWD','')+'_UNDO',u) for name,_,u in reversed(segments) if u]
    assert [op for _,s in parts[:6] for op in s]==c.ops
    c.ops=[op for _,s in parts for op in s]
    return c,parts,ledger

def sample(c,settings):
    x=np.r_[np.arange(1,257),[1048576,3133452,1300172],np.random.default_rng(42).integers(1,3133453,7933)]
    k,q,d,p=front(x,settings['rule'],settings['mid'])
    h=from_config(settings['config'])[1]
    p=fold(p,q,k)
    u=2*p+h[(p>>7)+2048]
    y,r=main(q,u)
    from model import phase_word
    w=phase_word(y,k)
    ph=((w>>33).astype(np.uint64)<<61)
    for j in range(33):
        if settings['mask'][j]:
            ph-=((~w>>j)&1).astype(np.uint64)*np.uint64(settings['angles'][j])
        else:ph+=((w>>j)&1).astype(np.uint64)*np.uint64(settings['angles'][j])
    if settings['add_t']:ph+=np.uint64(1<<61)
    s=K.Sim(len(x),36,seed=835)
    s.set_word(range(22),x)
    start=s.q.copy()
    s.run(c.ops)
    bad=np.flatnonzero(ph!=(s.ang+(s.sign.astype(np.uint64)<<63)))
    print('sample',len(x),'data errors',np.sum(s.q!=start),'phase errors',len(bad),x[bad[:6]])
    assert np.array_equal(start,s.q) and not len(bad)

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



def build(folder='output',config='analysis/solution.json'):
    settings=json.loads((ROOT/config).read_text())
    c,parts,ledger=make(settings)
    expected={name:c.toffolis_exp(ops) for name,ops in parts}
    print('source',expected,'expected',sum(expected.values()),'endpoint',ledger,flush=True)
    sample(c,settings)
    out=(ROOT/folder).resolve()
    assert out.is_relative_to(ROOT)
    out.mkdir(exist_ok=True,parents=True)
    body=K.kmx_text(c,list(range(22))).splitlines()
    raw=out/'parent.kmx'
    raw.write_text('\n'.join(body)+'\n',encoding='ascii',newline='\n')
    # Preserve boundaries for the separate profiling build without
    # changing the numbering of fresh classical measurements.
    tagged=[]
    for name,ops in parts:tagged.extend([('TAG','enter',name),*ops,('TAG','exit',name)])
    c.ops=tagged
    marker=K.kmx_text(c,list(range(22)))
    assert [l for l in marker.splitlines() if not l.startswith('INFO_TAG')]==body
    (out/'profile.kmx').write_text(marker,encoding='ascii',newline='\n')
    while True:
        smaller=simplify(body)
        if len(smaller)==len(body):break
        body=smaller
    p=out/'invsqrt.kmx'
    p.write_text('\n'.join(body)+'\n',encoding='ascii',newline='\n')
    binary=encode(body)
    (out/'invsqrt.kmb').write_bytes(binary)
    (out/'profile.kmb').write_bytes(encode(marker.splitlines()))
    print('KMB sha256',sha(out/'invsqrt.kmb'))
    data=dict(kmb_sha256=sha(out/'invsqrt.kmb'),peak=c.peak,kmx_sha256=sha(p),raw_sha256=sha(raw),operations=len(body)-23,stages=expected,endpoint=ledger,rows=c.rows)
    (out/'build.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--config',default='analysis/solution.json')
    a.add_argument('--folder',default='output')
    build(**vars(a.parse_args()))
