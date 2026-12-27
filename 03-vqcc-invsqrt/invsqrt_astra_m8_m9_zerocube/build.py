# SPDX-License-Identifier: Apache-2.0
"""Generate the arithmetic, endpoint, reversal, and text and binary encodings."""
from core import *
import json, hashlib
import front, scale, lift, mainstage, endpoint, oracle
from affine_erase import find, rewrite
import binary

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def compile_circuit(name):
    sp=lift.config(name)
    m=sp['s'][0]
    natural=not any(sp['code'])
    c=Tape(sp.get('width',m+5+natural+sp.get('W',24)));c.variant=name;c.natural=natural
    F,v,P=front.emit(c,sp['s'])
    if not natural and not sp.get('postfold'):F=scale.saturate(c,F,P,v)
    if m==6:
        from carry6 import emit
        U=emit(c,P,sp)
    else:U=lift.emit(c,P,sp)
    if sp.get('postfold'):F=scale.saturate(c,F,U,v)
    if sp.get('W',24)==24:reg,finish=mainstage.mainstage(c,U,v,sp)
    else:
        from narrow import emit_main
        reg,finish=emit_main(c,U,v,sp)
    undo=c.rev(c.ops)
    ledger=endpoint.endpoint(c,F,v,reg,sp['angles'])
    finish()
    stages=c.summary()
    c.ops.extend(undo)
    assert c.peak==c.cap
    return c,dict(variant=name,stages=stages,endpoint=ledger,estimate=c.toffolis_exp(),rows=c.rows,Q=c.cap,peak=c.peak)

def sample(c):
    x=np.arange(1,9300,dtype=np.int64)
    x[256:]=np.random.default_rng(42).integers(1,3133453,len(x)-256)
    k,q,p,u,y,r=oracle.words(x,c.variant)
    target=oracle.phase(y,k,lift.config(c.variant)['angles'])
    s=K.Sim(len(x),c.cap)
    s.set_word(range(22),x)
    start=s.q.copy()
    s.run(c.ops)
    diff=(s.ang+(s.sign.astype(np.uint64)<<63)-target).view(np.int64)
    bad=np.flatnonzero(diff)
    print('sample',c.variant,len(bad),np.sum(start!=s.q),np.sum(s.sign),[(int(x[i]),int(diff[i])) for i in bad[:8]],flush=True)
    assert np.array_equal(start,s.q) and not len(bad)

def build(name,folder=None,smoke=True):
    out=(ROOT/(folder or name)).resolve()
    assert out.is_relative_to(ROOT)
    out.mkdir(exist_ok=True,parents=True)
    c,meta=compile_circuit(name)
    print(name,meta['stages'],meta['endpoint'],meta['estimate'],flush=True)
    if smoke:sample(c)
    raw=K.kmx_text(c,list(range(22)))
    p=out/'parent.kmx'
    p.write_bytes(raw.encode('ascii'))
    lines=raw.splitlines()
    while True:
        t=simplify(lines)
        if len(t)==len(lines):break
        lines=t
    hits=find(lines)
    lines=rewrite(lines,hits)
    kmx=out/'invsqrt.kmx'
    kmx.write_bytes(('\n'.join(lines)+'\n').encode('ascii'))
    kmb=out/'invsqrt.kmb'
    kmb.write_bytes(binary.encode(kmx.read_text()))
    meta.update(kmb_sha256=sha(kmb),raw_sha256=sha(p),kmx_sha256=sha(kmx),affine_rewrites=hits,operations=len(lines)-23)
    meta['expected_toffoli']=meta['estimate']-len(hits)
    meta['rotation_equivalent']=lift.config(name)['angles']['charge']
    meta['direct_T']=sum(1 for line in lines if line.startswith('Z_POW') and (int(__import__('fractions').Fraction(line.split()[2])*(1<<63))%(1<<61))==0 and (int(__import__('fractions').Fraction(line.split()[2])*(1<<63))%(1<<62))!=0)
    meta['score_estimate']=c.cap*(meta['expected_toffoli']+meta['rotation_equivalent']+.25*meta['direct_T'])
    (out/'build.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='ascii',newline='\n')
    print(name,'built',meta['expected_toffoli'],meta['score_estimate'],sha(kmb),flush=True)
    return meta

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



if __name__=='__main__':
    for tag in sys.argv[1:]:build(tag)
