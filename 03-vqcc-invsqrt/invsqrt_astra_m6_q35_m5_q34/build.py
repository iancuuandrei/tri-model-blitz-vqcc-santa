# SPDX-License-Identifier: Apache-2.0
"""Build a closed circuit from the arithmetic definitions and small XOR/AND formulas."""
import hashlib,json,sys,os
from core import *
import front, scale, lift, mainstage, endpoint, model

DESIGNS={'q35':'6162_81p','q34':'5162_71p','d35':'6052_71p'}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def compile_circuit(name):
    sp=lift.config(name)
    m=sp['s'][0]
    c=Tape(29+m);c.variant=name
    F,v,P=front.emit(c,sp['s'])
    assert sp['code']==[0,1,2,3]
    F=scale.saturate(c,F,P,v)
    U=lift.emit(c,P,sp)
    reg,finish=mainstage.emit(c,U,v,sp)
    undo=c.rev(c.ops)
    ledger=endpoint.endpoint(c,F,v,reg,sp['angles'])
    finish()
    stages=c.summary()
    c.ops.extend(undo)
    return c,dict(variant=name,stages=stages,endpoint=ledger,estimate=c.toffolis_exp(),rows=c.rows)

def data(x,spec):
    k,q,p=front.words(x,spec['s'])
    p^=np.array(spec['code'])[np.maximum(0,k-7)]
    u=lift.evaluate(p,spec)
    y,r=model.main(q*2+1,spec['s'][0],u,mode=spec['mode'])
    v,phase=model.basis(y,k)
    cfg=spec['angles']
    phase+=np.uint64(cfg['bias']%(1<<64))
    for j,d in enumerate(cfg['delta']):
        phase+=(((v>>j)&1)*d).astype(np.uint64)
    return k,q,p,u,y,r,v,phase

def smoke(c):
    sp=lift.config(c.variant)
    x=np.arange(1,18001,dtype=np.int64)
    x[256:]=np.random.default_rng(42).integers(1,model.N+1,len(x)-256)
    *_,y,r,v,expected=data(x,sp)
    s=K.Sim(len(x),c.cap)
    s.set_word(range(22),x)
    start=s.q.copy();s.fire=[]
    s.run(c.ops)
    e=(s.ang+(s.sign.astype(np.uint64)<<63)-expected).view(np.int64)
    j=np.flatnonzero(e!=0)
    print('sample',len(j),np.sum(start!=s.q),np.sum(s.sign),[(int(x[i]),int(e[i])) for i in j[:10]],flush=True)
    assert np.array_equal(start,s.q) and not len(j)

def simplify(lines):
    out=[]
    for line in lines:
        op,*args=line.split()
        if 'if' in args or op not in ('X','CX','CCX','CSWAP','Z','CZ','CCZ'):
            out.append((line,None,None));continue
        if op in ('Z','CZ','CCZ'):
            target=set();reads=set(args)
        elif op=='CSWAP':
            target=set(args[-2:]);reads=set(args)
        else:
            target={args[-1]};reads=set(args[:-1])
        for i in range(len(out)-1,-1,-1):
            s,r,w=out[i]
            if s==line:
                del out[i];break
            if r is None or reads & w or target & r:
                out.append((line,reads,target));break
        else:out.append((line,reads,target))
    return [s for s,_,_ in out]

def build(folder,variant,check=True):
    out=(ROOT/folder).resolve()
    assert out.is_relative_to(ROOT)
    out.mkdir(exist_ok=True,parents=True)
    c,meta=compile_circuit(variant)
    print(folder,meta['stages'],meta['endpoint'],meta['estimate'],flush=True)
    if check:smoke(c)
    raw=K.kmx_text(c,list(range(22)))
    lines=raw.splitlines()
    initial=len(lines)-23
    while True:
        t=simplify(lines)
        if len(t)==len(lines):break
        lines=t
    p=out/'invsqrt.kmx'
    p.write_text('\n'.join(lines)+'\n',encoding='ascii',newline='\n')
    from binary import encode
    kmb=out/'invsqrt.kmb'
    kmb.write_bytes(encode(lines))
    meta.update(kmb_sha256=sha(kmb),Q=c.cap)
    assert c.peak==c.cap
    meta.update(peak=c.peak,kmx_sha256=sha(p),operations=len(lines)-23,initial_operations=initial)
    (out/'build.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='ascii',newline='\n')
    print('built',p,sha(p),len(lines)-23,flush=True)
if __name__=='__main__':
    for job in sys.argv[1:] or DESIGNS:
        build(job,DESIGNS[job])

