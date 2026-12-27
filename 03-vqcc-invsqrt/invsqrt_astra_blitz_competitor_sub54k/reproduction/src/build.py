# SPDX-License-Identifier: Apache-2.0
"""Build the full circuit using arithmetic only. KMX is also directly accepted by the judge."""
from front import stages
from accumulate import correction_stage
from division import bm,bind
from scale import saturate,unscale,CODE
from router import lane
from core import *
from curve import combine
from model import main
import json,hashlib,sys

def endpoint(c,F,v,r,coeff):
    c.tag('END')
    ledger={}
    i=len(c.ops)
    def mark(name):
        nonlocal i
        ledger[name]=c.toffolis_exp(c.ops[i:])
        i=len(c.ops)
    w=c.alloc()[0]
    bind(c,v,r,'y4',w)
    bind(c,v,r+[None,w],'y3',v[6])
    ext=r+[v[5],w,v[6]]
    bind(c,v,ext,'y5',v[5])
    undo=c.mirror(c.ops[i:])
    mark('digits')
    debt={}
    retire=(4,3) if c.cap==36 else (4,3,2)
    for j in retire:
        debt[j]=c.hmr(v[j]);c.free_([v[j]])
    W=ext[2:]
    c.flip(W)
    flags,close=unscale(c,F,W,v,r[:2])
    mark('decode')
    lane(c,flags,W,coeff,r[:2])
    mark('lane')
    close()
    c.flip(W)
    mark('encode')
    for j in reversed(retire):
        c.reclaim([v[j]])
        if j==2:
            from narrow import recover_v2
            recover_v2(c,v,ext)
        else:bind(c,v,ext,'v'+str(j),v[j])
        c.z(v[j],debt[j])
    mark('restore_v')
    c.ops.extend(undo)
    c.free_([w])
    mark('restore_digits')
    return ledger

def make(coeff,width=36):
    c=Tape(width)
    F,v,P=stages(c,f=5)
    U=correction_stage(c,P)
    F=saturate(c,F,U,v)
    r=bm(c,U,v)
    inv=c.rev(c.ops)
    ledger=endpoint(c,F,v,r,coeff)
    if hasattr(c,'release_y6'):
        c.ops.append(('HMR',*c.release_y6))
    stat=c.summary()
    c.ops.extend(inv)
    return c,dict(stages=stat,router=ledger,estimate=c.toffolis_exp(),peak=c.peak)

def sample(c,coeff):
    n=4096
    x=np.arange(1,n+1,dtype=np.int32)
    x[255:]=np.random.default_rng(42).integers(256,3133453,n-255)
    k,q,p,u,*_=combine(x)
    u^=np.array(CODE,dtype=np.int32)[np.maximum(0,k-7)]
    y,_=main(q,u)
    w=y.astype(np.int64)<<k
    target=((w.astype(np.uint64)>>33)<<61)+np.uint64(1<<61)
    for j,ang in enumerate(coeff['angles']):target+=((~w>>j)&1).astype(np.uint64)*np.uint64(ang%(1<<64))
    s=K.Sim(n,c.cap,seed=619)
    s.set_word(range(22),x)
    start=s.q.copy()
    s.run(c.ops)
    print('sample',n,'data differences',np.count_nonzero(s.q^start),'sign',s.sign.sum(),'phase',np.count_nonzero(s.ang!=target),flush=True)
    assert np.array_equal(start,s.q) and not s.sign.any() and np.array_equal(s.ang,target)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def simplify(lines):
    # Cancel commuting pairs up to an observation, noncommuting operation or classical control.
    out=[]
    for line in lines:
        op,*args=line.split()
        if 'if' in args or op not in ('X','CX','CCX','CSWAP'):
            out.append((line,None,None));continue
        targets=set(args[-2:] if op=='CSWAP' else args[-1:])
        reads=set(args) if op=='CSWAP' else set(args[:-1])
        for i in range(len(out)-1,-1,-1):
            s,r,w=out[i]
            if s==line:
                del out[i];break
            if r is None or reads&w or targets&r:
                out.append((line,reads,targets));break
        else:out.append((line,reads,targets))
    return [s for s,_,_ in out]

def build(out,width=36):
    coeff=json.loads((ROOT/'angles.json').read_text())
    c,data=make(coeff,width)
    print(data,flush=True)
    out.mkdir(exist_ok=True,parents=True)
    sample(c,coeff)
    text=K.kmx_text(c,list(range(22)))
    raw=out/'parent.kmx'
    raw.write_text(text,encoding='ascii',newline='\n')
    lines=text.splitlines()
    while True:
        z=simplify(lines)
        if len(z)==len(lines):break
        lines=z
    path=out/'invsqrt.kmx'
    path.write_text('\n'.join(lines)+'\n',encoding='ascii',newline='\n')
    data.update(ops=len(lines)-23,kmx_sha256=sha(path),raw_sha256=sha(raw))
    (out/'build.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data['kmx_sha256'],data['ops'],flush=True)
if __name__=='__main__':build(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'output',35 if '--q35' in sys.argv else 36)

