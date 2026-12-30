"""Independent outcome proof on the legal x domain, exact Boolean ring with bit-sliced coefficients.

Every measurement gets its own indeterminate. A monomial is the bit-mask of its
indeterminates, so multiplication is set union. A coefficient bit records the
value of the monomial coefficient on a particular normalized input lane.
"""
from pathlib import Path
import sys,hashlib,time,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'v155_src/tools'))
import invsqrt_pp_sim as format_reader
import kmb
NX=3133452

def add(a,b):
    if not b:return a
    if not a:return b
    c=a.copy()
    for mon,v in b.items():
        w=c.get(mon,0)^v
        if w:c[mon]=w
        else:c.pop(mon,None)
    return c
def mul(a,b):
    if not a or not b:return {}
    if a==unit:return b
    if b==unit:return a
    c={}
    for i,x in a.items():
        for j,y in b.items():
            w=c.get(i|j,0)^(x&y)
            if w:c[i|j]=w
            else:c.pop(i|j,None)
    return c
def verify_batch(C,lo,hi):
    global unit
    mask=(1<<(hi-lo))-1
    unit={0:mask}
    xs=np.arange(lo,hi,dtype='i4')
    Q=[{} for _ in range(C.nq)]
    for j,w in enumerate(C.xw):
        coeff=int.from_bytes(np.packbits((xs>>j)&1,bitorder='little').tobytes(),'little')
        if coeff:Q[w]={0:coeff}
    initial=Q.copy()
    B=[{} for _ in range(C.nbits)]
    sign={};stack=[unit];num_m=0;zrot=0
    for i,op in enumerate(C.base):
        if op==kmb.PUSH:
            stack.append(mul(stack[-1],B[C.cnd[i]]))
            continue
        if op==kmb.POP:
            stack.pop();continue
        cond=stack[-1]
        if C.cnd[i]>=0:cond=mul(cond,B[C.cnd[i]])
        qs=C.qs[i];bt=C.bit[i]
        if op==0x50:
            q=qs[0];m={1<<num_m:mask};num_m+=1
            sign=add(sign,mul(cond,mul(Q[q],m)))
            B[bt]=add(B[bt],mul(cond,add(m,B[bt])))
            Q[q]=mul(add(unit,cond),Q[q])
        elif op==0x13:
            fire=mul(cond,Q[qs[0]])
            assert all(t==0 for t in fire),('outcome-dependent rotation',i)
            zrot+=1
        elif op in (0x11,0x21,0x31):
            a=cond
            for w in qs[:-1]:a=mul(a,Q[w])
            Q[qs[-1]]=add(Q[qs[-1]],a)
        elif op in (0x22,0x32):
            a,b=qs[-2:]
            p=mul(cond,Q[qs[0]]) if op==0x32 else cond
            t=mul(p,add(Q[a],Q[b]))
            Q[a]=add(Q[a],t);Q[b]=add(Q[b],t)
        elif op in (0,0x10,0x20,0x30):
            p=cond
            for w in qs:p=mul(p,Q[w])
            sign=add(sign,p)
        elif op==0x42:
            B[bt]=add(B[bt],cond)
        elif op in (0x40,0x41):
            B[bt]=add(B[bt],mul(cond,add(B[bt],unit if op==0x41 else {})))
        elif op in (6,7):pass
        else:raise ValueError((i,op,qs,bt))
    assert stack==[unit] and Q==initial,'state difference'
    assert all(t==0 for t in sign),('phase dependence',len(sign))
    return num_m,zrot
def prove(path,chunk=131072):
    start=time.monotonic();C=format_reader.load(str(path))
    for lo in range(1,NX+1,chunk):
        m,r=verify_batch(C,lo,min(lo+chunk,NX+1))
        if (lo-1)%(4*chunk)==0:print(lo,m,r,round(time.monotonic()-start,2),flush=True)
    result={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'inputs':NX,'hmr_indeterminates':m,
            'rotation_gates':r,'x_and_scratch_restored':True,'phase_independent_of_all_outcomes':True,
            'method':'exact GF(2) polynomial with idempotent variables per HMR, per-input bitsets'}
    print(json.dumps(result,indent=2))
    path.with_suffix('.branches.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':prove(Path(sys.argv[1]))
