# SPDX-License-Identifier: Apache-2.0
"""Search for free modification of the LSB at the selector permutation."""
from rephase36 import *
from numeric import main
def cross(db):
    u=db['u'].astype(np.int64)^db['f'];q=db['q'].astype(np.int64)
    k=db['k'].astype(np.int64)
    y,r=main(q,u)
    a=np.minimum(k,7)
    return np.column_stack([((a>>j)&1) for j in (1,2)]+[(k>=8).astype(int),(k==9).astype(int)]
            +[((k>>1)&1)&((y>>(4*i))^(y>>(4*i+2))) for i in range(6)])
def search():
    base=config('root');d=cache();w,e=columns(d)
    m=d['tol']-np.abs(e+apply(w,base['delta'])+base['bias'])
    v=d['tol']-np.abs(e+apply(w,base['delta'])+base['bias']+(1-2*(w&1))*base['angles'][0])
    ix=np.unique(np.r_[np.argpartition(np.minimum(m,v),2600)[:2600],np.argpartition(m,800)[:800],np.arange(255)])
    A=cross(d[ix]);mask=8589934562;best=base['margin']
    X=w[ix];E=e[ix];T=d['tol'][ix];worst=0
    knobs=range(1,1<<A.shape[1])
    seen=set()
    for k in sorted(knobs,key=lambda h:h.bit_count()):
        z=(A@((k>>np.arange(A.shape[1]))&1))&1
        key=np.packbits(z).tobytes()
        if key in seen:continue
        seen.add(key)
        U=X^z;H=E+(U-X)*S
        fit=signed_lp(U,H,T,mask,base,155)
        if not fit or fit['margin']<=best:continue
        out=w.copy()
        for sl in batches():
            out[sl]^=(cross(d[sl])@((k>>np.arange(A.shape[1]))&1))&1
        row=signed_lp(out,e+(out-w)*S,d['tol'],mask,base)
        if row and row['margin']>best:
            row.update(taps=int(k));best=row['margin']
            (ROOT/'tie36.json').write_text(json.dumps(row,indent=2))
            print('change',k,best,row['phase'],flush=True)
    print('best',best,len(seen),flush=True)
if __name__=='__main__':search()
