# SPDX-License-Identifier: Apache-2.0
"""Exact two-edge M16 trellis with a common center syndrome.
The historical batch depths are tested as a numerical target only.
This script does not assume the specialized physical terminal construction.
"""
from layout import *
from smart_code import field_masks,tag_update
def chain_plan(q,e,w,g,h,layout,seed):
    n=len(q)
    r,b,c=w.shape
    blocks=[slice(0,76)]+[slice(76+i*b,76+(i+1)*b) for i in range(r)]
    plans={}
    prices={}
    for j,m in layout.items():
        k=30-m;sl=slice(5*j-5,5*j+5)
        P=plans[j-1][1] if j-1 in layout else field_masks(seed+7*j,k)
        assert j-2 not in layout or j-1 not in layout
        px=codes.solve(q[:,sl],g[:,sl],h[:,sl],P,k,radius=14,floor=.08)
        px[:N]*=.12
        if k>11:
            # Compress the large assignment estimate in row-scaled
            # half precision. Exact traceback always uses float64 prices.
            fac=np.maximum(px.max(1,keepdims=True),1.e-32).astype('f4')
            px/=fac
            prices[j]=(px.astype('f2'),fac)
        else:prices[j]=(px.astype('f4'),np.ones((n,1),'f4'))
        del px
        plans[j]=k,P,sl
    importance=sum(np.mean(x,axis=1,dtype='f4')*scale[:,0] for x,scale in prices.values())
    ix=np.arange(n)
    ix[:N]=np.argsort(-importance[:N])
    low={j:codes.parity(q[ix[:16],sl],P) for j,(k,P,sl) in plans.items()}
    best=None
    for it in range(5):
        tags={}
        for j,(x,fac) in prices.items():
            px=x.astype('f4',copy=False)*fac
            tags[j],low[j]=tag_update(px,ix,low[j])
            del px
        score=0.
        for sl in blocks:
            M=sum(x[sl][:,tags[j][sl]]*scale[sl] for j,(x,scale) in prices.items())
            dest=linear_sum_assignment(M.T)[1]
            ix[sl]=np.arange(n)[sl][dest]
            score+=M[dest,np.arange(len(dest))].sum()
        if best is None or score<best[0]:best=score,ix.copy(),tags
    del prices
    score,ix,T=best
    out=q[ix].copy()
    total=np.zeros(n)
    for j,(k,P,sl) in plans.items():
        if j-1 in layout:continue
        if j+1 not in layout:
            out[:,sl],d=codes.solve(q[ix,sl],g[ix,sl],h[ix,sl],P,k,T[j],radius=14,floor=.08)
            total+=d
        else:
            assert k<=10 and plans[j+1][0]==k
            mix=[T[j],np.zeros(n,'u2'),T[j+1]]
            cols=[slice(5*i,5*i+5) for i in (j-1,j,j+1)]
            grid=np.arange(1<<k)
            val=np.zeros((n,len(grid)))
            for a,x in zip(cols,mix):
                v=codes.solve(q[ix,a],g[ix,a],h[ix,a],P[:5],k,radius=63,floor=.08)
                val+=v[np.arange(n)[:,None],grid^x[:,None]]
            center=val.argmin(1)
            for a,x in zip(cols,mix):
                out[:,a],d=codes.solve(q[ix,a],g[ix,a],h[ix,a],P[:5],k,center^x,radius=63,floor=.08)
                total+=d
    ranks=audit(out)
    assert all(ranks['M16'][j]<=m for j,m in layout.items())
    log('trellis',seed=seed,layout=layout,rank=ranks['M16'],proxy1=float(total[:N].sum()*STEP**2*1e6),proxy2=float(total[N:].sum()*STEP**2*4e6))
    return out,w.reshape(-1,c)[ix[N:]-N].reshape(w.shape)
def trial(p,src,tag,spec,seed=5106):
    layout={int(j):int(m) for j,m in (pair.split('-') for pair in spec.split('+'))}
    f.reorder=lambda q,e,g,h:rearrange(q,e,g,h,layout,seed,920)
    f.plan=chain_plan
    return f.encode(p,src,tag,layout,seed)
def main():
    os.environ['COUPLED_GPU']='1'
    p=Problem()
    for arg in sys.argv[1:]:
        src,name,spec,seed=arg.split(',')
        trial(p,src,name,spec,int(seed))
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
