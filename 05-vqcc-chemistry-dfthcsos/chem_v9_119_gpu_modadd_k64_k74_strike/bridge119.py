# SPDX-License-Identifier: Apache-2.0
"""Attach another follower while keeping all untouched N1 transitions exact.
Contract the price of every connected component into its boundary word.
An XOR change on all its batches cancels on each internal transition."""
from fallback import *
def bridge(p,src):
    q,e,w,o=src
    x=re.rawmodel(e)
    g,h=costs(Grid(p,q[N:],w,e),q[:N],o)
    off=carrier(q)
    v=q^off
    cost0=cost(v,g,h,.06)*(4e6*STEP**2)
    cost0[:N]*=.15
    a=gpu(v&63,t.long)
    def bundle(anchor,js):
        ids=slice(5*anchor,5*anchor+5)
        z=t.zeros_like(cost0[:,ids])
        for j in js:
            sl=slice(5*j,5*j+5)
            idx=(a[:,sl]^a[:,ids])[:,:,None]^rngs(64)
            z+=cost0[:,sl].gather(2,idx)
        return z
    rng=np.random.default_rng(4119)
    for j in (1,2,3,6,9,11,13,4,5,7,8):
        if Path(f'checks/bridge{j}.json').exists():continue
        L=j-1;R=j
        while L in N1:L-=1
        while R+1 in N1:R+=1
        rank=16 if j in N1 else 20
        left=range(L,j);right=range(j,R+1)
        C=cost0.clone()
        C[:,5*j-5:5*j]=bundle(j-1,left)
        C[:,5*j:5*j+5]=bundle(j,right)
        best=float('inf')
        for seed in (119,966,7119):
            c=Part(j-1,j+1,rank,seed,C,True)
            ix=rngs(len(v))
            c.seed(v,ix,rng)
            for _ in range(3):c.retag(ix,rng)
            words,val=c.trace(ix,32)
            if val.sum()<best:
                best=float(val.sum())
                pair=words
            del c
        out=q.copy()
        for js,anchor,target in ((left,j-1,pair[:,:5]),(right,j,pair[:,5:])):
            delta=v[:,5*anchor:5*anchor+5]^target
            for k in js:out[:,5*k:5*k+5]^=delta
        layout={**N1,j:rank}
        assert np.array_equal(carrier(out),off)
        for k in N1:
            if k!=j:
                assert np.array_equal(q[:,5*k-5:5*k]^q[:,5*k:5*k+5],out[:,5*k-5:5*k]^out[:,5*k:5*k+5])
        m=record(f'bridge{j}',x,out,w,o,layout,proxy=best,span=[L,R])
        if m['e2_mHa']<22 and m['e1_mHa']<32:
            fit(f'bridge{j}fit',x,out,w,o,layout,[(280,4.,5e-7,.0198),(400,18.,8e-7,.01990)])
        flush()
def main():
    gate()
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    compiled()
    p=Problem()
    src=load_file(Path('checks/safe0_1.npz'))
    bridge(p,src)
    q,e,w,o=src
    x=re.rawmodel(e)
    if not Path('checks/margin_0.json').exists():
        fit('margin',x,q,w,o,N1,[(420,24.,6.15e-7,.019924),(450,24.,7.1e-7,.01992),(430,24.,8e-7,.01992)])
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
