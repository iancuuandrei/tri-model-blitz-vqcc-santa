# SPDX-License-Identifier: Apache-2.0
"""Synthetic invariance tests. Never writes a table or imports training state."""
from transition import np,sys,N,STEP,batches,design,masks,solve
from scoreboard import screen
from v5_guided import FixedBook
from codes import lookup,lib,signed
from working_set import limit_rss
from working_set import peak_rss
def main():
    limit_rss(460)
    for row in screen():
        a=row['A']
        rng=np.random.default_rng(a)
        q=(rng.integers(-32,32,size=(a,75))%128).astype('u1')
        q[:,25]=q[:,20]
        for m in (8,16):
            assert [v['m'] for v in batches(q,m)]==[30]*5+[24]+[30]*9
        v=np.repeat(rng.integers(0,64,(a+7)//8),8)[:a]
        q[:,25]=((q[:,20]^v)&63).astype('u1');q[:,25]|=((q[:,25]>>5)<<6)
        assert batches(q,8)[5]['m']==24 and batches(q,16)[5]['m']==30
        print(a,'geometry and tail tests passed',flush=True)
    b,r,c=95,13,32
    n=r*b+N
    rng=np.random.default_rng(744)
    w=rng.standard_normal((r,b,c))
    q=(rng.integers(-32,32,(n,75))%128).astype('u1')
    h=rng.uniform(.001,.02,q.shape); g=h*rng.uniform(-.45,.45,q.shape)
    z,ww,meta=design(q,g,h,w,4,744,6)
    assert np.array_equal(ww.reshape(-1,c),w.reshape(-1,c)[meta['order'][N:]-N])
    ranks=[v['m'] for v in batches(z,16)]
    book=FixedBook.__new__(FixedBook)
    book.size=n; book.lib=lib;book.plans=[]
    for p in meta['plans']:
        assert ranks[p['batch']]==24
        book.plans.append((p['idx'],p['k'],np.ascontiguousarray(lookup(p['P'])),p['labels']))
    book.check(z,0)
    # Partly frozen feasible completion.
    locked=rng.uniform(size=z.shape)<.70
    target=signed(z)*STEP+np.where(locked,0.,rng.standard_normal(size=z.shape)*.02)
    out=book.project(target,h,locked,start=0)
    assert np.array_equal(out[locked],z[locked])
    book.check(out,0)
    print('M16',ranks,'edits',int((q[meta['order']]!=z).sum()),'book locks OK')
    P=masks(6,123,paired=False,lanes=2)
    labels_all=lookup(P)
    grid=np.arange(-32,32)
    q0=q[:3,:2];h0=h[:3,:2];g0=g[:3,:2]
    oracle=solve(q0,g0,h0,P,6,radius=63,floor=-1)
    for j in range(len(q0)):
        dx=grid[:,None]-signed(q0[j]); val=dx*(h0[j]*dx+g0[j])
        scores=val[:,0,None]+val[:,1]
        synd=labels_all[0,grid[:,None]&63]^labels_all[1,grid&63]
        exact=np.full(64,np.inf)
        np.minimum.at(exact,synd,scores)
        assert np.allclose(exact,oracle[j],rtol=1e-12,atol=1e-14)
    print('All 192 exhaustive trellis minima agree. Peak RSS',peak_rss())
    assert 'torch' not in sys.modules
if __name__=='__main__':main()
