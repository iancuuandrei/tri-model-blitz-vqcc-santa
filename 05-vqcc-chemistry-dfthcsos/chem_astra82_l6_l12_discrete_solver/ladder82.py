# SPDX-License-Identifier: Apache-2.0
"""Matched stable retraction. Each k14 solve preserves every other two-body
word. Additional two-lock stress test freezes D14 and fits B12 to B13.
"""
from chain82 import *
def ladder(x,m,L,n,its=90):
    key=f'k_{m}_{L}';name=f'f{n}_{m}_{L}'
    old=json.loads(Path('results/'+key+'.json').read_text())
    order=np.array(old['perm']);P=np.asarray(old['P'],'u1')
    q=np.load('tables/'+key+'.npz')['angle_words']
    assert np.array_equal(q[:,:70],plant(x.q[order],x.e,GA)[:,:70])
    w=x.w.reshape(A-N,-1)[order[N:]-N].reshape(x.w.shape)
    t=time.time()
    if n==2:
        # Project the other endpoint. No two-body angle in D_14 changes.
        r=bank.fit(q[:,65:70],q[:,60:65],x.H[order,60:65],P=P,L=L,steps=0)
        q[:,60:65]=r['words']
    for k in range(15-n,15):
        p,c=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
        bank.materialize(bank.pack5(p^c),P,L)
        assert modes(p,c)==(m,L)
    # Use the same one-body penalty, damping, retraction, iterations and
    # rotations even if a point is plainly outside the screening corridor.
    q,w,o,fit=stable(x,q,w,x.o,5*(14-n),its=its,alpha=.065,frac=.015,eta=2.2e-6,rounds=15)
    fit.update(m=m,L=L,n=n,source=key,seconds=time.time()-t,peak=check())
    path='tables/'+name+'.npz'
    store_table(path,q,x.e,w,o);save('results/'+name+'.json',fit)
    print(name,fit,flush=True)
    return path
if __name__=='__main__':
    x=inputs()
    cases=[(24,15),(22,15),(30,6),(22,6),(24,12)]+[p for p in BASELINE if p not in [(24,15),(22,15),(30,6),(22,6),(24,12)]]
    allcases=[(m,L,1) for m,L in cases]+[(m,L,2) for m,L in [(24,15),(24,12),(24,10),(24,8),(22,6)]]
    for i in range(0,len(allcases),4):
        paths=[]
        for m,L,n in allcases[i:i+4]:
            name=f'f{n}_{m}_{L}'
            if Path('receipts/'+name+'.json').exists():continue
            paths.append(ladder(x,m,L,n))
        if paths:readback(paths)
    check()
