"""Unit-step correction rounded to integer multiples of three.
Numerical frontiers, tested separately from reversible arithmetic.
"""
from rate import *

def intervals():
    # Fixed control angles from new_linear/fold (model 661).
    z=np.load(A/'next/atlas.npz')
    t=np.arange(-4096,4096,dtype=np.int64)
    h=z['h0'][:,None]+np.arange(-20,21)
    margin=np.where((z['invalid']==0)&(h%3==0)&(h>=0),z['margin'],-1)
    return t,h,margin

def select():
    t,h,m=intervals()
    p=t*64
    real=(3*virtual(p)+(1<<22))/(3<<22)
    near=np.rint(real).astype(np.int64)
    best=int(m.max(1).min())
    assert best>0
    costs=np.where(m>=best,(h/3-real[:,None])**2,np.inf)
    decisions=np.empty_like(h,dtype=np.int64)
    cost=costs[0]
    for i in range(1,len(t)):
        diff=h[i,None,:]-h[i-1,:,None]
        ok=(diff==0)|(abs(diff)==3)
        if t[i]==0:ok=diff==0
        backwards=diff*(1 if t[i]>0 else -1)<0
        z=np.where(ok,cost[:,None]+2048*backwards,np.inf)
        decisions[i]=z.argmin(0)
        cost=costs[i]+z.min(0)
    if not np.isfinite(cost.min()):raise ValueError('path does not exist')
    k=int(cost.argmin());out=[]
    for i in range(len(t)-1,-1,-1):
        out.append(h[i,k]//3)
        if i:k=decisions[i,k]
    w=np.array(out[::-1],dtype=np.int64)
    allp=np.arange(-262144,262144,dtype=np.int64)
    initial=2*allp+3*w[(allp>>6)+4096]
    original_aliases=int(len(allp)-len(np.unique(initial&1048575)))
    # Close the seam of the physical 20-bit register. These are empty cells.
    counts=np.load(A/'next/atlas.npz')['count']
    assert counts[0]==0 and not counts[8169:].any()
    before=w.copy()
    w[0]=1018;w[8169:]=1018
    assert np.all(w[counts>0]==before[counts>0])
    assert np.max(abs(w-np.roll(w,1)))<=1
    u=2*allp+3*w[(allp>>6)+4096]
    assert np.unique(u&1048575).size==len(u)
    doc=dict(cells=int(len(t)),fixed_lower=best,modified=int(np.sum(w!=near)),unique=int(len(u)),min_w=int(w.min()),max_w=int(w.max()),minimum_jump=int(np.diff(w).min()),maximum_jump=int(np.diff(w).max()))
    doc['reversals']=int((np.diff(w[:4096])>0).sum()+(np.diff(w[4096:])<0).sum())
    doc.update(physical_unique=int(np.unique(u&1048575).size),aliases_before=original_aliases,
               unreachable_adjustments=int(np.sum(w!=before)),before_changes=int(np.sum(before!=near)),
               modified_active=int(((w!=near)&(counts>0)).sum()))
    return w,doc

def full():
    w,doc=select();print(doc,flush=True)
    words,e,bad=evaluate(cache(),3*w,6)
    sol=fit(words,e,cache()['tol'])
    assert sol['min_slack']>0 and not bad and not sol['actual_failed']
    report=dict(summary=doc,fit=sol,phase_word_sha256=hashlib.sha256(words.astype('<i8').tobytes()).hexdigest(),
                inputs=N,range_errors=bad)
    np.save(HERE/'W.npy',w.astype('<i2'));save('trits.json',report)
    print({k:v for k,v in sol.items() if k!='delta'},flush=True)
if __name__=='__main__':full()
