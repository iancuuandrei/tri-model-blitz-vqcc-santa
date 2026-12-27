# SPDX-License-Identifier: Apache-2.0
"""Price within-loader relations at J=5. Each newly omitted output has a
five-word XOR identity relative to address bits, valid across all 1,840 rows."""
import numpy as np
from affine import STEP,curvature
from column_prune import factors, plan, search, edit, verify
def schedules(q,g,h):
    absprice=np.maximum(h-np.abs(g)/STEP,.045*h)
    v=absprice.reshape(len(q),15,5)
    first=np.min(v,axis=2)
    second=np.sort(v,axis=2)[:,:,1]
    result=set()
    for cut in (0,.25,.60,.82):
        prices=np.sort(first,axis=0)[:int(len(q)*(1-cut))].sum(0)
        order=np.argsort(prices)
        for k in range(1,14):
            r=np.zeros(15,dtype=int)
            r[order[:k]]=1
            result.add(tuple(map(int,r)))
        if cut in (0,.60):
            merged=np.column_stack([prices,2*prices+.6*np.sort(second,axis=0)[:int(len(q)*(1-cut))].sum(0)])
            for k in range(6,16):
                result.add(tuple(map(int,np.bincount(np.argsort(merged.ravel())[:k]//2,minlength=15))))
    return sorted(result,key=lambda r:(-sum(r),r))
def evaluate(q,g,h,b,tries=10):
    cache={}; options=[]
    for ix,r in enumerate(schedules(q,g,h)):
        plans=[]
        for j,k in enumerate(r):
            if k==0: continue
            if (j,k) not in cache:
                sl=slice(5*j,5*j+5)
                P=factors(k,5,6027+101*j+7*k)
                z=plan(q[:,sl],g[:,sl],h[:,sl],k,P)
                z['j']=j
                cache[j,k]=z
            plans.append(cache[j,k])
        bill,take,tags,masks=search(plans,b,tries,6060+ix)
        options.append(dict(k=sum(r),index=ix,profile=r,plans=plans,bill=bill,take=take,tags=tags,masks=masks))
    options.sort(key=lambda t:(-t["k"],t["bill"]))
    return options
if __name__=="__main__":
    with np.load("submission_28_63_24_tight.npz",allow_pickle=False) as z:
        h=curvature(z["U"],z["W"],z["tree_edges"])
        q=z["angle_words"][76:]
    opts=evaluate(q,np.zeros_like(h),h,63,5)
    for k in sorted(set(v["k"] for v in opts)):
        v=next(x for x in opts if x["k"]==k)
        new=edit(q,v['plans'],v['take'],v['tags'],5)
        delta=(new.astype(int)-q[v['take']].astype(int)+64)%128-64
        assert np.isclose(v["bill"],(h[v["take"]]*delta**2).sum())
        print(k,v["profile"],round(v["bill"],6),round(np.sqrt(19.009**2+4.e6*v["bill"]*STEP**2),4))

