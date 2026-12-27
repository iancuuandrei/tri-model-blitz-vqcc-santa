# SPDX-License-Identifier: Apache-2.0
"""Hill-climb the 3|8 product order for the window rescheduler. Products commute
(each XORs a product into word targets), so any order is a valid plan; the order only
changes which high directions must be live together, hence the number of creations."""
from pipe import *
import io,contextlib
import window as win
import banks
def evaluate(k,plan,table,order,seed,protect,dest=None):
    outs,used,first=banks.extract(plan)
    perm=[outs[i] for i in order]
    win.extract=lambda p:(perm,used,first)
    win.TABLE=table
    buf=io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            cost,det=win.build(k,plan,dest,Random(seed),protect=protect)
    except Exception:
        cost,det=None,None
    finally:
        win.extract=banks.extract;win.TABLE=None
    return cost,det
def climb(k,plan,iters,out,early=27):
    table=np.load('guarded.npz')['angle_words']
    outs,_,_=banks.extract(plan);n=len(outs)
    order=list(range(n))
    best=None
    for s in range(4):
        for p in (5,6,7,8,10,12):
            c,_=evaluate(k,plan,table,order,235+k+1000*s,p)
            if c and (best is None or c<best[0]):best=(c,235+k+1000*s,p)
    cost,seed,protect=best
    print(k,'start',cost,seed,protect,flush=True)
    rng=Random(7*k+1)
    for it in range(iters):
        o=order[:]
        i=rng.randrange(early,n);j=min(n-1,max(early,i+rng.randint(-6,6)))
        if rng.random()<0.5:o[i],o[j]=o[j],o[i]
        else:o.insert(j,o.pop(i))
        c,_=evaluate(k,plan,table,o,seed,protect)
        if c is not None and c<=cost:
            if c<cost:print(k,'iter',it,c,flush=True)
            cost=c;order=o
    Path(out).mkdir(parents=True,exist_ok=True)
    c,det=evaluate(k,plan,table,order,seed,protect,Path(out)/f'angle_k_{k}.plan')
    assert c==cost
    res=dict(k=k,plan=plan,cost=c,det=det,seed=seed,protect=protect,order=order)
    (Path(out)/f'climb_{k}.json').write_text(json.dumps(res)+'\n')
    print(k,'final',c,det,flush=True)
if __name__=='__main__':climb(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
