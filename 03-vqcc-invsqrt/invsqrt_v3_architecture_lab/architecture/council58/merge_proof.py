# SPDX-License-Identifier: Apache-2.0
"""Single-merge obstructions. Basis change by two cofactors; no systematic
search over supports is necessary for many of the 2640 functions."""
from round_basis import *
from check_phase import distance,features as manual
from itertools import combinations
# 4-bit truth table, address = x_i + 2*x_j. Up to output complement
# (absorbed by free bias) discard constants and projections.
CASES=[(i,j,m)for i,j in combinations(range(33),2)for m in (1,2,4,8,6)]
PERIOD=1<<61
def combine(w,i,j,m):
    x=((w>>i)&1)+2*((w>>j)&1)
    return (m>>x)&1
def checkterm(x,c,truth):
    r=sum(int(v)*int(truth[t][0])for t,v in zip(x,c))
    b=sum(abs(int(v))*int(truth[t][1])for t,v in zip(x,c))
    return distance(r,PERIOD)>b
def clean(x,c):
    div=reduce(gcd,c)
    if not div:return None
    return tuple((int(k),int(y)//div)for k,y in zip(x,c)if y)
def propose(db,seed,rem):
    pair=basis(db,seed)
    if pair is None:return
    ix,A=pair
    w=columns(db[ix])[0]
    x=list(map(int,ix+1))
    truth={j:(int(db['ref'][j-1]),int(db['tol'][j-1]))for j in x}
    P=[cofactor(A,j)for j in range(33)]
    for i,j,m in rem:
        g=combine(w,i,j,m)
        u=sum(P[i][t]for t in np.flatnonzero(g))
        v=sum(P[j][t]for t in np.flatnonzero(g))
        lam=[v*a-u*b for a,b in zip(P[i],P[j])]if (u or v)else P[j]
        if max(map(abs,lam))>0:
            den=reduce(gcd,lam)
            coeff=[y//den for y in lam]
            if checkterm(x,coeff,truth):
                yield (i,j,m),clean(x,coeff)
def write(found):
    uniq={v:i for i,v in enumerate(dict.fromkeys(found.values()))}
    doc=dict(proofs=list(uniq),index=[[*key,uniq[found[key]]]for key in sorted(found)],unresolved=sorted(set(CASES)-found.keys()))
    save('merges.json',doc)
def read_found():
    if not (HERE/'merges.json').is_file():return {}
    prev=json.loads((HERE/'merges.json').read_text())
    return {(i,j,m):tuple(tuple(z)for z in prev['proofs'][k])for i,j,m,k in prev['index']}
def seed_search():
    db=cache()
    single=json.loads((HERE/'phase_certificate.json').read_text())['cases']
    found=read_found()
    for rec in single:
        t=rec['drop']
        ix=np.array(rec['x'])-1
        a,b=[columns(db[ix],j)[0]for j in (0,1)]
        for i,j,m in CASES:
            if t not in (i,j):continue
            u=combine(a,i,j,m)
            if np.array_equal(u,combine(b,i,j,m)) and u@np.asarray(rec['signed_weights'],np.int64)==0:
                found[i,j,m]=clean(rec['x'],rec['signed_weights'])
    print('single',len(found),flush=True)
    for seed in range(12):
        rem=set(CASES)-found.keys()
        if not rem:break
        batch=dict(propose(db,seed,rem))
        found.update(batch)
        print(seed,len(found),flush=True)
    write(found)
    print('remaining',len(CASES)-len(found),sorted(set(CASES)-found.keys())[:30],flush=True)
if __name__=='__main__':seed_search()
