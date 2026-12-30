# SPDX-License-Identifier: Apache-2.0
"""All affine / one-product predicates of s18, low remainder and both divisor rounding bits."""
from dlast import *
import itertools
def lp_prep(w,t,n,top=240):
    cert=json.loads((BASE/'receipts/phase_stream_candidates.json').read_text())['full_checks']['y0^k0^k1']
    mods=cert['mods'][:];mods[0]-=1<<28
    z=refs()
    keys=[v[0]-1 for v in cert['dual']]+list(range(255))
    for k in ('W0','W1'):
        sc=np.empty(N,I)
        for x in chunks(65536):
            W=t[k][x-1]
            sc[x-1]=z[x-1,1].view(I)-np.abs(err(w,W,x)+subset_sum(W,mods))
        keys.extend(worst_rows(sc,top).tolist())
        if k=='W1':
            for j in range(1<<min(5,n)):
                cell=(t['key']&((1<<min(5,n))-1))==j
                hits=np.flatnonzero(cell)
                if len(hits):keys.extend(hits[worst_rows(sc[hits],8)].tolist())
    return np.unique(keys).astype(I)
def parity(n):
    v=np.arange(1<<n)
    return np.array([[(int(i)&int(j)).bit_count()&1 for j in v] for i in v],np.uint8)
def enumerate_small(n):
    p=parity(n);z=p0f(np.arange(1<<n)).astype(np.uint8)
    yield from ((a,0,0,t,z^p[a]^t) for a in range(1<<n) for t in (0,1))
    for a in range(1,1<<n):
        for b in range(a+1,1<<n):
            if a^b<=b:continue
            base=z^(p[a]&p[b])
            for c in range(1<<n):
                yield c,a,b,0,base^p[c]
                yield c,a,b,1,base^p[c]^1
def columns(w,t,idx):
    x=idx+1;rt=refs()[idx]
    f=t[idx]
    return (f['W0'],f['W1'],f['key'],err(w,f['W0'],x),err(w,f['W1'],x),rt[:,1].view(I))
def lp4(n):
    w=get();t=get_tables(w)
    learn=lp_prep(w,t,n)
    cnt=len(learn);A,B,K,C,D,T=columns(w,t,learn)
    results=[];fitted=[];goal=0
    mask=(1<<n)-1
    for c,a,b,i,action in enumerate_small(n):
        change=action[K&mask]
        W=np.where(change,B,A);e=np.where(change,D,C)
        try:q=solve_lp(W,e,T,33)
        except Exception as ex:
            results.append([None,c,a,b,i]);continue
        ub=q['upper'];results.append([ub,c,a,b,i])
        if ub<=goal:continue
        W=np.where(action[t['key']&mask],t['W1'],t['W0'])
        x=np.arange(1,N+1)
        e=err(w,W,x); del x
        ft=full_fit(W,e,refs()[:,1].view(I),33,learn)
        del W,e
        print(n,c,a,b,i,ub,ft['min_margin'],flush=True)
        fitted.append([c,a,b,i,ft])
        goal=max(goal,ft['min_margin'])
        learn=np.unique(np.r_[learn,[o[0]-1 for o in ft['dual']]])
        A,B,K,C,D,T=columns(w,t,learn)
    ok=[u for u in results if u[0] is not None]
    print('total',len(results),'solved',len(ok),'best',sorted(ok,reverse=True)[:3],len(learn),flush=True)
    write(f'dlast_lp{n}',dict(inputs=n,total=len(results),solved=len(ok),start=cnt,stop=len(learn),best=sorted(ok,reverse=True)[:50],full=fitted,learn=learn.tolist()))
if __name__=='__main__':lp4(int(sys.argv[1]))
