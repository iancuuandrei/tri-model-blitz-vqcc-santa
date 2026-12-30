# SPDX-License-Identifier: Apache-2.0
"""Search local split rotations with a cached exact Schur price for nonzero splits.
Selection uses a sorted relaxation. Re-evaluate the resultant tree from scratch.
"""
from spectrum import *
from functools import lru_cache
@lru_cache(None)
def root(t):
    return min(map(root,t)) if isinstance(t,tuple) else t
@lru_cache(None)
def leaves(t):
    return leaves(t[0])|leaves(t[1]) if isinstance(t,tuple) else 1<<t
def combine(a,b):
    return (a,b) if root(a)<root(b) else (b,a)
def original(e):
    a=list(range(76))
    for p,c in e[::-1]:a[p]=combine(a[p],a[c])
    return a[0]
def export(t):
    todo=[t];e=[]
    while todo:
        t=todo.pop(0)
        if isinstance(t,tuple):
            e.append([root(t[0]),root(t[1])])
            todo.extend(t)
    return validate(np.array(e))
def key(t):return leaves(t[0]),leaves(t[1])
def allkeys(t):
    if isinstance(t,tuple):
        yield key(t)
        yield from allkeys(t[0])
        yield from allkeys(t[1])
def opts(t):
    for a,b in (t,t[::-1]):
        if isinstance(a,tuple):
            i,j=a
            yield combine(combine(i,b),j)
            yield combine(combine(j,b),i)
            for x in opts(a):yield combine(x,b)
    if all(isinstance(z,tuple) for z in t):
        (a,b),(c,d)=t
        yield combine(combine(a,c),combine(b,d))
        yield combine(combine(a,d),combine(b,c))
def search(k,u,w,H,roots):
    ev,V=np.linalg.eigh(H)
    cache={}
    def add(keys):
        todo=sorted(keys-cache.keys())
        for begin in range(0,len(todo),40):
            batch=todo[begin:begin+40]
            masks=np.asarray([[(i>>j)&1 for j in range(76)] for pair in batch for i in pair],float)
            amp=V.T**2@masks.T
            score=(ev**2*2)@(amp[:,::2]+amp[:,1::2])
            for v,z in zip(u,w):
                mass=v**2@masks.T
                a=np.sqrt(np.maximum(mass[:,::2],1.e-50))
                b=np.sqrt(np.maximum(mass[:,1::2],1.e-50))
                ratio=b/a
                d=v[:,None,:]*(ratio[:,:,None]*masks[::2]-masks[1::2]/ratio[:,:,None])
                score+=schur_numpy(v,z,d).sum(0)
            cache.update(zip(batch,score))
    def score(t):
        val=np.sort([cache[g] for g in allkeys(t)])[::-1]
        return val@price
    # Mixed Lagrangian of legal fixed budgets 200/335/385, relaxed order.
    scale=['554444333333333','776555555555555','777666666666555']
    price=sum(np.repeat(4.**(7-np.array(list(map(int,b)))),5)/s for b,s in zip(scale,[49,4.5,2.1]))
    add({g for t in roots for g in allkeys(t)})
    t=min(roots,key=score)
    start=score(t)
    for sweep in range(20):
        cand=list(opts(t))
        add({g for q in cand for g in allkeys(q)})
        x=min(cand,key=score)
        if score(x)>=score(t)-1e-10:break
        t=x
    print(k,'rotations',sweep,'splits',len(cache),'fraction',score(t)/start,peak(),flush=True)
    return export(t)
def run(k):
    z,u,w,o,one=read(inputs[k])
    H=hprime(factors(u,w),o,context()[0])
    data=json.loads((T/f'{k}.json').read_text())
    e=search(k,u,w,H,[original(np.array(data[t]['original'])) for t in ['T167','T212','phys','native','skew']])
    s=spectrum(u,w,H,e,one)
    E1=s['S1'].sum(0);E2=s['S2'].sum(0)
    E=E1+E2
    order=suffix_order(e,E)
    prior=_requirements(e)
    ed=validate(e[order])
    name='hybrid'
    np.save(T/f'{k}_{name}.npy',ed)
    np.savez(T/f'{k}_{name}_spectrum.npz',original=e,order=order,**s)
    entry=dict(original=e,order=order,edges=ed,S1=summary(E1),S2=summary(E2),joint=summary(E),
        sorted_legal=bool(np.all(np.diff(E[order])<=0)),new=True,inversions=int((E[prior[1:]]<E[1:]).sum()))
    if one is not None:entry['S1_submitted']=summary(s['S1_submitted'].sum(0))
    entry['free']={str(m):free(E[order],m) for m in BUD}
    for mode in ('batch','lane','any'):entry[mode]=solve(E[order],mode)
    entry['unreordered']=solve(E,'batch')
    entry['relaxed_order']=solve(np.sort(E)[::-1],'batch')
    entry['fixed']={tag:variance(E[order],np.repeat(list(map(int,b)),5)) for tag,b in sched.items()}
    data[name]=entry
    save(T/f'{k}.json',data)
    print(k,name,entry['joint']['ratio'],entry['joint']['bottom']['50'],*[entry['batch'][str(m)]['var'] for m in [450,335,200]],peak(),flush=True)
if __name__=='__main__':
    from spectrum import _requirements
    for k in ('24','22','11','15','26'):run(k)
    save('hybrid_peak.json',dict(peak_bytes=peak()))

