# SPDX-License-Identifier: Apache-2.0
from lab import *
cap(151000000)
lib()
from lambda_floor_polish import context,hprime,factors,read
from schur_fast import derivatives,schur_numpy
from shared_residue import validate,_requirements,suffix_order
from onebody_residue import match
import heapq
T=W/'waterfilling_trees'
T.mkdir(exist_ok=True)
BUD=[200,225,250,275,300,325,335,375,385,450]
def spectrum(u,w,H,e,one):
    # With eigenvalues fixed by H, the derivative of lambda vv^T has
    # squared Frobenius norm 2 lambda^2 ||dv||^2 on the unit sphere.
    vals,V=np.linalg.eigh(H)
    def single(a,lam):
        x,d=derivatives(a,e)
        return 2*lam[:,None]**2*(np.einsum('ijk,ijk->ij',d,d)+np.einsum('ijk,ik->ij',d,x)**2)
    s1=single(V.T,vals)
    s2=[]
    for a,z in zip(u,w):
        v,d=derivatives(a,e)
        assert np.max(abs(abs(np.sum(a*v,1))-1))<2.e-12
        s2.append(schur_numpy(v,z,d))
    s2=np.vstack(s2)
    assert np.min(s2)>-1.e-10
    extra={} if one is None else dict(S1_submitted=single(one,match(one,H)[0]))
    return dict(S1=s1,S2=s2,**extra)
def synth(u,w,H):
    vals,V=np.linalg.eigh(H)
    F=(u@u.swapaxes(1,2))**2
    g=4*(w*(w@(w.swapaxes(1,2)@F@w))).sum(2)
    weights=np.vstack([u.reshape(-1,76)**2*np.sqrt(g.reshape(-1,1)),(V.T**2)*(np.sqrt(2)*abs(vals[:,None]))])
    mass=np.sum(np.vstack([g.reshape(-1,1)*u.reshape(-1,76)**2,2*vals[:,None]**2*V.T**2]),0)
    sim=weights.T@weights
    sim/=np.sqrt(np.outer(sim.diagonal(),sim.diagonal()))
    def merge(power):
        q=[(mass[i]**power,i,i) for i in range(76)]
        heapq.heapify(q)
        for t in range(75):
            a,_,p=heapq.heappop(q);b,_,c=heapq.heappop(q)
            heapq.heappush(q,(a+b,76+t,(p,c)))
        return q[0][2]
    def split(ids,frac):
        if len(ids)==1:return int(ids[0])
        M=sim[np.ix_(ids,ids)]
        order=ids[np.linalg.eigh(np.diag(M.sum(1))-M)[1][:,1].argsort()]
        h=max(1,int(round(len(ids)*frac)))
        return (split(order[:h],frac),split(order[h:],frac))
    def peel(ids,h):
        if h==0:return split(ids,.5)
        return int(ids[0]),peel(ids[1:],h-1)
    def edges(node):
        out=[]
        def rec(x,level=0):
            if isinstance(x,int):return x
            a,b=sorted(rec(v,level+1) for v in x)
            out.append((level,a,b))
            return a
        assert rec(node)==0
        return validate(np.array(sorted(out))[:,1:].copy())
    return {k:edges(t) for k,t in {'huff':merge(1),'power':merge(2),'skew':split(np.arange(76),.30),
    'peel':peel(np.argsort(-mass),6),'comb':peel(np.argsort(-mass),75)}.items()}
def summary(E):
    a=np.sort(E)
    return dict(E=E,ratio=a[-1]/a[0],bottom={str(n):a[:n].sum()/a.sum() for n in [30,40,50,55]})
def variance(E,b):
    return float((E*4.**(7-np.asarray(b))).sum()*(np.pi/64)**2/12)
def free(E,m):
    b=np.full(75,2)
    for _ in range(m-75):
        b[np.argmax(np.where(b<7,E*4.**(7-b),-1.))]+=1
    return dict(b=b,var=variance(E,b),xor_total=cost(b).sum())
def lane(E,mono):
    # State: last word width and accumulated true transition cost.
    d={(0,0):(0.,())}
    for x in E:
        new={}
        for (prev,n),(value,path) in d.items():
            for i in range(1,(prev if mono and prev else 6)+1):
                key=i,n+max(i,prev)
                cand=value+float(x)*(4**(6-i))
                if key not in new or cand<new[key][0]:new[key]=cand,path+(i+1,)
        d=new
    out={}
    for (last,n),v in d.items():
        if n not in out or v<out[n]:out[n]=v
    return out
def solve(E,mode):
    if mode=='batch':
        d={5*k:(v,tuple(np.repeat(b,5))) for k,(v,b) in lane(E.reshape(15,5).sum(1),True).items()}
    else:
        d={0:(0.,())}
        for j in range(5):
            f=lane(E[j::5],mode=='lane')
            temp={}
            for n,(x,a) in d.items():
                for m,(y,b) in f.items():
                    if n+m not in temp or x+y<temp[n+m][0]:temp[n+m]=(x+y,a+b)
            d=temp
        d={k:(x,np.array(b).reshape(5,15).T.ravel()) for k,(x,b) in d.items()}
    out={}
    for m in BUD:
        n=min((i for i in d if i<=m),key=lambda k:d[k][0])
        b=np.array(d[n][1])
        assert cost(b).sum()==n and np.isclose(variance(E,b),d[n][0]*(np.pi/64)**2/12)
        out[str(m)]=dict(var=variance(E,b),b=b,xor_total=n)
    return out
def study(k):
    z,u,w,o,one=read(inputs[k])
    base,_=context()
    H=hprime(factors(u,w),o,base)
    old={'phys':np.load(spec),'T167':np.load(V/'trees/T167_refined.npy'),'T212':np.load(V/'trees/T212_refined.npy')}
    if one is not None:old['native']=z['tree_edges']
    elif (inputs[k].parent/'tree.npy').exists():old['native']=np.load(inputs[k].parent/'tree.npy')
    else:old['native']=old['T212']
    new=synth(u,w,H)
    result={}
    for name,e in {**old,**new}.items():
        e=validate(e)
        s=spectrum(u,w,H,e,one)
        E1=s['S1'].sum(0);E2=s['S2'].sum(0)
        E=E1+E2
        order=suffix_order(e,E)
        ed=validate(e[order])
        prior=_requirements(e)
        assert np.all(np.argsort(order)[prior[1:]]<np.argsort(order)[1:])
        np.save(T/f'{k}_{name}.npy',ed)
        np.savez(T/f'{k}_{name}_spectrum.npz',original=e,order=order,**s)
        entry=dict(original=e,order=order,edges=ed,S1=summary(E1),S2=summary(E2),joint=summary(E),
            sorted_legal=bool(np.all(np.diff(E[order])<=0)),new=name in new,
            inversions=int((E[prior[1:]]<E[1:]).sum()))
        if one is not None:entry['S1_submitted']=summary(s['S1_submitted'].sum(0))
        entry['free']={str(m):free(E[order],m) for m in BUD}
        entry['batch']=solve(E[order],'batch')
        entry['lane']=solve(E[order],'lane')
        entry['any']=solve(E[order],'any')
        entry['unreordered']=solve(E,'batch')
        entry['relaxed_order']=solve(np.sort(E)[::-1],'batch')
        entry['fixed']={tag:variance(E[order],np.repeat(list(map(int,b)),5)) for tag,b in sched.items()}
        result[name]=entry
        print(k,name,entry['inversions'],round(entry['joint']['ratio'],2),round(entry['joint']['bottom']['50'],4),*[round(1e6*entry['batch'][str(m)]['var'],2) for m in [450,335,250]],'S',round(E1.sum(),4),round(E2.sum(),4),peak(),flush=True)
    save(T/f'{k}.json',result)
if __name__=='__main__':
    for k in ('22','24','11','15','26'):study(k)
    save('spec_peak.json',dict(peak_bytes=peak()))

