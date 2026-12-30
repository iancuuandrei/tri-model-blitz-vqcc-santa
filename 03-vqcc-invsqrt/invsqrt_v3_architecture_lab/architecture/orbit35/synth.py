# SPDX-License-Identifier: Apache-2.0
"""Small, reversible XOR/AND circuits by affine cofactoring.
Truth vectors are arithmetic compiler inputs. Only reversible logic is emitted.
"""
from env35 import *
from prefix import solve
from itertools import combinations
def pack(a):return int.from_bytes(np.packbits(a,bitorder='little'),'little')
def affine(x,y,n):
    if not len(y)or not y.any():return 0
    if y.all():return 1
    return solve([(1<<len(x))-1]+[pack((x>>k)&1)for k in range(n)],pack(y))

def mcx(c,live,target,aux):
    m=len(live)
    assert len(set(live+[target]))==m+1
    if not m:c.x(target)
    elif m==1:c.cx(live[0],target)
    elif m==2:c.ccx(*live,target)
    elif c.free:
        a=c.and_compute(*live[:2])
        mcx(c,[a]+live[2:],target,aux)
        c.and_erase(*live[:2],a)
    else:
        # A dirty ladder computes the last difference. Its duplicate
        # cancels every dependence on the incoming borrowed bits.
        temp=[i for i in aux if i not in live and i!=target]
        assert len(temp)>=m-2,(m,live,aux)
        for turn in (0,1):
            c.ccx(live[0],live[1],temp[0])
            for i in range(2,m-1):c.ccx(live[i],temp[i-2],temp[i-1])
            c.ccx(live[-1],temp[m-3],target)
            for i in range(m-2,1,-1):c.ccx(live[i],temp[i-2],temp[i-1])

def inject(c,x,t,inputs,values,aux,priority=()):
    """Fitted affine leaves of a reversible conditional XOR network."""
    n=len(x);split=[i for i in priority]+[i for i in range(n-1,-1,-1)if i not in priority]
    assert len(set(x+[t]))==n+1
    def emit(k,keys,out,controls):
        if not len(keys)or not out.any():return
        avail=split[k:]
        coeff=1 if out.all() else None
        if coeff is None and (len(keys)<40 or len(avail)<7):
            coeff=solve([(1<<len(out))-1]+[pack((keys>>j)&1)for j in avail],pack(out))
        if coeff is not None:
            ff=[x[j]for i,j in enumerate(avail) if coeff>>(i+1)&1]
            if not ff:
                if coeff:mcx(c,controls,t,aux+[x[j]for j in avail])
                return
            z=ff[0]
            for w in ff[1:]:c.cx(w,z)
            if coeff&1:c.x(z)
            mcx(c,controls+[z],t,aux+[x[j]for j in avail])
            if coeff&1:c.x(z)
            for w in ff[1:]:c.cx(w,z)
            return
        assert k<n,(keys,out)
        j=split[k];w=x[j];take=((keys>>j)&1).astype(bool)
        if not take.any() or take.all():
            return emit(k+1,keys,out,controls)
        # Shannon decomposition with a shared conjunction for both arms.
        if len(controls)>=1 and c.free:
            assert len(controls)==1
            q=c.and_compute(controls[0],w)
            emit(k+1,keys[take],out[take],[q])
            c.cx(controls[0],q)
            emit(k+1,keys[~take],out[~take],[q])
            c.cx(controls[0],q)
            c.and_erase(controls[0],w,q)
        else:
            emit(k+1,keys[take],out[take],controls+[w])
            c.x(w);emit(k+1,keys[~take],out[~take],controls+[w]);c.x(w)
    emit(0,inputs,values,[])
def bitfun(c,x,t,tab,aux,priority=()):
    ids=np.flatnonzero(tab>=0)
    inject(c,x,t,ids,tab[ids].astype(np.uint8),aux,priority)

def inc(c,x,flag,aux):
    # Modular increment, possibly controlled. Two extra clean wires are
    # enough even for long sequences by using the additive inverse of a
    # live unrelated word.
    if len(x)==1:c.cx(flag,x[0]);return
    if NW.plan(len(x)-2,len(c.free))[0] is not None and len(c.free)>=2:
        core.plus(c,[],x,flag)
    elif len(x)<=5:
        for i in range(len(x)-1,-1,-1):mcx(c,[flag]+x[:i],x[i],aux)
    else:
        assert set(aux).isdisjoint(x+[flag]) and len(aux)>=len(x)
        core.plus(c,aux[:len(x)],x,flag)
        c.flip(x);core.plus(c,aux[:len(x)],x);c.flip(x)

def check():
    for k in range(3,10):
        c=core.Tape(35);c.tag('DIRTY');c.reclaim(range(22,35))
        x=list(range(k));target=k
        mcx(c,x,target,list(range(k+1,25)))
        rng=np.random.default_rng(k)
        sim=K.Sim(16384,35)
        sim.set_word(range(35),rng.integers(0,1<<35,sim.n,dtype=np.int64))
        z=sim.q.copy();z[k]^=np.all(z[:k],axis=0);sim.run(c.ops)
        assert np.array_equal(sim.q,z),k
    print('borrowed ladders passed')
if __name__=='__main__':check()
