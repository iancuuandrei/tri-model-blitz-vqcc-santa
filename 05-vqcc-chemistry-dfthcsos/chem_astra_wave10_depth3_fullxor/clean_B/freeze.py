# SPDX-License-Identifier: Apache-2.0
"""Search a high defect with the left neighbor pinned, then recompile the right chain."""
from synth import *
from lift38 import paired
from relation import data
from support38 import setup
from archive import dump
import shutil
def single(w,dead,k,r=3):
    N=(1<<152)-1
    rows,_=data(k,w);_,B,_,_=setup()
    holes=[list(map(int,np.flatnonzero(dead[:1216,5*k+j])))for j in range(5)]
    frozen=min(range(5),key=lambda j:len(holes[j]))
    X=[sum(((v>>i)&1)<<(j+1) for j,v in enumerate(rows[:-1]))for i in range(210) if i//7%6<2 or i//42==frozen]
    K=perp([a&N for a in B]+X,152)
    rng=Random(31121+37*k+1231*r)
    if len(K)<r:return
    for it in range(5000):
        Z=[mul(rng.getrandbits(len(K)),K)for _ in range(r)]
        if len(span(Z))!=r:continue
        S={}
        for j,h in enumerate(holes):
            if j==frozen:continue
            u=[]
            for a in h:
                b,l=divmod(a,8);y=(1<<(l-1)) if l else 127
                u.append(sum(((z>>b)&1)<<(7*s)for s,z in enumerate(Z))*y)
            S[j]=span(u)
            if len(S[j])!=7*r:break
        else:
            c=w.copy()
            for j in S:
                for t in range(2,6):
                    base=7*(6*j+t)
                    goal=sum(((mul(z>>1,rows)>>base)&127)<<(7*i)for i,z in enumerate(Z))
                    for i in bits(solve(S[j],goal)):c[holes[j][i],k*5+j]^=96 if t==5 else 1<<t
            new,_=data(k,c);assert all(mul(z>>1,new)==0 for z in Z)
            assert not np.any((c!=w)&~dead)
            return c,Z,dict(frozen=frozen,dim=len(K),attempt=it,changed=int((w!=c).sum()),rank=len(span(new[:-1])))
def prep(source,folder,k=11):
    path=Path(folder);path.mkdir(exist_ok=True)
    z=dict(np.load(source));w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    c,Z,info=single(w,dead,k)
    assert np.array_equal(deadmask(c,z['tree_edges']),dead)
    z['angle_words']=c;print('pinned',info,flush=True)
    np.savez(path/'factor.npz',**z);dump(path/'pin.json',info)
    pair,stats=paired(k,c,Z,615)
    dump(path/f'paired{k}.json',[pair,stats]);print('lift',stats['linear_rank'],flush=True)
def chainfit(source,folder,rounds):
    path=Path(folder);path.mkdir(exist_ok=True)
    z=dict(np.load(source));w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    initial=w.copy();info=[]
    for k in (12,13,14):
        t=Dataset(w,k,dead);best=None
        for i in range(int(rounds)):
            alg=trial if i<rounds-2 else optimize_trial
            rec=alg(t,414235+1000*k+i)
            if rec is None:continue
            cost=len(rec['terms'])+79
            if best is None or cost<best[0]:
                best=cost,rec
                print('new',k,i,cost,[m['products']for m in rec['groups']],flush=True)
            if cost<=(225 if k==12 else 221):break
        assert best
        cost,rec=best
        for a,f in rec['edits']:
            for i in bits(f):
                j=5*k+i//7;assert dead[a,j]
                w[a,j]^=1<<(i%7)
        meta=encode(w,rec,path/f'angle_k_{k}.plan',save=False)
        meta.update(seed=rec['seed'],groups=rec['groups']);info.append(meta)
        dump(path/'progress.json',info)
    assert np.array_equal(w[:,:60],initial[:,:60])
    assert np.array_equal(deadmask(w,z['tree_edges']),dead)
    np.savez(path/'factor.npz',**z)
    print('right',sum(x['ccx']for x in info),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prep(*sys.argv[2:])
    else:chainfit(sys.argv[2],sys.argv[3],int(sys.argv[4]))