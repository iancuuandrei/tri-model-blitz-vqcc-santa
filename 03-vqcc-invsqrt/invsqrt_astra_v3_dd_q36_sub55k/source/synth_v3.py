"""Synthesize and exhaustively validate the Boolean cofactors for the DD circuit."""
from pathlib import Path
import numpy as np
from itertools import combinations
import json,sys,random
from synth_xag_sat import verify_xag
from v3_model import ROOT,load,words
from pysat.solvers import Cadical195
def eliminate(cols,target):
    """Solve a bit-sliced GF(2) system. Free variables also returned for cost search."""
    bas={};ker=[]
    for i,c in enumerate(cols):
        w=1<<i
        while c:
            j=c.bit_length()
            if j not in bas:bas[j]=(c,w);break
            cc,ww=bas[j];c^=cc;w^=ww
        if not c:ker.append(w)
    s=0
    while target:
        j=target.bit_length()
        if j not in bas:return None,ker
        cc,ww=bas[j];target^=cc;s^=ww
    return s,ker
def bits(v):return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
def one(x):return (x&-x).bit_length()-1
def support(t):
    while t:
        j=one(t);yield j;t^=1<<j
def qfactor(mask,n):
    m=[0]*n
    for b,(i,j) in enumerate(combinations(range(n),2)):
        if (mask>>b)&1:
            m[i]|=1<<j;m[j]|=1<<i
    out=[]
    for i in range(n):
        if m[i]:
            j=one(m[i]);u,v=m[j],m[i]
            out.append((u,v))
            for a in support(u):m[a]^=v
            for a in support(v):m[a]^=u
    return out
def express(x,cols,terms,n):
    return [j for j in support(x)]
def quadratic(X,y,trials=1):
    """Find a low rank quadratic extension and decompose its alternating matrix."""
    n=X.shape[1];onev=(1<<len(y))-1;target=bits(y)
    xs=[bits(z) for z in X.T]
    lin=[onev]+xs
    pair=[a&b for a,b in combinations(xs,2)]
    sol,ker=eliminate(lin+pair,target)
    if sol is None:return
    best=None;rng=random.Random(137)
    for it in range(max(1,min(1<<min(26,len(ker)),trials))):
        s=sol
        for i in support(it if len(ker)<=10 else rng.getrandbits(len(ker)) if it else 0):
            s^=ker[i]
        fac=qfactor(s>>(n+1),n)
        score=(len(fac),sum(a.bit_count()+b.bit_count() for a,b in fac)+((s&((1<<(n+1))-1)).bit_count()))
        if best and best[0]<=score:continue
        linmask=s&((1<<(n+1))-1)
        gates=[]
        for a,b in fac:
            linmask^=(a&b)<<1
            gates.append(dict(left=list(support(a)),right=list(support(b))))
        out=[j-1 for j in support(linmask)]+list(range(n,n+len(fac)))
        best=(score,dict(gates=gates,outputs=[out]))
    assert verify_xag(best[1],X,y)==0
    return best[1]
def muxprog(pr0,pr1,b,n):
    """Combine two XAG subprograms split on an input bit."""
    gs=[];out=[]
    for flip,pr in enumerate([pr0,pr1]):
        def move(j):return j if j<b else j+1 if j<n-1 else j+1+base
        base=len(gs)
        for g in pr['gates']:gs.append({k:[move(i) for i in v] for k,v in g.items()})
        gs.append(dict(left=[move(i) for i in pr['outputs'][0]],right=[b]+([] if flip else [-1])))
        out.append(n+len(gs)-1)
    return dict(gates=gs,outputs=[out])
def gatecost(pr,n):
    if pr is None:return 10**6
    score=[];depth=[]
    for gt in pr['gates']:
        dep=[i-n for i in gt['left']+gt['right'] if i>=n]
        depth.append(max([depth[i] for i in dep]+[0])+1)
        score.append(1+sum(score[i] for i in dep)*(1 if depth[-1]<3 else 3))
    return sum(score[j-n] for j in pr['outputs'][0] if j>=n)
def syn(X,y,nm='',partial=True):
    n=X.shape[1]
    ans=quadratic(X,y,256)
    if ans is not None:return ans
    # CaDiCaL with a bounded conflict count. A timeout does not imply a lower bound.
    from synth_depth2_progs import synth_d2
    care={int(x):int(yy) for x,yy in zip(X.astype('i8')@(1<<np.arange(n)),y)}
    choices=[]
    if partial:
        for i in range(n):
            pair=[]
            for b in (0,1):
                ix=(X[:,i]==b)
                a=quadratic(np.delete(X[ix],i,axis=1),y[ix],64)
                if a is None:break
                pair.append(a)
            if len(pair)==2:choices.append(muxprog(*pair,i,n))
    for a,b in ((1,1),(2,1),(2,2),(3,1),(3,2)):
        pr=synth_d2(n,care,a,b,conf_limit=3000)
        if pr:
            choices.append(pr)
            if gatecost(pr,n)<=3:break
    old=ROOT/f'm7_progs/{nm}.prog.json'
    if old.exists():
        p=json.loads(old.read_text())
        if not verify_xag(p,X,y):choices.append(p)
    if not choices:
        from synth_m7_all_progs import synth_fast
        choices.append(synth_fast(n,care))
    ans=min(choices,key=lambda p:gatecost(p,n))
    assert not verify_xag(ans,X,y)
    return ans
def truthcols(a,t,width):return {f'{t}{i}':((a>>i)&1).astype('u1') for i in range(width)}
def classify(nm,env,target,outpath,limit=500):
    """Choose quadratic extensions on the s=7 care set. The gate controlling s is separate."""
    names=list(env)
    X=np.column_stack(list(env.values())).astype('u1');y=target.astype('u1')
    rng=np.random.default_rng(108)
    if not np.all(np.bincount(np.unique(X,axis=0,return_inverse=True)[1],weights=y)>=0):raise AssertionError
    keys=(X.astype('i8')@(1<<np.arange(len(names))))
    inter=set(keys[y==1]) & set(keys[y==0])
    if inter:
        print(nm,'impossible',len(inter),[list(np.flatnonzero(keys==i)+1) for i in list(inter)[:2]])
        return None
    best=None
    for i in range(limit):
        if i==0:ix=np.arange(len(names))
        else:
            ix=rng.permutation(len(names))[:min(len(names),int((2*len(y))**.5)+i%4)]
        pr=quadratic(X[:,ix],y,1)
        if not pr:continue
        pr['inputs']=[names[j] for j in ix]
        code=len(pr['gates']),len(str(pr))
        if best is None or code<best[0]:best=(code,pr)
        if not code[0]:break
    if not best:
        print(nm,'no quadratic extension',flush=True)
        return None
    pr=best[1]
    X1=np.column_stack([env[t] for t in pr['inputs']])
    assert not verify_xag(pr,X1,y)
    print(nm,len(y),len(pr['gates']),'AND',flush=True)
    (outpath/(nm+'.json')).write_text(json.dumps(pr))
    return pr
def classifiers(F,tab,outpath):
    k,q,D,P=[a[:255] for a in load(F)]
    U=(P*2+tab[P+(1<<18)])^(k>=9).astype('i4')
    W,Y=words(k,q,U,True)
    v=truthcols(q,'v',7)
    for nm,vs,t in [('f8_div2',truthcols(D,'d',19),(k==8)|(k==9)),('f9_ho',truthcols(U,'u',20),k>=9)]:
        classify(nm,v|vs,t,outpath,8)
    import imodel
    _,rem=imodel.main_div(q.astype('i8'),U.astype('i8'),tail=7,top=18)
    env=truthcols(q,'v',4)|truthcols(rem,'r',2)|{f'y{i}':((Y>>(27-i))&1).astype('u1') for i in range(3,28)}
    classify('c8_end',env,k>=8,outpath,8)
    for ki in (9,10):
        classify(f'k{ki}_given_c8',{a:b[:63] for a,b in env.items()},k[:63]==ki,outpath,8)
def main_specs(q,U,Y):
    v=q.astype('i8')-128
    y={i:(Y>>(27-i))&1 for i in range(3,12)}
    r=U.astype('i8')
    f={}
    for t,add,flip in [(17,253-6*v,1^y[3]),(16,1+2*v,y[3]^y[4]),(15,257+2*v,y[4]^y[5]),(14,257+2*v,1^y[5])]:
        r=(r+(add.astype('i8')<<t))&((1<<24)-1)
        f[{17:'f16',16:'f15',15:'f14',14:'fp'}[t]]=(r>>23)&1
        r^=flip.astype('i8')*(511<<14)
    assert np.array_equal((r>>23)&1,y[6])
    env=truthcols(v,'v',7)|f|{f'y{i}':x for i,x in y.items()}
    tasks=[
    ('y3_pre16','v3 v4 v5 v6 f16',y[3]),
    ('y3_xor_y4_pre15','v2 v3 v4 v5 v6 f15',y[3]^y[4]),
    ('y4_xor_y5_pre14','v3 v4 v5 v6 f14',y[4]^y[5]),
    ('y5_post14','v2 v3 v4 v5 v6 fp',y[5]),
    ('y4_end','v2 v3 v4 v5 v6 y6',y[4]),
    ('v5_xor_y5','y3 y4 y6 v4 v3 v2',env['v5']^y[5]),
    ('ret_v4','y3 y4 y5 y6 y7 v3',env['v4']),
    ('y6_all','v1 v2 v3 v4 v5 v6 y7',y[6]),
    ]
    assert np.array_equal(env['v6']^(env['v5']&(1^y[4])),y[3])
    return [(nm,names.split(),np.column_stack([env[z] for z in names.split()]).astype('u1'),vals.astype('u1')) for nm,names,vals in tasks]
def make_specs(F,tab):
    k,q,D,P=load(F)
    U=2*P+tab[P+(1<<18)]^(k>=9).astype('i4')
    try:from quick import fastwords as route
    except OSError:route=words
    W,Y=route(k,q,U,True)
    # MAIN depends only on v and the 10 high bits of U through t=13.
    key=(q.astype('i8')<<11)|((U>>13)&127)|(((Y>>20)&15)<<7)
    _,ix=np.unique(key,return_index=True)
    specs=main_specs(q[ix],U[ix],Y[ix])
    for nm,names,X,y in specs:
        keys=X.astype('i8')@(1<<np.arange(len(names)))
        assert not set(keys[y==1])&set(keys[y==0]),nm
        _,ix=np.unique(keys,return_index=True)
        yield nm,names,X[ix],y[ix]
def synth(F,tab,outpath):
    outpath.mkdir(parents=True,exist_ok=True)
    classifiers(F,tab,outpath)
    for nm,ins,X,y in make_specs(F,tab):
        print('synth',nm,len(X),flush=True)
        pr=syn(X,y,nm)
        print(nm,len(pr['gates']),gatecost(pr,len(ins)),flush=True)
        pr['inputs']=ins
        (outpath/(nm+'.json')).write_text(json.dumps(pr))
if __name__=='__main__':
    from screen_v3 import adjust,table
    F,h,cut,slot,off=map(int,sys.argv[1:6])
    synth(F,adjust(table(F,h,cut),slot,off),ROOT/sys.argv[6])
