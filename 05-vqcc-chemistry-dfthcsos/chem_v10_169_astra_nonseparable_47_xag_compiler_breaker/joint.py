# SPDX-License-Identifier: Apache-2.0
from search import *
from priority66_153 import emit_staged_47_153
import random,itertools
from priority66_153 import _mapped_pairs

def prep(x,y,emitter=emit_staged_47_153):
    mask=detect_invariant_controls_153(x,y,low_bits=4)['planted_high_masks']
    cx,piv,M=synthesize_word_basis_transform(mask,n_word_bits=35,word_offset=11)
    dt=pack_bits_35((unpack_bits_35(x^y)@M.T)&1,j=5)
    pc=(unpack_bits_35(x)@M.T)&1
    planted=[(q,pack(pc[::16,q-11])) for q in piv]
    full=contract_general(dt,low_bits=4)
    X,fan,*_=contract_general(dt[:-1],low_bits=4) if len(x)%16==1 else full
    def emit(groups,orders,seed):
        return emitter(dt,full,groups,orders,borrow_wires=[],planted_high=planted,
                 word_cx_ops=cx,gl11_cx_ops=[],use_t_post=len(x)%16==1,seed=seed,max_ccz=12,use_batched_cczif=True)
    return X,fan,emit

def nullv(rows,m):
    S={}
    for v in rows:
        while v:
            j=v.bit_length()-1
            if j in S:v^=S[j]
            else:S[j]=v;break
    ker=[0]
    for i in range(m):
        if i not in S:
            u=1<<i
            for j in sorted(S):
                if (S[j]&u).bit_count()&1:u|=1<<j
            ker+=[v^u for v in ker]
    return ker[1:]
def lift(s,a,m=20):
    return sum(s<<(j*m) for j in each(a))
def insert(S,v):
    while v:
        j=v.bit_length()-1
        if j in S:v^=S[j]
        else:S[j]=v;return j
    return -1
def odd(X,cols,rng,n=300):
    m=X.shape[2]
    base=X[1:,cols,:].reshape(len(X)-1,-1)
    phi=[pack(r) for r in d._gf2_nullspace(base)]
    if len(phi)<11:return
    planes=[(a,b) for a in range(1,32) for b in range(a+1,32) if a^b>b]
    for it in range(n):
        S={}; dual=[]
        while len(dual)<11:
            v=dot(rng.randrange(1,1<<len(phi)),phi)
            if insert(S,v)>=0:dual.append(v)
        F=[[dot(a,[(r>>(i*m))&((1<<m)-1) for i in range(5)]) for r in dual] for a in range(32)]
        ps=[(s,a,b) for a,b in planes for s in nullv(F[a]+F[b],m)]
        if len(ps)<44:continue
        for rep in range(4):
            rng.shuffle(ps)
            S={};chosen=[]
            for s,a,b in ps:
                p=insert(S,lift(s,a))
                if p<0:continue
                if insert(S,lift(s,b))<0:del S[p];continue
                chosen.append((s,a,b))
                if len(chosen)==44:break
            if len(chosen)==44:
                singles={s:a for a in [1,2,3] for s in nullv(F[a],m) if insert(S.copy(),lift(s,a))>=0}
                if singles:yield chosen,singles,it
                break

def materialize(X,cols,fan,ps,s,a):
    vec=[lift(j,t) for j,u,v in ps for t in (u,v)]+[lift(s,a)]
    B=np.array([[(v>>i)&1 for i in range(100)] for v in vec],np.uint8).T
    M=X[1:,cols,:].reshape(len(X)-1,-1).T
    G=d._gf2_solve_mat(B,M)
    assert G is not None and np.array_equal((B@G)&1,M)
    low=[1<<i for i in cols]
    return _mapped_pairs([(dot(t,fan),u,v,pack(G[2*i])<<1,pack(G[2*i+1])<<1) for i,(t,u,v) in enumerate(ps)],low),dot(a,low),pack(G[-1])<<1

def joint(x,y,seed=169,limit=300):
    X,fan,emit=prep(x,y)
    P,Q,R=G555
    rng=random.Random(seed)
    first=next(odd(X,P,rng,limit),None)
    if first is None:return
    p,sa,i=first
    for q,sb,j in odd(X,Q,rng,limit):
        inter=sa.keys()&sb.keys()
        if inter:break
    else:return
    s=min(inter)
    pp,a,u=materialize(X,P,fan,p,s,sa[s])
    qq,b,v=materialize(X,Q,fan,q,s,sb[s])
    pp.append((dot(s,fan),a,b,u,v))
    for sd in range(seed,seed+8):
        r=solve_block_plane143(X[:,R],fan,[10],seed=sd,tries=10)
        if not r:continue
        rr=_mapped_pairs(r[0],[1<<c for c in R])
        orders=sorted([R[:k]+R[k+1:4]+[R[k],15] for k in range(4)],key=lambda o:sum(bool((ma|mb)&((1<<o[-2])|(1<<15))) for _,ma,mb,*_ in rr))
        for order in orders[:1]:
            out=emit([pp,qq,rr],[P[2:],Q[2:],order],sd)
            if out and out[1]['expected_one_way']<=224:
                out[1].update(engine='joint_odd_169',trials=[i,j],cross=[a,b,s],dt=[11,11,10])
                return *out,'trajectory'
if __name__=='__main__':
    from bench169 import bench
    for k in [4,5,7,8]:
        x,y=pair(np.load(f'trial{k}.npy'),k)
        t=time.time()
        out=joint(x,y)
        print(k,time.time()-t,out and out[1],flush=True)
        if out:bench(f'joint_B{k}',x,y,out)




