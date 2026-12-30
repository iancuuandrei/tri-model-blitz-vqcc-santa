# SPDX-License-Identifier: Apache-2.0
"""Search a common list of transpositions routing the upper triangular shifts.
The linear rank of the difference of two supported shifts gives a pairwise
lower bound on the Hamming distance of their control words. At equality for
shift 0 vs shift k, every switch is a forest edge in a residue-class cycle.
"""
from common import *
from pysat.solvers import Solver
from pysat.formula import IDPool
from pysat.card import CardEnc,EncType
import itertools,random
def test(L,K,net):
    for k in range(K+1):
        a=list(range(L-k))+[-1]*k
        for (u,v),cls in net:
            if k in cls:a[u],a[v]=a[v],a[u]
        assert a==[-1]*k+list(range(L-k)),(k,a)
    return True
def conflict(a,b,c,d):
    if (a,b)==(c,d):return True
    if len({a,b,c,d})==3:
        v=next(iter({a,b}&{c,d}))
        return (a+b-2*v)%100000>(c+d-2*v)%100000
    return a<c<b<d or c<a<d<b
def encode(L=11,K=9,n=14,lin=0,mode=1,triangle=True):
    pp=IDPool();v=pp.id;C=[];add=C.append
    ed=list(itertools.combinations(range(L),2))
    E=[{e:v() for e in ed} for _ in range(n)]
    U=[[v() for j in range(L)] for _ in range(n)]
    A=[[v() for t in range(n)] for k in range(K+1)]
    def atleast(lst,d):
        if d<=0:return
        if d==len(lst):
            C.extend([[s]for s in lst]);return
        C.extend(CardEnc.atleast(lst,bound=d,vpool=pp,encoding=EncType.seqcounter).clauses)
    def amo(lst):
        if len(lst)>14:C.extend(CardEnc.atmost(lst,bound=1,vpool=pp,encoding=EncType.seqcounter).clauses)
        else:C.extend([[-i,-j] for i,j in itertools.combinations(lst,2)])
    def xo(x,y,z):
        C.extend([[-x,-y,-z],[x,y,-z],[x,-y,z],[-x,y,z]])
    for u in A[0]:add([-u])
    for t,ee in enumerate(E):
        add(list(ee.values()));amo(list(ee.values()))
        for i in range(L):
            sub=[ee[e] for e in ed if i in e]
            add([-U[t][i]]+sub)
            for s in sub:add([-s,U[t][i]])
        # Lexicographic first among any commuting block. An identical
        # transposition can be merged if no intermediate edge touches it.
        for (i,j),s in ee.items():
            for r in range(t):
                add([-s,-E[r][i,j]]+sum(([U[g][i],U[g][j]] for g in range(r+1,t)),[]))
                if mode>=1 and r+1<t:
                    for m in range(i+1,L-1):
                        add([-s,-U[r][m]]+[E[r][h,m] for h in range(i+1) if h<m]+[E[r][m,j]]*(int(m<j))+
                            sum(([U[g][i],U[g][j]] for g in range(r+1,t)),[]) if m<j else
                            [-s,-U[r][m]]+[E[r][h,m] for h in range(i+1) if h<m]+[E[r][j,m]]+
                            sum(([U[g][i],U[g][j]] for g in range(r+1,t)),[]))
            if t:
                for e,p in E[t-1].items():
                    if e>(i,j) and len({*e,i,j})==4:add([-s,-p])
        if lin:xo(A[1][t],A[8][t],A[9][t])
    # At every switch t an active shift swaps both slots. Values are
    # one-hot per live token, with the upper k zero slots interchangeable.
    H={}
    for k in range(1,K+1):
        pos=[[[v() for j in range(L)] for i in range(L-k)] for t in range(n+1)]
        for t,pt in enumerate(pos):
            for i,z in enumerate(pt):
                add(z);amo(z)
                if t==0:add([z[i]])
                if t==n:add([z[i+k]])
            for j in range(L):amo([z[j] for z in pt])
        for t in range(n):
            g=A[k][t];hits=[v() for _ in range(L)]
            for j in range(L):
                s=U[t][j];h=hits[j]
                C.extend([[-s,-g,h],[s,-h],[g,-h]])
            for i in range(L-k):
                a=pos[t][i];b=pos[t+1][i]
                for j,u in enumerate(hits):
                    C.extend([[u,-a[j],b[j]],[u,a[j],-b[j]],[-u,-a[j],-b[j]]])
                for (j,h),s in E[t].items():
                    C.extend([[-s,-g,-a[j],b[h]],[-s,-g,-a[h],b[j]],[-s,-g,a[j],-b[h]],[-s,-g,a[h],-b[j]]])
        H[k]=pos
    diff={}
    for i,k in itertools.combinations(range(K+1),2):
        if i==0:ls=A[k]
        else:
            ls=[v() for t in range(n)]
            for s,t,g in zip(A[i],A[k],ls):xo(s,t,g)
        diff[i,k]=ls
        d=L-k;atleast(ls,d)
        if i==0:
            extra=v();atleast(ls+[-extra],d+1)
            if k<=2 and 2*n==3*L-5:add([-extra])
            # A d-edge realization of the required partial permutation
            # cannot mix different residue classes. Within each residue
            # it is a minimal factorization of the forward cycle.
            good=[(a,b) for a,b in ed if (b-a)%k==0]
            B=[{} for _ in range(n)]
            for t in range(n):
                for e in ed:
                    if e not in good:add([extra,-ls[t],-E[t][e]])
                    elif k<=3:
                        w=B[t][e]=v()
                        add([extra,-ls[t],-E[t][e],w])
            if k<=3:
                for e,f in itertools.product(good,repeat=2):
                    if (e[0]-f[0])%k==0 and conflict(*e,*f):
                        for t in range(n):
                            for s in range(t):
                                add([-B[s][e],-B[t][f]])
        if i>0 and i<=2 and k<=4 and mode>=2:
            extra=v();atleast(ls+[-extra],d+1)
            if (i,k)==(1,2) and 2*n==3*L-5:add([-extra])
            # Express the differing swaps in the moving reference of i.
            for t in range(n):
                for j in range(L):
                    add([extra,-ls[t],-U[t][j]]+[r[j] for r in H[i][t]])
                for e,s in E[t].items():
                    if k-i==1:continue
                    a,b=e
                    for y in range(L-i):
                        add([extra,-ls[t],-s,-H[i][t][y][a]]+[H[i][t][h][b] for h in range(L-i) if h!=y and (h-y)%(k-i)==0])
    if triangle:
        for i,j,k in itertools.combinations(range(min(6,K+1)),3):
            rem=2*n-(L-j)-2*(L-k)
            toggles=[]
            for t in range(n):
                a,b,c=diff[i,j][t],diff[i,k][t],diff[j,k][t]
                if rem<2:add([a,b])
                else:
                    g=v();toggles.append(g);add([a,b,-g]);add([-a,g]);add([-b,g]);add([-c,g])
            if toggles:atleast(toggles,n-rem//2)
            for h in [(i,j),(i,k),(j,k)]:
                d=L-h[1]
                atleast([-a for a in diff[h]],n-d-rem)
    return C,E,A,pp.top
def search(L=11,K=9,n=14,lin=0,mode=1,seed=0,limit=300000):
    st=time.perf_counter()
    c,E,A,nvar=encode(L,K,n,lin,mode)
    if seed:random.Random(seed).shuffle(c)
    print('start',L,K,n,lin,mode,seed,limit,len(c),nvar,peak(),flush=True)
    tag=f'shift_sat_{L}_{K}_{n}_{lin}_{mode}_{seed}'
    with Solver(name='cadical195',bootstrap_with=c) as solver:
        solver.conf_budget(limit)
        result=solver.solve_limited()
        data=dict(L=L,K=K,n=n,linear_reverse=bool(lin),mode=mode,seed=seed,limit=limit,clauses=len(c),variables=nvar,
             result='UNKNOWN' if result is None else 'SAT' if result else 'UNSAT',stats=solver.accum_stats(),seconds=round(time.perf_counter()-st,3))
        if result:
            yes=set(z for z in solver.get_model() if z>0)
            net=[(next(e for e,j in est.items() if j in yes),[k for k in range(1,K+1) if A[k][t] in yes]) for t,est in enumerate(E)]
            assert test(L,K,net)
            data['net']=net
    print(data,flush=True)
    write(tag,data)
if __name__=='__main__':search(*map(int,sys.argv[1:]))
