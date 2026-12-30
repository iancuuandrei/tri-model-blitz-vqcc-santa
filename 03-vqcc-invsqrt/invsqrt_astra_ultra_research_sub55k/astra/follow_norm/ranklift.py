"""Test full linear transvections preserving a fixed list of output directions.
Directions are the edges of a near network. Input parities are arbitrary.
Use common support-cycle constraints and an exact symbolic propagation.
"""
from env_local import *
from pysat.solvers import Cadical195
from itertools import combinations
def instance(n):
    f=PROJECT/'receipts'/('shift_10_14_877511.log' if n==10 else 'shift_11_16_127108.log')
    z=next(l for l in f.read_text().splitlines()if l.startswith('final '))
    edges=[divmod(int(k,16),16) for k in z.split(' steps ')[1].split(' masks')[0].split()]
    fixed=[int(k,16) for k in z.split(' masks ')[1].split(' faults')[0].split()]
    return edges,[0]+fixed
def connected(n,edges,mask,k):
    blocks=[1<<i for i in range(n)]
    for h,(a,b) in enumerate(edges):
        if (mask>>h)&1:
            join=blocks[a]|blocks[b]
            for i,v in enumerate(blocks):
                if v&join:blocks[i]=join
    return all(blocks[i]==blocks[i+k] for i in range(n-k))
def masks(n,edges,fixed,loose):
    out=[]
    for k in range(10):
        if k not in loose:
            assert connected(n,edges,fixed[k],k)
            out.append([fixed[k]])
        else:
            c=[m for m in range(1<<len(edges)) if m.bit_count()>=n-k
               and all((fixed[g]^m).bit_count()>=n-max(k,g) for g in range(1,10) if g not in loose)
               and connected(n,edges,m,k)]
            out.append(c)
    for k in loose:
        for i in loose:
            if k!=i and len(out[i])*len(out[k])<1000000:
                out[k]=[m for m in out[k] if any((m^g).bit_count()>=n-max(i,k)for g in out[i])]
    return out
class CNF:
    def __init__(self):self.c=[[1]];self.n=1
    def var(self):self.n+=1;return self.n
    def ad(self,*v):self.c.append(list(v))
    def both(self,a,b):
        if a==-b or a==-1 or b==-1:return -1
        if a==b or b==1:return a
        if a==1:return b
        v=self.var()
        self.c.extend([[-a,-b,v],[a,-v],[b,-v]])
        return v
    def xor(self,a,b):
        if a==b:return -1
        if a==-b:return 1
        if a==1:return -b
        if b==1:return -a
        if a==-1:return b
        if b==-1:return a
        v=self.var()
        self.c.extend([[-a,-b,-v],[a,b,-v],[a,-b,v],[-a,b,v]])
        return v
    def pari(self,vs):
        s=set()
        for v in vs:
            if -v in s:
                s.remove(-v);s.symmetric_difference_update([1])
            elif v!=-1:s.symmetric_difference_update([v])
        a=-1
        for v in sorted(s,key=abs):a=self.xor(a,v)
        return a
    def word(self,opts,L):
        # Recursive Shannon relation, no cardinality encoding.
        if len(opts)==1:return [1 if opts[0]>>i&1 else -1 for i in range(L)]
        w=[self.var() for i in range(L)]
        def rec(pos,vals,ex):
            if not vals:self.c.append(ex);return
            if len(vals)==1:
                for i in range(pos,L):self.c.append(ex+[w[i] if vals[0]>>i&1 else -w[i]])
                return
            rec(pos+1,[v for v in vals if v>>pos&1],ex+[-w[pos]])
            rec(pos+1,[v for v in vals if not v>>pos&1],ex+[w[pos]])
        rec(0,opts,[])
        return w
def main(n,loose,budget):
    edges,fixed=instance(n); M=masks(n,edges,fixed,loose)
    info=dict(n=n,loose=loose,mask_sizes=list(map(len,M)),edges=edges)
    if not all(M):info['result']='no connected control words';return info
    cn=CNF();V=[]
    for a,b in edges:
        v=[cn.var()for i in range(n)]
        v[a]=v[b]
        cn.ad(*v);V.append(v)
    ws=[cn.word(v,len(edges))for v in M]
    for k in range(1,10):
        for j in range(n-k):
            x=[1 if i==j else -1 for i in range(n)]
            for t,(a,b) in enumerate(edges):
                if ws[k][t]==-1:continue
                g=cn.both(cn.pari(cn.both(u,v)for u,v in zip(V[t],x)),ws[k][t])
                x[a]=cn.xor(x[a],g);x[b]=cn.xor(x[b],g)
            for i,y in enumerate(x):cn.ad(y if i==j+k else -y)
    print(info,len(cn.c),peak(),flush=True)
    with Cadical195(bootstrap_with=cn.c)as sat:
        sat.conf_budget(budget)
        r=sat.solve_limited()
        info.update(result=str(r),stats=sat.accum_stats(),nv=cn.n,nc=len(cn.c))
        if r:
            z=set(sat.get_model())
            info.update(V=[[i for i,q in enumerate(v)if q in z]for v in V],masks=[sum((q in z)<<i for i,q in enumerate(w))for w in ws])
    return info
if __name__=='__main__':
    data=[]
    for n in (10,11):
        for ls in ((1,),(1,2),(1,3),(1,4)):
            rec=main(n,ls,30000)
            data.append(rec)
            print(rec['n'],ls,rec['mask_sizes'],rec['result'],flush=True)
            if rec['result']=='True':break
    save('ranklift.json',dict(runs=data))
