import sys; sys.path.insert(0,'tools')
from elf import *
import math,collections
P=load_puzzles(PUZ); F=load_progs(FRONT); C=load_progs(CLEAN)
def vals(p,prog):
    R=[0]*48
    for i,v in enumerate(p['start'] if isinstance(p,dict) else p.starts): R[i]=v
    out=[]
    for op,a,b,d in prog:
        x,y=R[a],R[b]; v={'+':x+y,'-':x-y,'*':x*y,'/':x//y if y else 0}[op]; out.append((v,op,x,y)); R[d]=v
    return out
def ana(p,prog):
    st=set(p['start'] if isinstance(p,dict) else p.starts); T=set(p['targets'] if isinstance(p,dict) else p.targets)
    vs=vals(p,prog); d={}
    for v,op,x,y in vs:
        if v not in d and v not in st: d[v]=(op,x,y)
    users=collections.defaultdict(set)
    for v,(op,x,y) in d.items():
        users[x].add(v); users[y].add(v)
    # exclusive ancestors of each target (single derivation graph)
    res=[]
    for t in T:
        if t not in d: continue
        F={t}; ch=True
        stack=[t]
        while ch:
            ch=False
            for v in list(F):
                for o in d[v][1:]:
                    if o in d and o not in F and o not in T and users[o]<=F: F.add(o); ch=True
        res.append((t,len(F)))
    priv=sum(f for t,f in res); return len(d),len(res),priv,res
if __name__=='__main__':
    ids=sys.argv[1:]
    for i in ids:
        i='scored_'+i if len(i)==4 else i
        for nm,S in (('F',F),('C',C)):
            n,nt,pr,res=ana(P[i],S[i]); h=collections.Counter(f for t,f in res); bits=sum(math.log2(t) for t,f in res)/len(res)
            print(i[7:],nm,'n',n,'targets',nt,'priv',pr,'shared',n-pr,'avg bits %.1f'%bits,'bits/op %.2f'%(bits*nt/n),dict(sorted(h.items())))
