from core import *
i='scored_0051'
g=Graph(load()[i],programs()[i])
S=g.s
N=g.n
pa={u:tuple(g.first[g.v[x]] for x in g.parents[u]) for u in range(S,N) if g.first[g.v[u]]==u}
ch={i:set() for i in range(N)}
for u,vv in pa.items():
    for x in vv: ch[x].add(u)
def normal(done,trace=False):
    while True:
        work=pa.keys()-done
        active={i for i in done if ch[i]&work}
        cand=[i for i in work if all(x in done for x in pa[i])]
        d={i:int(bool(ch[i]))-sum(ch[x]&work=={i} for x in set(pa[i])) for i in cand}
        legal=[i for i in cand if len(active)+d[i]+(not ch[i])<=48]
        good=[i for i in legal if d[i]<=0]
        if not good: return active,cand,d,legal
        u=min(good,key=lambda i:(d[i],i))
        if trace: print('fire',u,'pressure',len(active),'delta',d[u])
        done.add(u)
for base in [105,100,95,90,80,74,63,59,50]:
    done=set(range(base)); active,cand,d,legal=normal(done)
    print(base,len(done),len(active),sorted(legal))
    for j in sorted(legal)[:22]:
        done1=done|{j}; a,_,_,l=normal(done1)
        if len(done1)>len(done)+1: print(' ',j,len(a),sorted(done1-done))
print('tips 108')
done=set(range(108));a,c,d,l=normal(done,True)
print(len(a),c,d,l)
