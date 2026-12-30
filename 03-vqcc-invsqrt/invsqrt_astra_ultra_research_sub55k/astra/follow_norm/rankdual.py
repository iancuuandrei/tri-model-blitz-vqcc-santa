from ranklift import *
def tryall(n,edges,budget,occ):
    cn=CNF();V=[];D=[]
    for i,(a,b) in enumerate(edges):
        v=[cn.var()for i in range(n)];v[a]=v[b]
        cn.ad(*v);V.append(v)
        D.append(occ>>i&1)
    ws=[[cn.var()for i in edges] for k in range(10)]
    for k in range(1,10):
        for j in range(n-k):
            x=[1 if i==j else -1 for i in range(n)]
            for t,(a,b) in enumerate(edges):
                if not D[t]:
                    g=cn.both(cn.pari(cn.both(u,v)for u,v in zip(V[t],x)),ws[k][t])
                    x[a]=cn.xor(x[a],g);x[b]=cn.xor(x[b],g)
                else:
                    g=cn.both(cn.xor(x[a],x[b]),ws[k][t])
                    x=[cn.xor(v,cn.both(g,c)) for v,c in zip(x,V[t])]
            for i,y in enumerate(x):cn.ad(y if i==j+k else -y)
    with Cadical195(bootstrap_with=cn.c)as sat:
        sat.conf_budget(budget)
        r=sat.solve_limited()
        info=dict(result=str(r),edges=edges,n=n,occ=occ,stats=sat.accum_stats(),nv=cn.n,nc=len(cn.c))
        if r:
            z=set(sat.get_model())
            info.update(V=[[i for i,q in enumerate(v)if q in z]for v in V],masks=[sum((q in z)<<i for i,q in enumerate(w))for w in ws])
    return info
if __name__=='__main__':
    data=[]
    for n in (10,11):
        edges,fixed=instance(n)
        l=len(edges)
        for e in [edges,[(n-1-b,n-1-a) for a,b in edges[::-1]]]:
            for o in [(1<<l)-1,(1<<(l//2))-1,((1<<l)-1)^((1<<(l//2))-1)]:
                rec=tryall(n,e,75000,o)
                data.append(rec);print(rec,peak(),flush=True)
                if rec['result']=='True':break
    save('rankdual.json',dict(runs=data))
