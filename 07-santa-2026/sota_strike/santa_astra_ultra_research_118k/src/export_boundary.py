from incidence import *
from count import heuristic
def build():
    A=programs();P=load();rank=rows(PRIORITY);out=[]
    for i in P:
        p=P[i];g=Graph(p,A[i])
        v,s,base,extra,supports,core,pa=relations(g)
        n=len(v);T=set(p.targets)
        lb=heuristic(p)[0] if i in rank else 0
        with (ROOT/'data'/('cut_'+i+'.txt')).open('w',encoding='ascii',newline='\n') as f:
            print(n,s,len(g.prog),lb,file=f)
            for u in range(s,n):
                print(*pa[u],int(v[u] in T),int(u not in core),v[u],file=f)
        out.append(dict(id=i,n=n-s,rank_slots=n-s-len(core),extras=len(extra),support=len(core),lb=lb))
    table('results/coloop.csv',out)
    (ROOT/'data'/'priority.txt').write_text('\n'.join(rank)+'\n',encoding='ascii')
if __name__=='__main__':build()
