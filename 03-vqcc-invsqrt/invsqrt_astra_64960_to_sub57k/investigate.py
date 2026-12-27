from core import *
from prefix import solve,anf
from itertools import combinations
def net():
    K=11
    # For each switch group, compute all legitimate choices under zero-support care sets.
    live=np.zeros((K,K),int)
    for k in range(K):live[k,:K-k]=1
    signals=[]
    for j,a,b,ts in norm_root.NET11:
        sig=np.array([sum(k>=t for t in ts)&1 for k in range(K)])
        care=live[:,a]|live[:,b]
        for k in range(K):
            if sig[k]:live[k,[a,b]]=live[k,[b,a]]
        bs=lambda a:sum(int(v)<<i for i,v in enumerate(a))
        signals.append((j,a,b,bs(sig),bs(care)))
    base=[2047]+[bs(np.arange(K)>>i&1) for i in range(4)]
    print(base)
    for j,a,b,s,c in signals:
        dep=solve([x&c for x in base],s&c)
        print(j,a,b,bin(s),bin(c),dep)
        if dep==None:base.append(s)
    print(base)
    print('prices')
    for w in range(2,8):print(w,[NW.plan(n,w)[1] for n in range(3,12)])
from oracle import config
from build import make
def detail():
    c,d=make(config('root'))
    for i,bl in c.blocks.items():
        if i in (54,55,56,57):
            print(i, [tuple(g) for g in bl if g[0] in ('CCX','ANDC','CANDC','HMR','CREDIT','CBEG','CEND')])
def make_model():
    import survey
    from screen import Chart,brief
    t=Chart('root')
    for H,S,o in [(5,14,-2),(4,14,-2),(4,13,-4),(5,13,-4),(4,13,-5)]:
        h=survey.exact(H,o,S)
        for code in [(0,1,3,2),(0,1,2,3)]:
            r=survey.evaluate(t,h,code)
            print('price',S,H,o,code,brief(r),flush=True)
            if not r['rejected']:
                (ROOT/'tmp'/f"angle{S}_{H}_{o}_{code[2]}.json").write_text(__import__('json').dumps(r))
net()
detail()
make_model()

