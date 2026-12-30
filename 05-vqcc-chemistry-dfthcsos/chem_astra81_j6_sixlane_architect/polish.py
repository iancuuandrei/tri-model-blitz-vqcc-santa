"""Greedy NNI sweep. Compare exact packed Frobenius errors after fresh nearest rounding."""
from common import *
def graph(e):
    v=np.arange(N)+75;t=np.empty_like(e)
    for k in range(74,-1,-1):
        p,c=e[k];t[k]=v[p],v[c];v[p]=k
    return t
def edges(t):
    v=np.arange(151)-75;e=np.empty_like(t)
    for k in range(74,-1,-1):
        i,j=sorted(v[t[k]])
        assert i>=0
        e[k]=i,j;v[k]=i
    return e
from design import certify
def run(c):
    rng=np.random.default_rng(814)
    u,w,o,*_=loadcase(c)
    def score(e):return e2(decode(snap(u,e),e),w)
    t=graph(np.load('trees/'+c+'_winner.npy'));base=score(edges(t))
    st=json.load(open('results/'+c+'_search.json'))
    k=min((k for k in st if k.startswith('stiff')),key=lambda k:(round(st[k]['followers'],9),-st[k]['leader']))
    stiff=np.load('trees/'+c+'_'+k+'.npy');certify(stiff)
    np.save('trees/'+c+'_tree_stiff_prefix_j6.npy',stiff)
    sig=np.zeros(151,int)
    for j in range(74,-1,-1):
        a,b=t[j];assert sig[a]==sig[b]
        sig[j]=sig[a]^(1<<(j%6))
    def path(a):
        if a>=75:return []
        return [a]+path(int(np.where(t==a)[0][0])) if a>0 else [0]
    best=base;history=[]
    cand=[]
    for i in range(75):
        for j in range(i+1,75):
            if sig[t[i,0]]!=sig[t[j,0]]:continue
            for a in range(2):
                if t[i,a]<=j:continue
                for b in range(2):
                    dist=len(set(path(i))^set(path(j)))
                    cand.append((dist+rng.random()*1.7,i,a,j,b))
    n=0
    for _,i,a,j,b in sorted(cand):
        if t[i,a]<=j:continue
        t[i,a],t[j,b]=t[j,b],t[i,a]
        e=edges(t);certify(e)
        val=score(e);n+=1
        if val<best-1.e-10:
            best=val;history.append([n,i,a,j,b,val]);print(c,n,val,flush=True)
        else:t[i,a],t[j,b]=t[j,b],t[i,a]
        if n==160:break
    e=edges(t);certify(e)
    assert abs(score(e)-best)<1.e-9
    for name in ['max_followers','min_q','stiff_prefix']:
        p='tree_'+name+'_j6.npy'
        r=stiff if name=='stiff_prefix' else e
        np.save('trees/'+c+'_'+p,r)
        if c=='R11B':np.save(p,r)
    save('receipts/polish_'+c+'.json',dict(trials=n,base=base,best=best,stiff=k,accepted=history,peak_rss=check()))
if __name__=='__main__':
    for c in sys.argv[1:] or ['R11B','B28']:run(c)
