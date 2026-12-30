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
def run(c):
    u,w,o,*_=loadcase(c)
    s=json.load(open('results/'+c+'_search.json'))
    name=min(s,key=lambda k:s[k]['raw_mHa'])
    t=graph(np.load('trees/'+c+'_'+name+'.npy'))
    best=s[name]['raw_mHa'];first=best
    hist=[];trials=0
    start=time.monotonic()
    order=np.random.default_rng(795).permutation(74)+1
    for i in order:
        a,b=np.argwhere(t==i)[0]
        if t[a,1-b]<=i:continue
        for d in (0,1):
            t[a,1-b],t[i,d]=t[i,d],t[a,1-b]
            e=edges(t)
            q=snap(u,e)
            val=e2(decode(q,e),w);trials+=1
            if val<best-1.e-10:
                best=val;hist.append((int(i),int(d),val))
            else:t[a,1-b],t[i,d]=t[i,d],t[a,1-b]
    e=edges(t);assert abs(e2(decode(snap(u,e),e),w)-best)<1.e-9
    np.save('trees/'+c+'_tree_min_q.npy',e)
    if c=='R11B':np.save('tree_min_q.npy',e)
    rec=dict(case=c,start=name,start_e2_mHa=first,final_e2_mHa=best,trials=trials,accepted=hist,elapsed_s=time.monotonic()-start,peak_rss=check())
    print(rec,flush=True)
    save('results/'+c+'_polish.json',rec)
if __name__=='__main__':
    for c in ['R11B','B28','R11','R14']:run(c)
