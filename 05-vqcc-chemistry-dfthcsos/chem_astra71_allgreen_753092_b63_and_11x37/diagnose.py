"""Audit word-assisted invariants, row-space bounds and sign-chart changes."""
from tables import *
def invariants(q):
    n=len(q)
    addr=[vec((np.arange(n)>>i)&1) for i in range(11)]
    res=[];p=[0]*30
    for b in range(15):
        group=q[:,5*b:5*b+5]
        nxt=[vec((v>>j)&1) for v in group.T for j in range(6)]
        d=[x^y for x,y in zip(p,nxt)]
        cols=d+[x&y for x in d for y in addr]+[(p[i]&p[j])^(nxt[i]&nxt[j]) for i,j in itertools.combinations(range(30),2)]
        rr=len(span(cols))
        res.append(dict(k=b,linear_kernel=30-len(span(d)),quadratic_columns=len(cols),quadratic_kernel=len(cols)-rr))
        p=nxt
    return res
def changed(q,e,v):
    # A sine of zero kills the new child, a cosine of zero kills the parent.
    alive=np.zeros((len(q),76),bool);alive[:,0]=True
    rows=[]
    for i,(p,c) in enumerate(e):
        x=q[:,i]%64
        y=v[:,i]%64
        assert np.array_equal(np.minimum(x,64-x),np.minimum(y,64-y))
        rows.append((int(((q[:,i]!=v[:,i])&alive[:,p]).sum()),int(((q[:,i]!=v[:,i])&~alive[:,p]).sum())))
        alive[:,c]=alive[:,p]&(x!=0);alive[:,p]&=x!=32
    return np.sum(rows,axis=0).tolist()
if __name__=="__main__":
    v=load('inputs/submission_v3.npz');x=v['angle_words'];e=v['tree_edges'];ix=list(range(75));ix[2],ix[3]=3,2
    g,labels=gauge(x[:,ix],e[ix])
    b=load('inputs/submission_28_63_24_j5_rank426.npz');w=b['angle_words']
    z={'rank426':invariants(w),'V3':invariants(x),'V3_rephased':invariants(g),
       'live_and_zero_parent_chart_changes':changed(x[:,ix],e[ix],g),
       'gauge_rank':len(span(labels)), 'gauge_rank_over_address':len(span(labels+[(1<<185)-1]+[vec(np.arange(185)>>i&1) for i in range(8)]))-9}
    for label,q in [('rank426',w),('V3_rephased',g)]:
        h=len(q)//8
        nr=[]
        for k in range(15):
            g0=grid(q,k,7);c,f=select(g0);r=len(span(c))
            base=9+(5 if label=='V3_rephased' and k else 0)
            nr.append(dict(k=k,mixed_rank=r,loose_floor=max(0,r-base)+(r+1)//2))
        z[label+'_mixed']=nr
    Path('logs/invariants.json').write_text(json.dumps(z,indent=2))
    print(z['live_and_zero_parent_chart_changes'],z['gauge_rank_over_address'])
    for k in ('rank426','V3','V3_rephased'):print(k,[x['quadratic_kernel'] for x in z[k]])
