"""One re-fit of phase angles for a fixed numerical correction. No gate claims."""
from confirm import *
if __name__=='__main__':
    data=json.loads((HERE/'candidate.json').read_text())
    T,D=(np.array(data[v]) for v in ['T','D'])
    w=np.empty(N,np.int64);e=np.empty_like(w);tol=np.empty_like(w)
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        p=second(quotient(g,d,'24444444')[0],d)^np.maximum(0,k-7)
        u=make_terms(p,T,D)[0]
        y,r=main(q,u)
        obs=observable(y,k)^(((1^(y>>5)^(y>>6)^(y>>13)^(y>>14))&(k==9))<<11)
        target,tx=reference(x)
        off=np.where(x==1,7,np.where(x==2,4,np.where(x==3,3,0)))
        z=((obs.astype(np.uint64)<<28)+(off.astype(np.uint64)<<61)-target).view(np.int64)
        w[i:i+len(x)]=obs;e[i:i+len(x)]=z;tol[i:i+len(x)]=tx
    soln=ft.fit(w,e,tol)
    assert soln['actual_failed']==0 and soln['min_slack']>=data['numeric']['min_slack']-32
    print({k:v for k,v in soln.items() if k!='delta'},flush=True)
    budgets=[]
    for Q,pair in [(36,514.5),(35,525)]:
        cap=58000/Q-729.5-pair-soln['charge']
        budgets.append(dict(Q=Q,pair=pair,other=729.5,phase=soln['charge'],limit_scale_and_correction=cap,limit_at_scale10=cap-10))
    print(budgets)
    (HERE/'refit.json').write_text(json.dumps(dict(samples=N,phase=soln,conditional_budget=budgets),indent=2)+'\n')
