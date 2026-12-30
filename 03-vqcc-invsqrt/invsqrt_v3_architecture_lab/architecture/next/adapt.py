"""One odd slope and one integer offset per prefix, testing all input constraints."""
from convolution import *
def try_set(h,b,f,t):
    # delta is the change in signed odd slope, in two-steps
    rr=[]
    for j in [0,-1,1,-2,2,-3,3]:
        try: rez=approx(h,b,f,t,j,True)
        except AssertionError: continue
        rr.append((j,*rez))
    q=np.stack([a[1] for a in rr]);hi=q.max(axis=0)
    target=min(int(hi.min()),int(sol['min_slack']))
    which=np.argmax(q>=target,axis=0)
    T=np.array([rr[w][2][i] for i,w in enumerate(which)])
    D=np.array([rr[w][0] for w in which])
    vals=np.stack([e[3] for e in rr])[np.repeat(which,1<<(13-h)),np.arange(8192)]
    cost=score(vals,margin)
    assert cost.min()>=target
    result=dict(h=h,b=b,frac=f,scale=t,terms=rr[0][-1],intercepts=len(T),slack_best=int(hi.min()),min_slack=int(cost.min()),changed_slopes=int((D!=0).sum()),bad_bins=int((hi<=0).sum()),bad_cells=int((cost<=0).sum()))
    return result,T,D,vals
def go():
    out=[]
    for h in (6,7,8):
        for f in (0,1,2,3):
            for t in (0,1,2):
                score0,T,D,v=try_set(h,7,f,t)
                out.append(score0)
                if score0['min_slack']>0:print(score0,flush=True)
                (HERE/'adapt.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':go()
