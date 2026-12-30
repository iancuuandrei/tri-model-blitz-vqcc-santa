"""Independent acceptance check on the sub-58k rows in the width screen.
A failure with unconstrained angles on a restriction also rules out a full fit
with those exact arithmetic selectors and fixed phase lifts.
"""
from implicit import *
sys.path.insert(0,str(here.parent/'new_m6'))
import exp_full_domain as M6
def screen(m,f,x):
    k,n,q,r=M6.norm_root_m(x,m)
    s,_=M6.div1_alpha1(q,r,m,F1=f,rows=24-m)
    D=M6.div2_dividend_m(s,24-m)
    _,P=M6.div2_alpha1(q,D,m,24-m,1,25-m)
    tbl,b=M6.ho_table_alpha1(m,7,26)
    U=2*P+tbl[np.clip((P>>7)+b,0,len(tbl)-1)]
    y,_=M6.main_m(q,U,m)
    return observable(y,k),int(((U<-(1<<(26-m)))|(U>=1<<(26-m))).sum())
def run():
    out=[]
    lo=256
    cache=np.load(here/'ref.npz')
    t=cache['t'][lo-1:];g=cache['g'][lo-1:]
    for m,f in [(5,4),(6,4),(7,5)]:
        W=np.empty_like(t);overflow=0
        for start in range(lo,N+1,65536):
            x=np.arange(start,min(start+65536,N+1))
            w,bad=screen(m,f,x)
            W[start-lo:start-lo+len(w)]=w; overflow+=bad
        e=((W.astype(np.uint64)<<28)-g).view(np.int64)
        res=tune(W,e,t,free=True)
        if 'witness' in res:
            res['witness']=[int(i)+lo-1 for i in res['witness']]
        if 'worst_x' in res:res['worst_x']+=lo-1
        obs=dict(m=m,f=f,x=[lo,N],overflow=overflow,relaxed=res)
        out.append(obs)
        print(m,f,overflow,res.get('margin'),res.get('upper_ticks_sample'),flush=True)
        (here/'narrow.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()

