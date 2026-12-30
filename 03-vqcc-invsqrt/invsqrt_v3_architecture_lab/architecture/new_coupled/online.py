"""Root-to-reciprocal in place, by translations of the active residue."""
from experiment import *

def bound(p,split_bias=False):
    # floor(2^52 / (p-.5)) is a threshold on the full odd root code.
    # Divide by two and remove the fixed 1 to obtain a threshold on r.
    if split_bias:
        beta=np.where(p < (5<<23),8,-3)
        return (((1<<56)//(16*p-beta))-1)>>1
    return (((1<<53)//(2*p-1))-1)>>1

def online(q,D,k,mode='exact',record=None,invert=True):
    # 2*r+1 = R = 2^16*sqrt(n) +/- the front-end error.
    r=((2*q+1)<<17)-D-1
    head=np.full_like(D,3<<24)
    B=bound(head,mode=='biased')
    v=B-r
    n=26
    bad=(v<-(1<<(n-1)))|(v>=(1<<(n-1)))
    if record is not None:
        fixed=[(np.minimum(k,7),3)]
        record['input']=[fixed+[(q,7),(D,18)]]
        record['state']=[fixed+[(v,n)]]
        record['sources']=[]
        record['alive']=[]
    digits=np.zeros_like(D)
    stop=24
    if mode.startswith('freeze'):
        cut=int(mode[6:])
    else:
        cut=24
    for j in range(1,stop+1):
        z=(v>=0).astype(np.int64)
        digits=2*digits+z
        head=head+((2*z-1)<<(24-j))
        prev=B
        if j<=cut:
            B=bound(head,mode=='biased')
        else:
            if j==cut+1:
                # frozen difference at the midpoint, rounded once at +2 guard bits
                p0=head-((2*z-1)<<(24-j))
                step=1<<(24-j)
                slope=(((1<<55)//(2*(p0-step)-1))-((1<<55)//(2*(p0+step)-1))+2)>>2
            B=prev+(1-2*z)*((slope+(1<<(j-cut)))>>(1+j-cut))
        delta=B-prev
        v=v+delta
        n=26-j
        bad|=(v<-(1<<(n-1)))|(v>=(1<<(n-1)))
        v=((v+(1<<(n-1)))&((1<<n)-1))-(1<<(n-1))
        if record is not None:
            a=fixed+[(v,n),(digits,j)]
            record['state'].append(a)
            source=[(abs(delta),n)]
            record['sources'].append(source)
            record['alive'].append(record['state'][-2]+source)
    y=head-1+(v>=0)
    if invert:
        # Reverse without the original root. Prefix from top j stored bits.
        # The nondiscarded residual sits on the low 2 wires.
        back=v.copy()
        def prefix(j):
            return (1<<25)+(((digits>>(24-j))*2+1)<<(24-j))
        for j in range(24,0,-1):
            s=1-((digits>>(24-j))&1)
            if j<=cut:
                a=bound(prefix(j),mode=='biased')-bound(prefix(j-1),mode=='biased')
            else:
                p0=prefix(cut)
                step=1<<(23-cut)
                slope=(((1<<55)//(2*(p0-step)-1))-((1<<55)//(2*(p0+step)-1))+2)>>2
                a=(2*s-1)*((slope+(1<<(j-cut)))>>(1+j-cut))
            b=26-j
            back=((back-a)&((1<<b)-1))-(s<<b)
        assert np.array_equal(bound(3<<24,mode=='biased')-back,r)
    return y,bad

def ranks():
    x=np.unique(np.r_[np.arange(1,133),np.random.default_rng(103).integers(1,N+1,8192)])
    k,q,D=front(x)
    result={}
    target,tol=reference(x)
    for mode in ('biased','exact','freeze9','freeze10','freeze11','freeze12','freeze13','freeze14'):
        tr={}
        y,bad=online(q,D,k,mode,tr)
        state=tr['input']+tr['state']
        r=trace_rank(x,state,rest=REST1)
        sr=trace_rank(x,state+tr['sources'],rest=REST1)
        ps=[Basis(len(x)).update(a) for a in tr['alive']]
        slack=tol-np.abs((fullphase(y,k,x)-target).view(np.int64))
        result[mode]=dict(state=r,streaming_sources=sr,live_whole_addend=ps,overflows=int(bad.sum()),
            failures=int((slack<0).sum()),margin=int(slack.min()),sample=len(x),worst=int(x[slack.argmin()]))
        print(mode,r['peak'],r['trace'],sr['trace'],max(ps),round(sr['min_score_control_fee']),int(bad.sum()),int((slack<0).sum()),int(slack.min()))
    (HERE/'online_screen.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    ranks()

