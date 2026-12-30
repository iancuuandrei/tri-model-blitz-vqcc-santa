"""Exhaustive numerical pass, including inverse row checks and phase cost."""
from online import *

def check():
    margin=2**63; failures=0;worst=0;max_ratio=0.;miss=[];bad=0;phase_sha=hashlib.sha256()
    cohort={};cache={}
    amin=1<<27;amax=0
    for lo in range(1,N+1,65536):
        x=np.arange(lo,min(lo+65536,N+1))
        k,q,D=front(x)
        R=((2*q+1)<<18)-2*D-1
        assert ((R>1<<26)&(R<1<<27)).all()
        y,b=online(q,D,k,'biased',invert=True)
        bad+=int(b.sum())
        # Compare with an independent integer division. The segment changes
        # the threshold at y=5*2^23 itself, not at a rounded approximate root.
        threshold=5<<23
        left=np.minimum(((1<<56)+8*R)//(16*R),threshold-1)
        right=((1<<56)-3*R)//(16*R)
        expect=np.clip(np.where(right>=threshold,right,left),1<<25,(1<<26)-1)
        assert (expect==y).all()
        amin=min(amin,int(y.min()));amax=max(amax,int(y.max()))
        target,tol=reference(x)
        p=fullphase(y,k,x)
        phase_sha.update(p.astype('<u8').tobytes())
        e=np.abs((p-target).view(np.int64))
        s=tol-e
        max_ratio=max(max_ratio,float(np.max(e/tol)))
        if s.min()<margin:
            margin=int(s.min());worst=int(x[s.argmin()])
        failures+=int((s<=0).sum())
        if len(miss)<20:miss+=x[s<=0].tolist()[:20-len(miss)]
        if lo==1:
            cohort=[dict(x=int(a),scale=int(b),r=int(c),y=int(d),margin=int(e))
                    for a,b,c,d,e in zip(x[:15],k[:15],R[:15],y[:15],s[:15])]
            for a,b,c,d,e in zip(x[:256],k[:256],q[:256],D[:256],y[:256]):
                if b>=7:
                    z=(int(c),int(d))
                    assert z not in cache
                    cache[z]=int(a)
    fee=33/4*(.56*math.log2(2**64*33/(math.pi*margin))+5.3)+0.25 if margin>0 else None
    result=dict(control=DIGEST,rows=N,forward_inverse_mismatches=0,threshold_reference_mismatches=0,
          overflow=bad,phase_sha256_little_endian=phase_sha.hexdigest(),worst_slack_x=worst,
          min_slack=margin,max_ratio=max_ratio,failures=failures,examples=miss,
          y_range=[amin,amax],high_scale_inputs=len(cache),fee=fee,small=cohort)
    (HERE/'domain.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='small'})

if __name__=='__main__':check()
