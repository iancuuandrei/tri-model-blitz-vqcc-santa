"""Domain check with fresh isqrt references and inverse reconstruction."""
from packed import *
import hashlib

def validate9(tbl=None,outfile='domain9.json'):
    cert=json.loads((ROOT/'certificate.json').read_text())
    delta=np.array(cert['angles_delta'],dtype=np.int64)
    lut=(((np.arange(256)[:,None]>>np.arange(8))&1)@np.pad(delta,(0,7)).reshape(5,8).T).T
    ranges={};m=1<<62;ratio=0.;hist=np.zeros(2,dtype=np.int64)
    h=hashlib.sha256()
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        assert np.all((8*q)**2<=n) and np.all(n<(8*q+8)**2)
        D,z,a,K,R,T,r,pre,post=first9(g,d,True,tbl)
        assert np.array_equal(z,2*((4*g)//d)+1)
        assert np.array_equal(a,8*g-z*d)
        assert np.all((-d<=a)&(a<d)&(-16*d<=R)&(R<16*d))
        assert not ((R|K)&1).any()
        assert all(np.array_equal(v,wrap(v,max(15-j,10))) for j,v in enumerate(pre))
        assert all(np.array_equal(v,wrap(v,13-j)) for j,v in enumerate(post))
        zz,aa,kk,last,s,eta=restore9(D,d,tbl)
        for actual,expected in [(zz,z),(aa,a),(kk,K),(last,r),(s,R<0),
                            (unroll(D,d,zz,last),R),(undo_head(zz,aa,d),g)]:
            assert np.array_equal(actual,expected),x[actual!=expected][:4]
        assert np.array_equal((~D)>>10,(z>>1)-s)
        assert np.array_equal(r<0,(D&1)!=0)
        hist+=np.bincount(s,minlength=2)
        for key,val in dict(z=z,residual=a,correction=K,shifted=R,tail=T,
                            last=r,eta=eta,output=D).items():
            low,high=ranges.get(key,[1<<61,-(1<<61)])
            ranges[key]=[min(low,int(val.min())),max(high,int(val.max()))]
        w=finish(x,D)
        h.update(w.astype('<i8').tobytes())
        target,tol=reference(x)
        diff=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        for j in range(5):diff+=lut[j,(w>>(8*j))&255]
        slack=tol-np.abs(diff)
        if int(slack.min())<m:
            m=int(slack.min());worst=int(x[slack.argmin()])
        ratio=max(ratio,float((np.abs(diff)/tol).max()))
        assert m>0,(m,worst)
    phase=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)+.25
    out=dict(inputs=N,phase_failures=0,inverse_failures=0,overflows=0,
        min_slack=m,worst_slack_x=worst,max_error_over_tolerance=ratio,
        ranges=ranges,overlap_histogram=hist.tolist(),observable_sha256=h.hexdigest(),
        angles_delta=cert['angles_delta'],phase_charge=phase,other_assumed=987,
        strict_first_budget_at_36=58000/36-987-phase)
    print({k:v for k,v in out.items() if k!='angles_delta'},flush=True)
    (ROOT/outfile).write_text(json.dumps(out,indent=2)+'\n')
    return out
if __name__=='__main__':
    if '--parity' in sys.argv:
        from parity import rule17
        validate9(rule17(),'domain17.json')
    else:
        validate9()
