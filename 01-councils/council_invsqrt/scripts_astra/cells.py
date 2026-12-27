"""Local exact arithmetic and reference-prefix checks. No serialization or builds."""
from root3 import *
import psutil
from ledger import mc
base=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc')
def trial_test(kw):
    m=kw['m'];h=9-m;e=kw.get('e',2);f=kw['f'];F=kw['F'];l=h+e+F
    mix='split' in kw
    cnt=0
    for i in range(l):
        p=min(i+1,e+1);j=l-1-i
        t=26-f-j
        for v in range(1<<m):
            if mix and v>=64 and v%2:continue
            d=(1<<(m+1))+2*v+1+int(mix and v>=64)
            z=np.arange(1<<p)
            base=(d-(1<<e))<<(h+13)
            if i<=e:
                raw=2*(base+(((z&~1)+1)<<(j+1)))+((2*(z&1)-1)<<j)
                full=z
            else:
                raw=2*(base+(z<<(h+13)))
                # Head may be rounded separately if its guard has no lower overlap.
                # Lower positions are disjoint, extending at most through h+13.
                assert 2*(l-1-i)+2 < (h+14)+(l-1-i)
                assert np.all(raw% (1<<(h+14))==0)
                full=(z<<(i+1-p))+((1<<(i+1-p))-1)
            raw2=2*(base+(((full&~1)+1)<<(j+1)))+((2*(full&1)-1)<<j)
            calc=(raw+(1<<(t-1)))>>t
            if i>e:
                for bit in [j,j+2]+[l+1-jj for jj in range(e+1,i)]:
                    if bit>=t-1:calc+=1<<max(0,bit-t)
            assert np.all(calc==((raw2+(1<<(t-1)))>>t))
            cnt+=len(z)
    return cnt
def triple_test(w):
    x=np.arange(-(1<<(w-1)),1<<(w-1));y=x&1;a=y.copy();b=np.zeros_like(a)
    for i in range(1,w-1):
        bit=(x>>i)&1
        z=bit^a
        b^=bit&z;bit^=b&z
        a,b=b,bit
        y|=z<<i
    bit=(x>>(w-1))&1
    y|=(bit^a)<<(w-1)
    y|=(b^(bit&a))<<w
    y-=bit<<(w+1)
    assert np.all(y==3*x)
    return len(x)
def prefix():
    sys.path.insert(0,str(base/'sota_strike'/'invsqrt_astra_wave11_62837_sub58k'/'src'))
    from core import Tape,norm_root,root
    out=[]
    for m,Q in [(6,34),(7,35),(7,34)]:
        c=Tape(Q);X=list(range(22));c.tag('NORM')
        norm_root.st_norm(c,X);c.tag('ROOT');root.st_root(c,X,m)
        c.tag('CENTRE');root.st_centre(c,X,m)
        # Discard the champion-specific eighth-turn phase in the proposal.
        out.append(dict(m=m,Q=Q,ledger=c.summary()))
    return out
if __name__=='__main__':
    out=dict(prefix=prefix(),signed_tripler=[triple_test(w) for w in (15,16)],
        trial_heads=[trial_test(json.loads(Path(k+'.json').read_text())['kw']) for k in ('f13','f13mix','narrow7')],
        peak_ws=psutil.Process().memory_info().peak_wset)
    print(out)
    Path('cells.json').write_text(json.dumps(out,indent=2)+'\n')