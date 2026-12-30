# SPDX-License-Identifier: Apache-2.0
"""R30. Fuse the outgoing and incoming diagonal into a single high-tail sweep.
Only three leading coefficients are kept in physical (unscaled) coordinates.
On the other wires the next digit remembers its denominator implicitly.
"""
from source30 import *
import fast30
def group(s,c,vector,extra=None,divide=False):
    items=[]
    def act(x,div):
        h=df.mul_digit(s,c,x,div)
        items.append((x,(h[:12],h[12:]),not div,div))
    for x in vector:act(x,False)
    if extra is not None:act(extra,divide)
    if items:df.pt.narrow(s,c,items,False)

def incoming(s,v,p,i):
    # At high continuation position i-1, borrow the zero at i-3
    # to obtain its effective normalization 1. P is the raw grammar,
    # including the start of every triple, but excluding its high digit.
    previous=v[i-1]
    if i>=3:
        k=s.alloc(1)
        s.x(p[i-2]);s.ccx(p[i-3],p[i-2],k);s.x(p[i-2])
        cswap(s,k,flat(v[i-3]),flat(previous))
        s.cx(k,previous[0][0])
        s.x(p[i-2]);and_pay(s,s.hmr(k),p[i-3],p[i-2]);s.x(p[i-2])
    s.cx(p[i-1],previous[0][0])

def outgoing(s,v,p,i):
    previous=v[i-1]
    s.cx(p[i-1],previous[0][0])
    if i>=3:
        k=s.alloc(1)
        s.x(p[i-2]);s.ccx(p[i-3],p[i-2],k);s.x(p[i-2])
        s.cx(k,previous[0][0]);cswap(s,k,flat(v[i-3]),flat(previous))
        s.x(p[i-2]);and_pay(s,s.hmr(k),p[i-3],p[i-2]);s.x(p[i-2])

def diagonal(s,v,p,i,back):
    # A link ends at i for 1 <= i <= 22. Its displaced part has
    # n-3 digits. Form the rolling product inside the previous word.
    if i>22:return norm_inverse(s,v[i:],back)
    a=v[i]
    if i:incoming(s,v,p,i)
    prev=v[i-1] if i else None
    short=v[i+1:i+3] if i else v[i+1:]
    long=v[i+3:] if i else []
    emit=v[i+1:i+4] if i<22 else v[i+1:]
    N.inv24_inplace(s,a)
    group(s,a,emit if back else short,prev,back)
    if not back and long:group(s,prev,long)
    rt.inverse(s,[flat(x) for x in v[i:]],back)
    if back and long:
        N.inv24_inplace(s,prev)
        group(s,prev,long)
        N.inv24_inplace(s,prev)
    group(s,a,short if back else emit,prev,not back)
    if i:outgoing(s,v,p,i)

def verify():
    fast='--fast' in sys.argv
    raw,jets,t=directed30()
    t=t.reshape(70,-1).T
    if fast:
        # Keep every position of a triple, both high-digit parities, and
        # all exceptional rows, even in the small replay.
        idx=np.r_[np.arange(0,len(raw)-18,17),np.arange(len(raw)-18,len(raw))]
        raw,t=raw[idx],t[idx]
    count=len(raw)
    if not fast:
        z=np.load(S.root(6)/'tmp'/'tape.npy',allow_pickle=False,mmap_mode='r')
        assert z.shape==(103078,141) and z.dtype==np.uint16
        raw=np.vstack([raw,z[:102400,:70]])
        del z
        wanted=np.empty((len(raw),70),np.uint16);wanted[:count]=t
        for j in range(count,len(raw),1024):
            x=raw[j:j+1024]
            w,_,_,_=S.extract(S.sqtab[x[:,::-1].T])
            wanted[j:j+1024]=w.reshape(70,-1).T
        t=wanted
        base=load(TRIAL/'receipts'/'triple30.json')['VERIFIED']['physical']
        assert sha(raw[count:])==base['raw_sha'] and sha(t[count:])==base['reference_tape_sha']
    n=len(raw);s=g.ExactGateSim(pack(raw.T),n,40,840)
    before=s.v.copy();reg=[list(range(i,i+12)) for i in reversed(range(0,840,12))]
    fast30.enter(s)
    f=transform(s,reg,False,diagonal);compare(s,reg,t)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();assert not s.hmr_targets
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    b=transform(s,reg,True,diagonal)
    fast30.leave(s)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    prev=load(TRIAL/'receipts'/'source30.json')['VERIFIED']
    rec.update(input_sha=sha(raw),output_sha=sha(t),structural_and_challenge=count,
               raw_sha=sha(raw[count:]),reference_tape_sha=sha(t[count:]),
               forward=f,backward=b,total_T=s.t_count(),saved_T=prev['total_T']-s.t_count())
    assert f['control']==b['control']==9047 and rec['peak_Q']==880
    print('VERIFIED fused',n,s.peak,f['total_T'],b['total_T'],s.t_count(),rec['saved_T'],s.hmr_checked_lanes,flush=True)
    save30('fusion30',rec,'Raw moments to natural 35-digit stream and back. Three-word unscaled window. Isolated at a clean seam with all HMR paid.')
if __name__=='__main__':verify()
