"""Injective per-column carry codes. Distinct states must be distinguishable."""
from columns import *
from recurrence import chosen
def vec(bits):
    return int.from_bytes(np.packbits(bits,bitorder='little'),'little')
def insert(piv,x):
    while x:
        i=x.bit_length()-1
        if i not in piv:piv[i]=x;return
        x^=piv[i]
def clear(piv,x):
    while x:
        i=x.bit_length()-1
        if i not in piv:return False
        x^=piv[i]
    return True
def run(with_slope=False):
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,n,q,d,g=inputx(x)
    D,R,C,m,mx=columns(g,d,'binary',True)
    pre=[(k,4),(q&127,7),(np.ones_like(k),1),(g,15)]
    end=pre[:-1]+[(D,19)]
    all0=pre+end+R
    if with_slope:all0.append((m,14))
    base={}
    for v,n in all0:
        for i in range(n):insert(base,vec((v>>i)&1))
    groups=[]
    for i,(v,_) in enumerate(C):
        ids=np.unique(v)
        if len(ids)<2:continue
        onehot=[vec(v==a) for a in ids]
        groups.append((i,onehot))
    def calc(order):
        piv=base.copy();extras=[]
        for i,cols in order:
            # One-hot span for this carry, modulo all earlier spans.
            # Enumerate functions of at most five labels available for free.
            n=len(cols);sig=[0]*n
            words=[0]
            for a in cols[:-1]:words+=[v^a for v in words]
            for j,w in enumerate(words):
                if clear(piv,w):
                    for z in range(n):sig[z]=2*sig[z]+((j>>z)&1)
            largest=max(sig.count(v)for v in sig)
            need=(largest-1).bit_length()
            if need:extras.append((i,n,largest,need))
            for z in cols:insert(piv,z)
        extra=sum(o[-1] for o in extras)
        return dict(base=len(base),extra=extra,with_codes=len(base)+extra,
                full_indicator_rank=len(piv),forward_only=2*len(base)+extra-rank(pre)-rank(end),
                both=2*(len(base)+extra)-rank(pre)-rank(end),witness=extras)
    # Consider skipping internal carries of a group altogether. The bound
    # only includes boundaries between groups of adjacent active columns.
    # A shift removes trivial initial zeros. Align groups after this shift.
    phases=[]
    for j in range(5,-2,-1):
        phases.extend([(i+1)-max(2*j,0) for i in range(max(2*j,0),j+16)])
    assert len(phases)==len(C)
    allbounds=[]
    for width in range(1,9):
        sub=[(i,cols) for i,cols in groups if phases[i]>0 and phases[i]%width==0]
        t=calc(sub)
        t['width']=width
        rr=rank(all0+[C[i] for i,cols in sub])
        t['binary_both']=2*rr-rank(pre)-rank(end)
        t['binary_forward_only']=rr+len(base)-rank(pre)-rank(end)
        t['both_score_floor']=36*(987+chosen['sol']['charge']+t['both'])
        t['forward_only_score_floor']=36*(987+chosen['sol']['charge']+t['forward_only'])
        print(width,t['extra'],t['both'],t['forward_only'],t['binary_both'],t['binary_forward_only'],flush=True)
        allbounds.append(t)
    (HERE/('codes_with_slope.json' if with_slope else 'codes.json')).write_text(json.dumps(allbounds,indent=2)+'\n')
if __name__=='__main__':
    run()
    run(True)
