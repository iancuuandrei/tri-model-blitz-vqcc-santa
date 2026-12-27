# SPDX-License-Identifier: Apache-2.0
"""Single non-restoring division, with explicit rounding of the trailing divisors."""
from pade import *
@lru_cache(None)
def tables(p,F,g,u=0,mode='minimax',adjust=True):
    # Round D0 to H / 2^u (None means integer). Match at midpoint with bias
    # compensating the largest signed residual of the curvature perturbation.
    w=22-p
    t=[]
    for j,(l,r,b) in enumerate(cuts(p)):
        a,bet,s=mobius(l,r,b,mode);m=D(l+r)/2
        step=1<<(w-u) if u is not None else 1
        d=rnd((s+l)/step)*step
        nd=D(d)-l
        v=a+bet/(m+s)
        bp=bet*((m+nd)/(m+s))**2
        ap=v-bp/(m+nd)
        if adjust:
            err=[ap+bp/(h+nd)-a-bet/(h+s) for h in (l,r)]
            ap-=(err[0]+err[1])/4
        A=rnd((1<<F)*ap+D('0.5'))
        B=rnd(((1<<F)*(ap+bp/(m+nd))-A+D('0.5'))*(m+nd)/(1<<g))
        t.append((A,B,d))
    return np.array(t,I)
def div_core(B,Dv,F,g,check=False):
    """Amplitude codes q_i=[remainder>=0] at each step, fixed sign for first row."""
    v=B.copy()
    # all exact rows above the first rounded one can be collapsed
    # v_start = B - (2*floor(B/(2*D))+1)*D at bit g, even if B < D.
    h=v//(2*Dv)
    v-=(2*h+1)*Dv
    q=2*h+(v>=0)
    if check:
        assert np.all((q>=0)&(q<(1<<(F-g))))
    for j in range(1,g+1):
        m=(Dv+(1<<(j-1)))>>j
        v+=np.where(v<0,m,-m)
        if check:
            w=24-j
            assert np.all((v>=-(1<<(w-1)))&(v<(1<<(w-1))))
        q=2*q+(v>=0)
    return q
def word(t,key,F,g,check=False):
    j,r,k=key
    Dv=t[j,2]+r
    if check:assert np.all((Dv>=1<<21)&(Dv<1<<23))
    Y=t[j,0]+div_core(t[j,1],Dv,F,g,check)
    return Y
def emit_phase(tab,x,p,F,g,check=False):
    data=address(x,p)
    y=word(tab,data,F,g,check)
    if check:assert y.min()>=0 and y.max()<(1<<(F+1))
    return (y<<(54-F+data[2])).view(U)
def screen():
    # Exhaustive scan even for the short-word attempts.
    rows=[]
    for p,u,mode in ((6,0,'minimax'),(6,2,'minimax'),(6,4,'minimax'),(7,0,'minimax'),(7,1,'minimax'),(7,2,'minimax'),(8,0,'minimax'),(7,2,'pade'),(8,0,'pade')):
        for F in (25,26):
            for g in (16,18,19,20):
                rows.append((p,F,g,u,mode,tables(p,F,g,u,mode),Check()))
    for x in chunks(65536):
        y=ref(x)
        keys={p:address(x,p) for p in (6,7,8)}
        for p,F,g,u,mode,tab,t in rows:
            key=keys[p]
            theta=(word(tab,key,F,g)<<(54-F+key[2])).view(U)
            t.update(x,theta,y)
    out={}
    for p,F,g,u,mode,tab,t in rows:
        k=f'{mode}-{1<<p}-F{F}-g{g}-u{u}'
        out[k]=dict(**t.result(F+7,1),table_sha256=digest(tab.tobytes()),max_coeff_bits=[int(m).bit_length() for m in tab.max(axis=0)])
        if not t.bad or g==16:print(k,t.bad,t.m,round(t.ratio,6),price(t.m,F+7,1))
    write('taper_grid',dict(grid=out))
if __name__=='__main__':screen()
