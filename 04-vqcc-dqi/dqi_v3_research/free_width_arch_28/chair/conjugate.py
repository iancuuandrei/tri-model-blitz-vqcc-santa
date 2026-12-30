# SPDX-License-Identifier: Apache-2.0
"""Change of field coordinates before forming the input tape, then square
root all 71 wiresets after the column synthesis. This keeps the original
S3 padding while separating the column pivot from every padding factor.
"""
from pair_scan import *
import idle28
def family():return A.build_padding_family()
def synth(s,regs):
    s.sq_idle_family=True
    w,stash,_=idle28.synth(s,regs)
    sqrt_words(s,w)
    return w,(w,stash),0
def undo(s,regs,record):
    w,stash=record
    sqrt_words(s,w,True)
    idle28.undo(s,regs,stash)
    del s.sq_idle_family
def rotated(quick,tape):
    assert tape
    x,raw,oracle,sup=witness(quick)
    n=len(x)-1337
    raw=raw[:n].copy();x=x[:n].copy();del oracle
    oracle=reference(quick)
    assert n==oracle[2] and oracle[3]==sup
    sqraw=A.sq(raw.astype(np.int32)).astype(np.uint16)
    a=make_A(A.sq(x.astype(np.int32)).astype(np.uint16),sqraw)
    del x
    t=np.empty((n,70),np.uint16)
    bad=[]
    for start in range(0,n,2048):
        ix=slice(start,start+2048)
        u,ok=placed.extraction(sqraw[ix].T[::-1].astype(np.int32))
        if not ok.all():bad.extend((start+np.flatnonzero(~ok)).tolist())
        t[ix]=u.T
        if ok.all():
            d,p=placed.synth_word(u)
            w=a[ix].T.astype(np.int32)
            lam=mul(d[35],I[w[35]])
            assert lam.all()
            eq(np.vstack((d,p)),mul(w,lam))
            a[ix]=A.SQRT[np.vstack((d,p))].T
    assert not bad,(len(bad),bad[:8])
    print('VERIFIED fixed Frobenius tape',n,sha(t),sha(a),flush=True)
    return t,a,raw,oracle,dict(numerator='A2464',domain='all weighted reversed moments with fixed coefficient Frobenius',non_simple_on_cohort=0)
def gains():
    r=int(A.SQRT[2048]);assert r==2464
    assert r not in {a for h in family() for a in h['quads']}
    z=np.arange(4096,dtype=np.int32);q=A.sq(z)^z^r;assert q.all()
    v=factors()[0].copy()
    for _ in range(35):v=mul(v,I[q])
    return v
class Column:
    synth=staticmethod(synth)
    undo=staticmethod(undo)
    family=staticmethod(family)
def run():
    quick='--fast' in sys.argv
    syn=idle28.idle_tests(quick,True)
    value=integrated(quick,True,876,folded=Column,make_input=rotated,gain=gains())
    assert value['total_T']==207559
    finish('conjugate',dict(physical=value,synthetic=syn),scope='Supplied Frobenius-transformed tape, fixed q=2464 after synthesis. No gate credit for computing the tape or correcting singular inputs.')
if __name__=='__main__':run()
