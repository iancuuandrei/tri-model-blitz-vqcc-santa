# SPDX-License-Identifier: Apache-2.0
"""Single continuous algebraic run S -> rows -> D,K -> rows -> S.
No initial moment array or trajectory value is supplied to the inverse."""
from local6 import *
sys.path.insert(0,str(HERE6/'chair'))
from path35 import advance,transfer,CUTS6
from involution import emit,recover,end
import trace_plan
def mask_test():
    # A reduced coefficient array K gives the archived value at an active
    # zero x after multiplication by U(x) P(x)^2. For each mask basis element
    # form the exact transpose independently with the archived scalar routine.
    pts=np.array(end.SCAN,np.int32);assert len(pts)==len(set(pts))==4026
    factor=prod(end.U,end.P2)
    c=np.zeros_like(pts)
    for v in factor[::-1]:c=mul(c,pts)^v
    assert c.all()
    columns=mul(1<<np.arange(12)[:,None],c)
    transpose=np.zeros((12,len(pts)),np.uint16)
    for j in range(len(pts)):
        for b in range(12):
            u=trace_plan.mul(int(c[j]),1<<b)
            for i in trace_plan.bits(u):transpose[i,j]|=1<<b
    for i in range(12):
        eq((columns>>i)&1,(transpose[i]>>np.arange(12)[:,None])&1)
    return dict(points=len(pts),basis_pairs=144*len(pts),transpose_sha=sha(transpose),
        nonzero_factors=pop(c),failed=0)
def roundtrip(s):
    z=np.vstack((homogeneous(s.shape[1]),s))
    level=np.zeros(z.shape[1],np.int32)
    stats=collections.Counter()
    advance(z,level,0,7,False,stats)
    for k in CUTS6:
        transfer(z,level,k,False,stats)
        advance(z,level,k,k+2,False,stats)
    final=emit(z)
    # This cut passes only (D,K). No degree, supplied bit, scale or event tape.
    y=recover(final)
    deg=degree_code(y[1:])
    eq(y,z);eq(deg,level)
    for k in reversed(CUTS6):
        advance(y,deg,k,k+2,True,stats)
        transfer(y,deg,k,True,stats)
    advance(y,deg,0,7,True,stats)
    eq(y[1:],s);assert not deg.any() and (y[0]==1).all()
    return final,y[1:],stats
def main():
    masks=mask_test()
    expected=rec6('involution')['VERIFIED']
    quick='--fast' in sys.argv
    out={}
    for name in ('historical','directed','weighted'):
        h=Hs('D_K','raw_S');totals=collections.Counter()
        src=data6()[COHORTS[name]]
        if quick and name=='weighted':src=src[-256:]
        carrier=hashlib.sha256()
        for pos,x in pieces(src,4096):
            dk,s,stats=roundtrip(x[:70])
            totals.update(stats)
            h['D_K'].update(canonical_bytes(dk))
            h['raw_S'].update(canonical_bytes(s))
            D=mul(dk[:36],I[dk[35]])
            pk=stress.divide(prod(end.P2,dk[36:]),D)[1]
            carrier.update(canonical_bytes(pk))
        hashes=hexes(h)
        if not quick or name!='weighted':
            a=expected['cohorts'][name]['hashes']
            assert hashes['D_K']==a['D_K'] and carrier.hexdigest()==a['carrier_without_U']
            ref=rec5('raw35')['VERIFIED']['cohorts'][name]
            assert hashes['raw_S']==ref['input']
        out[name]=dict(rows=len(src),stats=dict(totals),hashes=hashes,pk_sha=carrier.hexdigest(),failed=0)
        print('VERIFIED continuous',name,len(src),hashes['D_K'],flush=True)
    done6('chain',dict(cohorts=out,masks=masks,scope='Continuous forward and inverse on words. Static transpose identity for all Chien mask basis pairs. No physical coherent route, global HMR or qubit count.'),
      dict(build=False,net_saving=None,new_score=None,Q=None,gate_T=None,HMR=None))
if __name__=='__main__':main()
