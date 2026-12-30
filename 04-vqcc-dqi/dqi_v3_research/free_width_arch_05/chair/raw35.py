# SPDX-License-Identifier: Apache-2.0
"""Start H at the raw moment vector. Full [0,35] reversible word experiment.
At a cut only the current two rows and the in-place residual are used."""
from local5 import *
from hwalk import leaf5,join5
def plan(i=0,b=35):
    if i+1==b:return []
    k=b-2 if i==0 else i+1
    return plan(i,k)+[(i,k,b)]+plan(k,b)
schedule=plan()
def run(src):
    hist=collections.Counter();hs=Hs('input','final_DQ_sha','retained_scale','gauge_normal')
    for pos,s in pieces(src,8192):
        z=np.vstack((homogeneous(s.shape[1]),s))
        lev=np.zeros(s.shape[1],np.int32)
        for i,k,b in schedule:
            leaf5(z,lev,k,False,hist)
            join5(z,lev,i,k,b,False,hist)
        leaf5(z,lev,35,False,hist)
        final=ag.unscale(z);degree=degree_code(final[1:]);eq(lev,degree)
        z=ag.unscale(final,True)
        leaf5(z,degree,35,True,hist)
        for i,k,b in reversed(schedule):
            join5(z,degree,i,k,b,True,hist)
            leaf5(z,degree,k,True,hist)
        assert not degree.any() and (z[0]==1).all()
        eq(z[1:],s)
        for h,x in zip(hs.values(),(z[1:],final[1:],final[:1],final)):
            h.update(canonical_bytes(x))
        if not pos:print('VERIFIED first batch',len(src),hist['actions'],flush=True)
    return dict(rows=len(src),stats=dict(hist),**hexes(hs),forward_errors=0,reverse_errors=0)
def main():
    src=source();old=rec4('shape')['VERIFIED']['cohorts'];tests={}
    assert [k for i,k,b in schedule]==list(range(1,35))
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',src[:102400])]:
        if '--fast' in sys.argv and name=='weighted':x=x[99000:99400]
        r=run(x)
        if '--fast' in sys.argv and name=='weighted':return
        for k in ('rows','final_DQ_sha'):
            assert r[k]==old[name][k],(name,k,r[k],old[name][k])
        tests[name]=r;print('VERIFIED',name,len(x),r['final_DQ_sha'],flush=True)
    done5('raw35',dict(cohorts=tests,schedule=schedule,scope='Word algorithm from 70 raw moments and a fixed one, all 35 levels. Inverse reconstructs all input words from only the output.'),
       dict(missing=['workspace for continuant and projection','branch selection','conversion of final cofactor if needed'],complete_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
