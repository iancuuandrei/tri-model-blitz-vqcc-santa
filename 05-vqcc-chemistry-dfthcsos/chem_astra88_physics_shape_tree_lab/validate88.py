# SPDX-License-Identifier: Apache-2.0
"""Pair a six-bit one-body witness with the exact seven-bit control
directions in the vector evaluator. Also test a uniformly six-bit table."""
from one88 import *
from atlas88 import resources
def main():
    report={}
    for c in (42,37):
        frozen,q0,w,o=from_archive(base(c))
        ref=reference()
        A=read('subspace.json')['eigen'][str(c)]['candidates']+read(f'six_refine_{c}.json')+read('deep6.json')[str(c)]
        best=min(A,key=lambda x:x['polished'])
        a=np.load(best['archive']);t=a['t'];q=a['q']
        x=decode(q,t,6)
        u=decode(q0[N:],frozen)
        m=dm.evaluate_dfthc_vectors(np.vstack([x,u]),w,o,S,beta,ref,energy_upper=rr.UPPER_ENERGY)
        assert abs(1000*m['error_1']-best['polished'])<1e-7
        qm=np.vstack([q,words(u,t,6)]).astype('u1')
        full=metric(t,qm,w,o,6,ref)
        ok,root=check(t);assert ok
        qx=chart0(qm,t,6);d=decode(qx,t,6)
        err=max(float(np.max(abs(decode(qx^((32*((i>>(np.arange(75)%5))&1)).astype('u1')),t,6)-(-1)**((i&root).bit_count())*d))) for i in range(32))
        assert err<1e-14
        z=dict(archive=best['archive'],sha=sha(best['archive']),input=sha(base(c)),mixed_vector_metrics=m,uniform_sixbit_metrics=full,q6_sign_delta=err,resources={})
        for j in [5,6]:
            qu,a,b,g,_=resources(11,127,c,6,j)
            z['resources'][j]=dict(J=j,Q=qu,batches=(74+j)//j,T_givens=g,T_nl=a+b+g)
        report[str(c)]=z
        print(c,best['archive'],m,full,flush=True)
        dump('one6_validation.json',report)
if __name__=='__main__':main()
