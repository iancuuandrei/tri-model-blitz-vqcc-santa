# SPDX-License-Identifier: Apache-2.0
"""Conditional one-body feasibility at six bits, with a deeper lock schedule."""
from one88 import *
def main():
    report={}
    for c in [42,37]:
        h=np.load('hprime_submission_base_11_127_'+str(c)+'.npy')
        prev=read('subspace.json')['eigen'][str(c)]['candidates']
        best=min(prev,key=lambda r:r['polished'])
        r0=read(f'six_refine_{c}.json')
        t=np.load(best['archive'])['t']
        one=One(h,t,6);results=[]
        for j,(waves,inner,conf) in enumerate([(82,54,.20),(110,55,.31),(76,60,.13)]):
            if min(a['polished'] for a in r0)<19.99:break
            q,hist=one.shl(waves,inner,conf)
            q,seq=one.polish(q,20,seed=787+j)
            q=q.astype('u1')
            v=dm.h1_thc_reconstruction_error(decode(q,t,6),h,np.zeros_like(h),0.,113,np.zeros((1,1)),np.zeros((1,1,N,N)))*1e3
            f=f'deep6_{c}_{j}.npz'
            np.savez(f,q=q,t=t)
            assert abs(v-seq[-1])<1e-8
            results.append(dict(c=c,waves=waves,inner=inner,confidence=conf,shl=seq[0],polished=v,archive=f,sha=sha(f),trace=seq))
            print('deep',c,j,v,flush=True)
            report[str(c)]=results
            dump('deep6.json',report)
            if v<19.99:break
        report[str(c)]=results
        dump('deep6.json',report)
if __name__=='__main__':main()
