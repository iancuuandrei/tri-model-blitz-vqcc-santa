# SPDX-License-Identifier: Apache-2.0
"""Tests of low-resolution square proposals. Do not equate omission with a zero Taylor term."""
from sieve import *
from dual import witness
def trial(ch,L,H,label):
    ch.prepare(H,L,mode=4)
    bad=int(np.count_nonzero((ch.u<-(1<<(26-ch.m)))|(ch.u>=1<<(26-ch.m))))
    result=dict(name=label,spec=ch.spec,code=ch.codes,W=24,mode=4,N=N,L=L,values=H.tolist(),U_wrap=bad,Y_wrap=ch.bady)
    if not bad and not ch.bady:
        r,ix=ch.fit(33,free=True)
        result['screen']=quick(r)
        if r['upper']<0:
            X=((ch.mask[ix,None]>>np.arange(33))&1).astype(np.int8)
            X=np.column_stack([X,np.ones(len(X),np.int8)])
            proof=witness(X.T,ch.err[ix],ch.tol[ix],None,np.arange(len(ix)))
            for row in proof['terms']:row[0]=int(ix[row[0]-1]+1)
            assert proof['upper_floor']<0
            result['negative_upper']=proof
    print(label,bad,ch.bady,result.get('screen'),flush=True)
    return result
def run():
    report=[]
    for m in (9,10):
        for cr in [0,1]:
            ch=Chart(m,cr,6,3,4)
            ch.code([0,0,0,0]);b=27-m
            if m==9:
                for p in (4,5):
                    L=b-p;t=np.arange(-(1<<(p-1)),1<<(p-1))
                    a=(t+.5)*(2.**L)
                    H=np.rint((1 if cr else 1.5)*a*a/(1<<27)+1).astype(int)
                    report.append(trial(ch,L,H,f'm{m} {cr=} {p-1} magnitude bits plus sign'))
            else:
                report.append(trial(ch,b-1,np.zeros(2,dtype=int),f'm{m} {cr=} no correction'))
                p=10;L=b-p;t=np.arange(-(1<<(p-1)),1<<(p-1))
                peak=32 if cr else 48
                H=np.where((t+.5)**2>2**(2*p-3),3*peak//4+1,peak//4+1)
                report.append(trial(ch,L,H,f'm{m} {cr=} two square levels'))
            del ch
            Path('analysis/small_ho.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':run()
