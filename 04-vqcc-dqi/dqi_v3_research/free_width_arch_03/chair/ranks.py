# SPDX-License-Identifier: Apache-2.0
"""Conditional space lower bounds on valid active states. Record the full
witness hash and rank in different readout conventions on the same samples."""
from common import *
from window import affine
from cyclic import PLAN,Cyclic,transform,twiddles
from strips import matrix,unpack,group_head,encode
from physical import first_block
def rank3(X):
    a=X.T.astype('<u2')
    return dict(words=a.shape[1],rows=len(a),rank=affine(a),sha=sha(a))
def report(src):
    policy=Cyclic();n=2048
    s=src[98000:102400].T.astype(np.int32)
    z=blank(70,s.shape[1]);valid=np.zeros(s.shape[1],bool)
    for ids,_,d,_,q,e in packets(s):
        if len(q)==18:z[:,ids]=join(d,q,e);valid[ids]=True
    data=z[:,valid];idx=np.flatnonzero(valid);levels=18
    table=[]
    for bound in PLAN:
        t=bound-levels;k=policy.skip(levels,t);cut=levels-k
        d,q,e=unpack(data,levels)
        x,m=group_head(d[:cut+1],q[:cut],e[:2*t])
        sel=np.flatnonzero(m==cut+t)[:n];assert len(sel)==n,(bound,len(m),len(sel))
        a,b,_=unpack(x[:,sel],cut+t)
        M=matrix(a,b,t)
        p,q1,r,s1=M
        controls=np.vstack((p[1:],q1[1:],r[1:],s1[2:]))
        w=np.vstack((a[1:],b,d[cut+1:,sel],q[cut:,sel],e[2*t:,sel]))
        assert len(w)==70
        eq(b[0],r[1])
        values=[mul(transform(y,k),twiddles(k,True)[:,t,None]) for y in M]
        def joint(items):return rank3(np.vstack((w,*items)))
        which=sorted(set([0,1,k-1]))
        column={str(i):joint([y[i] for y in values]) for i in which}
        table.append(dict(m=levels,t=t,k=k,d=cut,positions=sha(idx[sel]),data=rank3(w),
            controls=rank3(controls),joint=joint([controls]),
            omit_known=joint([p[1:],q1[1:],r[2:],s1[2:]]),
            one_point=column,two_points=joint([y[:2] for y in values])))
        z,actual=encode(d,q,e,bound,collections.Counter(),policy)
        full=actual==bound
        data=z[:,full];idx=idx[full];levels=bound
    return table
def main():
    src=source()
    table=report(src)
    print('VERIFIED ranks',[(r['m'],r['k'],r['data']['rank'],r['controls']['rank'],r['joint']['rank'],
        r['omit_known']['rank'],[p['rank'] for p in r['one_point'].values()],r['two_points']['rank']) for r in table])
    done3('ranks',dict(source_hash=sha(src),scope='Exact binary affine rank on 2048 valid active rows per block. No bound on nonlinear or staggered readout.',table=table),
        dict(peak_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
