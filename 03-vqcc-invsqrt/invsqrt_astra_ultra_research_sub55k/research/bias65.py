# SPDX-License-Identifier: Apache-2.0
"""Per-folded-word lower-carry tolerances for #65 and the shared lift."""
from common import *
from collections import Counter
import itertools
from time_span import Lin
def grid():
    f=BASE/'scratch/bias65.bin'
    dt=np.dtype([('raw','i8'),('at','i4'),('miss','i4'),('opt','i8'),('at2','i4'),('miss2','i4'),('invalid','i4'),('unused','i4')])
    s=np.fromfile(f,dtype=dt,count=4096*13).reshape(4096,13)
    counts=np.fromfile(f,offset=s.nbytes,dtype='<i4')
    assert counts.shape==(4096,) and counts.sum()==N
    assert s['raw'][:,6].min()==61689477
    return s,counts
def forms():
    t=np.arange(-2048,2048,dtype=I)
    Z=[None]+[(t>>(12-i))&1 for i in range(1,13)]
    def maj(a,b,c):return a^((a^b)&(a^c))
    u=Z[9]^Z[4];v=Z[8]^Z[5];w=Z[10]^Z[3]
    x=Z[7]^Z[6];y=Z[11]^Z[2];z=Z[12]^Z[1]
    a=maj(1^u,1^v,1^w);b=maj(1^x,1^y,z)
    c=maj(1^u^v^w,x^y^z,Z[1])
    d=1^((u^v^w^x^y^Z[12])&(1^Z[2]^Z[3]^Z[1]))
    return np.column_stack([d,a,b,c])
def affcol(mask):return (np.bitwise_count((np.arange(-2048,2048,dtype=I)&4095)&mask).astype(I)^(mask>>12))&1
def survey():
    data,count=grid();current=forms()
    trial={}
    for s in ('raw','opt'):
        a=data[s]
        for goal in [0,35000000,45000000,50000000,60000000]:
            b=a>=goal;assert np.all(b[:,6])
            neg=~b[:,5];pos=~b[:,7];both=neg&pos
            one=[]
            for j in range(4):
                J=(neg&(current[:,j]!=0))|(pos&(current[:,j]==0))
                T=np.flatnonzero(J)
                L=Lin(len(T),True)
                for i in range(13):L.add(sum(1<<j for j,t in enumerate(T)if affcol_(t)>>i&1),i)
                ans=L.answer(sum(1<<k for k,t in enumerate(T)if current[t,j]))
                one.append(dict(forced=len(T),r=len(L.b),linear=ans))
            print(s,goal,'both',both.sum(),'neg',neg.sum(),'pos',pos.sum(),[(q['forced'],q['linear'])for q in one],flush=True)
            trial[s+str(goal)]=dict(group_count=int((count>0).sum()),both=int(both.sum()),neg=int(neg.sum()),pos=int(pos.sum()),one=one)
    write('bias65',dict(rows=N,pairs=N*13,sha=sha(BASE/'scratch/bias65.bin'),trial=trial))
def affcol_(t):return (int(t)-2048)&4095|4096
if __name__=='__main__':survey()
