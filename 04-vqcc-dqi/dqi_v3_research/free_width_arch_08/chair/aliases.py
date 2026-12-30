# SPDX-License-Identifier: Apache-2.0
"""Stress the degree code on colliding valid inputs and every degree/scale."""
from local8 import *
from path35 import advance,transfer
from align import store_row,read_row
from routed import order
def examples():
    audit=read(HERE8/'max_audit'/'receipt.json')['VERIFIED']['noninjective_if_degree_dropped']
    u=blank(70,2)
    for i,rec in enumerate(audit['two_valid_inputs']):
        x=np.array(rec['positions'],np.int32)
        y=np.array(rec['labels'],np.int32)
        assert len(set(x))==27 and x.all() and y.all()
        for j in range(70):
            y=mul(y,x)
            u[j,i]=np.bitwise_xor.reduce(y)
        assert np.flatnonzero(u[:,i]).tolist()==rec['impulses']
    return u
def collisions(raw):
    z=np.vstack((homogeneous(2),raw));lev=np.zeros(2,np.int32)
    stats=collections.Counter();records=[]
    advance(z,lev,0,9,False,stats)
    for k in range(9,20,2):
        before=z.T.copy()
        flag=np.zeros(2,bool)
        w=store_row(before,lev,flag,k,order(k),order(k))
        y,m=read_row(w,flag,k,order(k),order(k),k)
        eq(y,before);eq(lev,m)
        diff=np.flatnonzero(w[0]!=w[1])
        assert len(diff)
        if k<=17:
            eq(before[0],before[1]);assert lev.tolist()==[0,9]
        else:
            assert lev.tolist()==[18,9]
        records.append(dict(k=k,degree=lev.tolist(),old_equal=np.array_equal(before[0],before[1]),
          different_slots=diff.tolist(),encoded_sha=sha(w)))
        if k<19:
            transfer(z,lev,k,False,stats)
            advance(z,lev,k,k+2,False,stats)
    for k in range(17,8,-2):
        advance(z,lev,k,k+2,True,stats)
        transfer(z,lev,k,True,stats)
    advance(z,lev,0,9,True,stats)
    assert not lev.any()
    eq(z[1:],raw)
    return records
def stress():
    # Deliberately include arbitrary payloads, high zeros and nonzero
    # waiting words. They need not be reachable by the decoder.
    rng=np.random.default_rng(763381)
    seq=np.arange(4095,dtype=np.int32)
    tags=collections.Counter()
    for k in range(9,36):
        for m0 in range(0,k+1,3):
            degree=np.arange(m0,min(k+1,m0+3))
            lev=np.repeat(degree,len(seq))
            raw=rng.integers(0,4096,size=(len(lev),71),dtype=np.uint16)
            raw[:,0]=np.tile(seq+1,len(degree))
            for m in degree:
                sel=(lev==m)
                raw[sel,1+2*m:1+k+m]=0
                if m:raw[sel,2*m-1]=0
            c=np.zeros(len(lev),bool)
            perm=order(k)
            w=store_row(raw,lev,c,k,perm,perm)
            z,b=read_row(w,c,k,perm,perm,k)
            eq(raw,z);eq(b,lev)
            tags['degree_scale_pairs']+=len(lev)
            tags['cut_degree_pairs']+=len(degree)
    return dict(tags)
def main():
    check7()
    pair=examples()
    x=collisions(pair)
    tests=stress()
    assert tests['cut_degree_pairs']==sum(k+1 for k in range(9,36))
    done8('aliases',dict(valid_witnesses=x,stress=tests,failed=0,
       scope='Word layout only. Every k from 9 to 35, every m from 0 to k, every nonzero A_0.'),
       dict(build=False,net_saving=None,alignment_T=None,alignment_Q=None,HMR=None,new_score=None))
if __name__=='__main__':main()
