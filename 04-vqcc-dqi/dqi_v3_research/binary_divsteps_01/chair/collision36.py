# SPDX-License-Identifier: Apache-2.0
"""Counterexamples to inferring the swap from a pair, carry, and an
arbitrary selection of all but one of the not-yet-consumed entire groups."""
from forced36 import M,v,ex,read,sha,Path,save,sys
import numpy as np
from transpose36 import P
import random,itertools
def interface(err):
    S=M.syndromes(err)
    _,Y,g,f=v.data8(S)
    groups=[list(Y[0][0])]+[list(itertools.chain(*Y[a])) for a in range(1,17)]+[list(g+f)]
    assert sum(map(len,groups))==70
    return S,Y,groups
def solve(A,y):
    # This square system represents two disjoint supports simultaneously.
    z=np.column_stack((A,y)).astype(np.int32)
    assert z.shape==(70,71)
    for k in range(70):
        idx=np.flatnonzero(z[k:,k])
        assert len(idx),(k,'dependent rows')
        j=k+int(idx[0])
        z[[j,k]]=z[[k,j]]
        row=P.mul(z[k],P.INV[z[k,k]])
        z^=P.mul(z[:,k:k+1],row)
        z[k]=row
    assert np.array_equal(z[:,:70],np.eye(70,dtype=np.int32))
    return z[:,-1]
def full_collision(pts,basis,t,gamma):
    # First fix a unique difference with all the other raw words zero.
    rhs=np.zeros(70,np.int32);rhs[2]=gamma
    weights=solve(basis,rhs)
    assert np.all(weights)
    # Choose one side by linear equations on 48 output bits. The two
    # sides must contain 35 coordinates each. Uniform assignments of
    # the unconstrained bits concentrate around that central weight.
    cols=P.mul(basis[:4],weights)
    def bits(v):return sum(int(u)<<(12*j) for j,u in enumerate(v))
    dct={};null=[]
    def reduce_column(x,z):
        while x:
            k=x.bit_length()-1
            if k not in dct:break
            u,v=dct[k];x^=u;z^=v
        return x,z
    for i,w in enumerate(cols.T):
        x,z=reduce_column(bits(w),1<<i)
        if x:dct[x.bit_length()-1]=x,z
        else:null.append(z)
    x,part=reduce_column(gamma,0)
    assert x==0
    rng=random.Random(137036)
    for count in range(1,129):
        j=part
        for v in null:
            if rng.getrandbits(1):j^=v
        if j.bit_count()==35:break
    else:raise AssertionError('no balanced partition among the bounded controls')
    rows=[]
    for side in (1,0):
        err={u:int(w) for i,(u,w) in enumerate(zip(pts,weights)) if (j>>i&1)==side}
        assert len(err)==35
        S,Y,groups=interface(err)
        h,fl,_=ex(Y)
        assert fl[1]==(side==0)
        assert Y[0][0]==(gamma,0) and Y[1][0]==((0,0)if side else (gamma,0))
        assert Y[1][1]!=(0,0)
        assert h[0]==(t,0) and h[1]==(0,0) and h[2]!= (0,0)
        # Recompute the physical value and the swapped divisor at node 1.
        y=Y[1][0]
        n=M.kscale(M.kadd((1,0),M.kscale(y,t)),gamma)
        n,d=(y,n) if fl[1] else (n,y)
        assert n==(gamma,0) and d==(0,0)
        rows.append(dict(support=err,moments=S[1:],orientation=fl[1],prefix=h[:3],carry=n,
             shared_derivative=Y[1][1],suffix=groups[2:],next_head=h[3]))
    a,b=rows
    assert a['moments']!=b['moments'] and not (set(a['support'])&set(b['support']))
    for k in ('carry','prefix','shared_derivative','suffix'):assert a[k]==b[k]
    assert a['next_head']!=b['next_head']
    # Directed path check on the two opposite orientations.
    from transpose36 import modified
    from dual36 import batch
    moments=np.array([row['moments'] for row in rows],np.int32).T
    fail,D,N,events,_=modified()(moments,first_test=1)
    assert not any(fail)
    assert not P.verify_congruence_batch(moments,D,N,P.build_76_tables()['U'])
    K,_=batch(D,N); xx=P.EXP[:4095]
    from witness36 import ev,polys
    den=P.mul(P.mul(xx,ev(P.build_76_tables()['U'],xx)),P.SQ[ev(polys[0][:,0],xx)])
    assert den.all()
    for i,row in enumerate(rows):
        value=np.where(ev(D[:,i],xx)==0,P.mul(ev(K[:,i],xx),P.INV[den]),0)
        expected=np.array([row['support'].get(int(x),0)for x in xx])
        assert np.array_equal(expected,value)
    return dict(checked_output_amplitudes=8190,raw_rank=len(dct),free=len(null),attempt=count,examples=rows,
        carry_equal=True,heads_equal=3,suffix_equal=64,minimum_control_bits=1)
def main():
    pts=random.Random(437134).sample(range(1,4096),70)
    basis=np.array([list(itertools.chain(*interface({x:1})[2]))for x in pts],np.int32).T
    t=M.kappa(0)^M.kappa(1);gamma=M.inv(t)
    collision=full_collision(pts,basis,t,gamma)
    print('VERIFIED full',collision['raw_rank'],collision['free'],collision['attempt'],[x['next_head'] for x in collision['examples']])
    cases=[]
    for missing in range(2,18):
        # Common differences for all known future groups (raw observations)
        # and a prescribed difference gamma for the value at the first pair.
        mask=np.ones(70,dtype=bool);mask[4*missing-2:4*missing+2]=False
        L=basis[:4].copy();L[:,35:]=0
        y=np.zeros(70,np.int32);y[2]=gamma;y[66]=gamma
        coeff=solve(np.vstack([basis[mask],L]),y)
        arr=[]
        for i in [0,35]:
            err={x:int(w)for x,w in zip(pts[i:i+35],coeff[i:i+35])if w}
            assert 0<len(err)<=35
            S,Y,groups=interface(err)
            assert Y[0][0]==(gamma,0)
            assert Y[1][0]==((gamma,0)if i else (0,0))
            assert Y[1][1]!=(0,0)
            h,flags,carry=ex(Y)
            assert flags[1]==bool(i)
            assert h[0]==(t,0) and h[1]==(0,0) and h[2]!=(0,0)
            y1=Y[1][0]
            n=M.kscale(M.kadd((1,0),M.kscale(y1,t)),gamma)
            pivot=y1 if flags[1] else n
            assert pivot==(gamma,0)
            arr.append(dict(support=err,moments=S[1:],orientation=flags[1],prefix=h[:3],carry=pivot,
                            tail=groups[2:],next_head=h[3]))
        a,b=arr
        assert a['prefix']==b['prefix'] and a['carry']==b['carry']
        diff=[j+2 for j,(u,w) in enumerate(zip(a['tail'],b['tail'])) if u!=w]
        assert diff==[missing]
        assert a['next_head']!=b['next_head']
        cases.append(dict(omitted=missing,observations_equal=66,first={k:x for k,x in a.items()if k!='tail'},
                          second={k:x for k,x in b.items()if k!='tail'}))
    print('VERIFIED',len(cases),t,gamma,[(len(x['first']['support']),len(x['second']['support'])) for x in cases])
    return dict(all_words=collision,cases=cases,missing_each_of=16,words_observed=66,source=sha(Path(__file__)))
if __name__=='__main__':
    data=main()
    save('collision36',data,scope='Full 70-word output plus carry after the first double node without an orientation register. Also 16 distinct restricted examples. Does not cover different coordinates, carry recoding or an auxiliary qubit.')
