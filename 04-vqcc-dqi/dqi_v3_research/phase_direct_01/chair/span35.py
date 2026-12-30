# SPDX-License-Identifier: Apache-2.0
"""Exact formal span of the lower Z transfer for any public opening
of one dense mask. Do not equate this with rank on constrained supports."""
from frontier35 import *
def exponent_at(t,target):
    # Coefficient j of d^(2^t-1) has a unique monomial for every choice
    # i_0+2i_1+...+2^(t-1)i_(t-1)=j. Choose one such monomial.
    index=target;ex=[0]*36
    for i in reversed(range(t)):
        p=min(35,index>>i);ex[p]+=1<<i
        index-=p<<i
    assert index==0 and sum(i*a for i,a in enumerate(ex))==target
    return tuple(ex)
def certificate(t,r):
    h=1<<t;b=(L-1)//h+1
    assert h>=128 and 35*(h-1)>=4095
    addrs=[i+h*s for s in range(b) for i in range(35)]
    assert len(set(addrs))==len(addrs)==35*b and max(addrs)<L
    last=len(r)-1
    assert r[last]
    built=set();total=Counter()
    for i in addrs:
        m=exponent_at(t,last-i)
        for u in range(12):
            q=tuple((a*(1<<u))%4095 for a in m)
            assert sum(x.bit_count() for x in q)==t and q not in built
            assert all(0<=x<4095 for x in q)
            union=0
            for z in q:
                assert not z&union
                union|=z
            assert union==((h-1)<<u)%4095 and union.bit_count()==t
            built.add(q);total[u]+=1
    # Triangular coefficient minor from distinct addresses in ascending order.
    # Row v and column m(L-1-u) have coefficient R[L-1-u+v].
    assert len(built)==12*len(addrs) and len(total)==12
    return dict(power=t,stride=h,b=b,independent=len(addrs),independent_bits=len(built),
                last_pivot=max(addrs),all_twelve_orbits=len(total),binary_weight=t)
def check_columns(t,r,raw):
    h=1<<t
    a=raw[:,:36].T[::-1];v=raw[:,36:].T[::-1]
    left=jet(v,a,len(r),t)
    m=active(r,h)
    got=linear(m.T,left)
    pol=jet(np.ones_like(a[:1]),a,len(r),t)
    result=zeros(len(got),len(raw))
    cols=[]
    for i in range(35):
        q=linear(m[i:].T,pol[:len(m)-i])
        cols.append(q)
        result^=mul(q,v[i])
    eq(got,result)
    return dict(rows=len(raw),projections=len(got),matrix_sha=sha(np.stack(cols)),input_sha=sha(raw),values_sha=sha(got))
def screen(C):
    cert=read(HERE35.parent/'s3_transport_01/RESULTS.json')['CERTIFIED']
    price=cert['official_score']/cert['charged_T']
    old=read(HERE35.parent.parent/'dqi_astra76_grandfusion_q889/RESULTS.json')['official']['stage_means']
    current=old['converter']+old['converter_return']+old['chien']
    assert abs(current-132891.80415)<.00001
    high=read(HERE35/'receipts/grouped.json')['VERIFIED']['weighted_ports']
    floor=[]
    for c in C:
        words=c['independent'];h=next(v for v in high if v['power']==c['power'])
        # Hypothesis: both uses explicitly access the same scalar controls
        # and linear numerator forms with fixed (public) fanouts. Their
        # control-only gate cost is disjoint from the 42-T products.
        data_T=2*42*words
        control_T=12*words
        restore=max(0,control_T-889)
        once=h['gate_T']+data_T+control_T
        both=once+restore
        item=dict(power=c['power'],high_gate=h['gate_T'],data_two_legs=data_T,
           control_discovery=control_T,control_min_repeat=restore,
           conditional_cost_once=once,conditional_cost_repeated=both,
           once_score_floor_B=(cert['charged_T']-current+once)*price/1e9,
           repeated_score_floor_B=(cert['charged_T']-current+both)*price/1e9)
        floor.append(item)
    return dict(port_charge=current,same_price=price,
          blocks={str(r):current+(r*1e9-cert['official_score'])/price for r in (280,285,290,300)},floors=floor)
def main(fast):
    mask=masks()[0];p,r=opened(mask)
    u,J=squarefree()
    full=prod(mask[:,None],u[:,None])[:,0]
    assert full[4094] and full[4094]==r[4026]
    c=[certificate(t,r) for t in (7,8,9,10)]
    x=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    m=2 if fast else 12
    # Mixed weights and leading coefficients, independent of the witness masks.
    errs,d,n,_,_=P.run_76_batch(x[:102400:102400//m,:70][:m].T.astype(np.int32))
    assert not any(errs)
    raw=np.vstack([d,n]).T.astype(F.Z)
    checks=[check_columns(t,r,raw) for t in (7,8,9,10)]
    floors=screen(c)
    print('VERIFIED',c,flush=True)
    print('PROJECTED',floors,flush=True)
    result('span',dict(certificates=c,top_public_coefficient=int(r[-1]),columns=checks),
       dict(**floors,scope='Separate data and coefficient functions, fixed linear numerator forms and a mirrored application. The same coefficient functions are needed on both legs in the repeated model. Full formal input domain with d0 nonzero. No bound on phase-equivalent Z or interleaved evaluation.'))
if __name__=='__main__':main('--fast' in sys.argv)
