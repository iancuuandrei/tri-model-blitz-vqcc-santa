# SPDX-License-Identifier: Apache-2.0
"""Search the shortest reachable set of Z/CZ coordinates for a phase.
Verify separately on all bit-packed amplitudes and the actual operation stream."""
from wildtrace import *
def prove(P,mark,events,stop):
    xs=np.arange(1,N+1,dtype=np.uint32);M=(1<<N)-1
    w=[pack(xs>>j&1)for j in range(22)]+[0]*14
    B=set();s=[];cost=0;z=0
    table=defaultdict(list)
    for i,*qs in events:
        if i=='one':z^=M;continue
        assert mark<i<=stop
        table[i].append(qs)
    for i,(p,b,h,q) in enumerate(P[:stop+1]):
        if i in table:
            assert not s
            for terms in table[i]:
                t=M
                for a in terms:t&=w[a]
                z^=t
        if p=='PUSH_CONDITION':s.append(b in B);continue
        if p=='POP_CONDITION':s.pop();continue
        if (b is not None and b not in B)or (s and not all(s)):continue
        if p=='HMR':
            if i==mark:z^=w[q[0]]
            B.discard(h);w[q[0]]=0
        elif p=='BIT_INVERT':B.symmetric_difference_update([h])
        elif p=='BIT_STORE0':B.discard(h)
        elif p=='X':w[q[0]]^=M
        elif p=='CX':w[q[1]]^=w[q[0]]
        elif p=='CCX':w[q[2]]^=w[q[0]]&w[q[1]]
        elif p=='SWAP':w[q[0]],w[q[1]]=w[q[1]],w[q[0]]
        elif p=='CSWAP':
            u=w[q[0]]&(w[q[1]]^w[q[2]])
            w[q[1]]^=u;w[q[2]]^=u
    return dict(errors=z.bit_count(),first=(z&-z).bit_length() if z else None)
def go(tag='key11'):
    f=BASE/f'work/{tag}/output/invsqrt.kmx'
    lines=f.read_text().splitlines();P=fromlines(lines)
    mark=next(j for j,(p,b,h,q)in enumerate(P)if h==557 and p=='HMR')
    x=np.r_[np.arange(1,16385),np.random.default_rng(41358).integers(16385,N+1,7424)]
    t=History(P,x,at={8400})
    w=t.hm[mark][1]
    by=Lin(len(x),True);by.add(t.one,('one',))
    result={}
    prev=None
    for j in [i for i in t.nonlin if mark<i<8400]+[8400]:
        v=t.states[j]
        # Include every position just before measurement. Retaining only
        # product cuts loses a whole degree whenever an AND is measured next.
        for a,b in enumerate(v):
            if not b:continue
            by.add(b,(j,a))
            for u in range(a):
                if v[u]:by.add(b&v[u],(j,a,u))
        sol=by.answer(w)
        if sol is not None:
            print('first',mark,j,'len',len(sol),'rank',len(by.b),flush=True)
            result=dict(marker=mark,cut=j,terms=sol,rank=len(by.b),proof=prove(P,mark,sol,j))
            break
    if not result:print('no solution',len(by.b),flush=True)
    else:print(result['proof'],flush=True)
    write(f'wilddebtwide_{tag}',dict(code=sha(f),sol=result,scope='Reachable phase selectors after the first cofactor measurement.'))
if __name__=='__main__':go(*sys.argv[1:])
