# SPDX-License-Identifier: Apache-2.0
"""Time-distributed measurement sign identities. Derived from chronological gate states."""
from time_span import *
def verify_terms(lines,examples,x):
    seen={i for _,terms in examples.items() for i,*qs in terms if i!='one'}
    b=Trace(lines,x,seen)
    results={}
    for i,terms in examples.items():
        v=b.hm[i][1]
        for j,*qs in terms:
            z=b.one
            if j!='one':
                for w in qs:z&=b.states[j][w]
            v^=z
        results[i]=dict(errors=v.bit_count(),first=int(x[(v&-v).bit_length()-1]) if v else None)
    return results
def eligible(lines):
    # Every conditioned target is unset at the end of its small closed interval.
    # Exclude times with live conditional data from eligibility.
    active=set();block=0;ok=set()
    for i,s in enumerate(lines):
        t=s.split();op=t[0]
        if not active and not block:ok.add(i)
        if op=='PUSH_CONDITION':block+=1
        if op=='POP_CONDITION':block-=1
        if op=='HMR':active.discard(int(t[1][1:]))
        if op in ('CCX','CX','X') and 'if' in t:
            w=int(t[-3][1:]);active.add(w)
    return ok
def contract(b,start,end,ok,tol=0):
    # Build the basis *forwards* to prefer short-range solutions. Use all
    # snapshots at unguarded boundaries after which new products are available.
    lin=Lin(b.n,True)
    lin.add(b.one,('one',))
    count=0
    target=b.hm[start][1]
    lo=start+1
    # For skipped snapshots, regenerate the full frame. Otherwise only
    # the CCX or CSWAP at the previous time introduces new monomials.
    prev=None
    for i in b.nonlin:
        if i<lo:continue
        if i>end:break
        if i not in ok:prev=None;continue
        ll=b.states[i]
        ids=range(36)
        if prev is not None:
            op,t=b.gates[prev]
            if op=='HMR':prev=i;continue
            ids=[t[-1]]
        prev=i;count+=1
        for a in ids:
            x=ll[a]
            if not x:continue
            lin.add(x,(i,a))
            for w in range(36):
                if a!=w and ll[w]:lin.add(x&ll[w],(i,a,w))
        r=lin.answer(target)
        if r is not None:
            return dict(marker=i,rank=len(lin.b),terms=r)
    return dict(marker=None,rank=len(lin.b))
def fit():
    L=source();old=json.loads((BASE/'receipts/phase_span.json').read_text())
    examples={int(i):o['terms'] for w in old['windows'].values() for i,o in w.items() if o['free']}
    xx=sample(32768,9818)
    print('independent',verify_terms(L,examples,xx))
    ok=eligible(L);seed=88642
    b=Trace(L,sample(14000,seed))
    t={i:contract(b,i,min(len(L),i+3100),ok) for i in examples}
    e={i:o['terms'] for i,o in t.items() if 'terms' in o}
    print('contract',[(i,t[i]['marker'],t[i]['rank'],len(t[i].get('terms',[]))) for i in t],flush=True)
    for i,r in e.items():
        print(i,Counter(j for j,*_ in r))
    print('independent new',verify_terms(L,e,xx))
    write('phase_short',dict(seed=seed,candidates=t,independent=verify_terms(L,e,xx)))
if __name__=='__main__':fit()
