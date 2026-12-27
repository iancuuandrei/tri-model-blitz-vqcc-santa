# SPDX-License-Identifier: Apache-2.0
"""Compact Euclidean series extraction with explicit zero-leading-coefficient handling.
Only the 70 coefficient slots are in the word-level state. This is a classical check,
not a gate width claim. The metric counts the named schedule, excluding reversible
cleanup, control, basis changes, polynomial synthesis and all root-scan work.
"""
import json, random
from collections import Counter
from pathlib import Path
from carryfree import E,L,inv,mul,synd,decode,bm,addmul,trim,euclid,recover

def series(a,low,counts):
    m=len(a)-low
    assert a[low]
    a[low]=inv(a[low]);counts['inv']+=1
    for j in range(1,m):a[low+j]=mul(a[low+j],a[low])
    counts['scale']+=m-1
    # In the normalized series U(0)=1. U^(2^k)=1 mod z^m when 2^k>=m.
    # (1+2)(1+4)(1+16)...=2^(2^r)-1. Ignore the stored inverse in slot 0.
    h=2
    while h<m:
        for i in range(m-1,h-1,-1):
            for j in range(1,i//h+1):
                d=i-j*h
                y=a[low+j]
                p=E[(L[y]*h)%4095] if y else 0
                if d:
                    a[low+i]^=mul(p,a[low+d])
                    counts['other']+=1
                else:a[low+i]^=p
        h*=h
    for j in range(1,m):a[low+j]=mul(a[low+j],a[low])
    counts['scale']+=m-1

def next_degree(a,offset):
    k=offset
    while k<len(a) and not a[k]:k+=1
    return (k-offset+1) if k<len(a) else 0

def walk(a,undo=False):
    pos=0;counts=Counter()
    while pos<70:
        d=next_degree(a,pos)
        if not d:break
        assert pos+2*d<=70
        if not undo:series(a,pos+d-1,counts)
        pos+=2*d
    if undo:
        # Rediscover the previous boundary from the packed prefix; no saved degree list.
        while pos:
            p=0
            while True:
                d=next_degree(a,p)
                assert d and p+2*d<=pos
                if p+2*d==pos:break
                p+=2*d
            series(a,p+d-1,counts)
            pos=p
    return counts

def synthesize(a):
    # Independent reference, allowed extra classical arrays outside the packed walk.
    pos=0;quot=[]
    while pos<70:
        d=next_degree(a,pos)
        if not d:break
        q=a[pos+d-1:pos+2*d][::-1]
        assert len(q)==1+d and q[-1]
        quot.append(q)
        pos+=2*d
    num,den=[],[1]
    for q in quot[::-1]:
        num,den=den,addmul(num,q,den)
    sc=inv(den[-1])
    den=[mul(sc,x) for x in den]
    num=[mul(sc,x) for x in num]
    # The fraction is sum e*a/(X+a). Recover omega = X^70*num mod den.
    for i in range(70):
        num=[0]+num
        if len(num)==len(den):
            t=num[-1]
            for j,x in enumerate(den):num[j]^=mul(t,x)
            num.pop()
        num=trim(num)
    return den,num,[len(q)-1 for q in quot]

def main():
    rng=random.Random(938811);rows=[];cases=0;checked=0;hist=Counter()
    for w in range(36):
        for trial in range(4):
            e={j:rng.randrange(1,4096) for j in rng.sample(range(4095),w)}
            if not trial and w>=2:
                j,k=list(e)[-2:];t=synd(e)[0]
                if e[k]==mul(t,inv(E[k])):
                    e[j]=2 if e[j]==1 else 1;t=synd(e)[0]
                e[k]^=mul(t,inv(E[k]))
                assert e[k]!=0 and synd(e)[0]==0
            s=synd(e);a=s[:]
            cost=walk(a);loc,om,qs=synthesize(a)
            assert len(a)==70 and sum(qs)==w
            assert (loc,om,qs)==euclid(s)[:3]
            assert loc==bm(s)[0] and recover(loc,om)==s
            assert decode(loc,om)==e
            assert walk(a,True)==cost and a==s
            hist.update(qs);cases+=1;checked+=4095
            rows.append(dict(weight=w,trial=trial,quotient_degrees=qs,per_pass=cost,
                             forward_reference=42*(cost['scale']+cost['other'])+59*cost['inv']))
    regular=next(r for r in rows if r['weight']==35 and max(r['quotient_degrees'])==1)
    out=dict(cases=cases,positions=checked,degree_histogram=hist,coefficient_slots=70,
             regular_35=regular,all_trials=rows)
    Path('evidence/compact.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='all_trials'})
if __name__=='__main__':main()
