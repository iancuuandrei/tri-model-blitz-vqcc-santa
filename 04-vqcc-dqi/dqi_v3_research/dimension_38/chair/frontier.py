# SPDX-License-Identifier: Apache-2.0
"""Emit exact wider cases, including all masks and checksums, and retest parity on full widths."""
from unknowns import *
from parities import W
from witnesses import values,refbits,digest
if psutil.cpu_count()>6:psutil.Process().cpu_affinity([6])
import numpy as np
def ranks(p,z):
    a=tuple(zip(*p));x,y=a[(z+1)%3],a[(z+2)%3]
    rows=row(x);r=[0];cols=[0]*len(rows);oldw=0
    words=span(row(a[z]))
    r=[0]*len(words)
    for i in range(1,len(words)):
        key=i^(i>>1)
        w=words[key];d=w^oldw;oldw=w
        for j,h in enumerate(rows):
            f=h&d
            while f:cols[j]^=y[(f&-f).bit_length()-1];f&=f-1
        piv={};rank=0
        for v in cols:
            while v:
                b=v.bit_length()
                if b not in piv:piv[b]=v;rank+=1;break
                v^=piv[b]
        r[key]=rank
    return r
def feasible(r,k):
    n=len(r);H=n//2
    assert n<=4096
    wt=np.asarray(W(r),dtype=np.int64)
    mod=np.asarray(W([1-2*(q&1)for q in r]),dtype=np.int64)
    # L_p = rho + (1-sigma*chi_p)/2, so the nonconstant Walsh entries
    # are an indexed subtraction. Check every possible total parity p.
    s=k*H-wt[0]-((n-mod)//2)
    if not np.any(s>=0):return False
    if np.max(s)>=2*H:return None
    ids=np.arange(1,n,dtype=np.int64)
    for p in np.nonzero(s>=0)[0]:
        lo=wt[1:]-(mod[ids^p]//2);slack=int(s[p])
        if slack&1:continue
        hi=(slack-lo)//H
        if np.any(hi<0)or int(hi.sum())<k:continue
        req=np.maximum(0,(H-1-slack-lo)//H)
        if int(req.sum())>k or np.any(req>hi):continue
        return True
    return False
def main():
    ver=json.loads((res/'wider.json').read_bytes())['VERIFIED']
    assert ver['bank']==sha(com/'widebank.txt') and ver['tsv']==sha(res/'wider.tsv')
    ps=[terms(s.split()[4:])for s in(com/'widebank.txt').read_text().splitlines()]
    entries=[];extra=[];types=collections.Counter()
    for l in (res/'wider.tsv').read_text().splitlines()[1:]:
        pid,k,rep,mask,v=map(int,l.split()[:5])
        if v!=-1:continue
        a=ps[pid]
        assert len(a)==42 and values('mul12',a)==refbits['mul12']
        idx=[j for j in range(42)if mask>>j&1]
        assert len(idx)==k
        t=[a[i]for i in idx];p=peel(t)
        dims=[el(q)[0]for q in zip(*p)]
        pair=[el([sum(v<<(12*i) for i in range(12) if u>>i&1)for u,v in zip(x,y)])[0]for x,y in [(q[j],q[(j+1)%3])for q in [tuple(zip(*p))]for j in range(3)]]
        assert min(pair)==len(p)
        mode=None;caps=[]
        for z in sorted(range(3),key=lambda j:dims[j]):
            r=ranks(p,z)
            assert len(r)==1<<dims[z]
            ok=feasible(r,len(p)-1)
            caps.append([z,min(r[1:]),sum(r),ok])
            if ok is False:mode=z;break
        row=dict(parent=pid,formula=digest('mul12',a).hex(),k=k,selection=rep,mask=mask,indices=idx,
            terms=t,core_size=len(p),factor_dims=dims,paired_ranks=pair,tests=caps,excluded_by=mode)
        if mode is None:entries.append(row);types[k]+=1
        else:extra.append(row)
    assert len(entries)+len(extra)==136
    q=res/'frontier.jsonl'
    entries.sort(key=lambda t:(-t['k'],t['parent'],t['selection']))
    q.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n'for x in entries),encoding='utf-8',newline='\n')
    print('initial',len(entries)+len(extra),'additional proofs',len(extra),'remaining',types,'unique',len({(x['formula'],x['mask'])for x in entries}),flush=True)
    save(res/'frontier.json',dict(VERIFIED=dict(additional_proofs=extra,unknown=types,unique=len({(x['formula'],x['mask'])for x in entries}),
        groups=collections.Counter('seed'if x['parent']<12 else 'admitted'for x in entries),
        unique_parents=len(set(x['parent']for x in entries)),sha256=sha(q)),note='Column indices are zero-based in common/widebank.txt. null in tests means parity test skipped at high slack.'))
if __name__=='__main__':main()
