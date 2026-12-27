# SPDX-License-Identifier: Apache-2.0
"""Certify a restricted bound on the same tensors, using reloaded KMB text.
Does not read generated plan text. The block order and representative bit
indices, not their ranks, are read from the compiler log.
"""
from pathlib import Path
import numpy as np
import json,hashlib
from collections import Counter
def load(f):return json.loads(Path(f).read_text())
N=1219;ALL=(1<<N)-1
def mixed(f):
    m=[]
    for h in range(1,76):
        y=((f>>(h*16))^f)&65535
        m.append((y>>1)^((y&1)*32767))
    return m
def rank(X):
    B={}
    for x in X:
        while x:
            t=(x&-x).bit_length()
            if t not in B:B[t]=x;break
            x^=B[t]
    return len(B)
def isword(q):return 11<=q<46
def products(k,proof):
    data=Path(f'family.decoded/{k}.kmx').read_bytes()
    assert hashlib.sha256(data).hexdigest()==proof['decoded_sha256']
    q=[sum((i>>j&1)<<i for i in range(N)) for j in range(11)]+[0]*117
    def ix(w):return int(w[1:])
    cache=0;pairs=[];temp=None
    for line in data.decode().splitlines():
        p=line.split()
        if not p:continue
        if p[0]=='X':q[ix(p[1])]^=ALL
        elif p[0]=='CX':
            a,b=map(ix,p[1:])
            if a==125:
                assert temp is not None and isword(b)
                pairs[temp][1]^=1<<(b-11)
            q[b]^=q[a]
        elif p[0]=='CCX':
            a,b,t=map(ix,p[1:])
            assert not isword(a) and not isword(b)
            assert not any(mixed(q[a])) and not any(mixed(q[b]))
            z=q[a]&q[b];q[t]^=z
            if isword(t) or t==125:
                assert cache==79 and temp is None
                if t==125:
                    assert q[t]==z
                    temp=len(pairs)
                pairs.append([z,0 if t==125 else 1<<(t-11)])
            else:
                assert not pairs and not any(mixed(z))
                cache+=1
        elif p[0]=='HMR':
            t=ix(p[1]);q[t]=0
            if t==125:temp=None
        else:assert p[0] in ('REGISTER','APPEND_TO_REGISTER','CZ','Z','NEG')
    assert all(f and rank(mixed(z))<=2 for z,f in pairs)
    assert temp is None and cache+len(pairs)==proof['ccx']
    return q[11:46],pairs
P=load('family.proof.json')
cert=[];hist=Counter()
for k in [2,3,4,6,8,9,10,12,13,14]:
    R,pairs=products(k,P['loaders'][k])
    j=0
    for block,g in enumerate(load(f'final47/report{k}.json')['groups']):
        I=g['outputs']
        cols=[mixed(R[i]) for i in I]
        rows=[sum(x[h]<<(15*i) for i,x in enumerate(cols)) for h in range(75)]
        d=rank(rows)
        count=g['products']
        assert d==g['rank'] and count==(d+1)//2
        for z,f in pairs[j:j+count]:
            for i in range(35):
                if f>>i&1:R[i]^=z
        j+=count
        assert all(not any(mixed(R[i])) for i in I)
        cert.append(dict(k=k,block=block,columns=I,rank=d,minimum_for_fixed_rows=(d+1)//2,actual=count))
        hist[d]+=1
    assert j==len(pairs) and not any(any(mixed(x)) for x in R)
bound=sum(c['minimum_for_fixed_rows'] for c in cert)
summary=dict(blocks=len(cert),histogram=dict(hist),fixed_block_lower_bound=bound,realized=sum(c['actual'] for c in cert),
             fixed_cache_cost=790,details=cert)
assert summary['blocks']==40 and bound==summary['realized']
Path('rank_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print({k:v for k,v in summary.items() if k!='details'})
