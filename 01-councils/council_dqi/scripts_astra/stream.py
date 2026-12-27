# SPDX-License-Identifier: Apache-2.0
"""Check the overlapping 6-bit projectors for all field inputs and real mask widths.
Reference is the direct extension reciprocal in the original bit coordinates.
"""
import json, random
from field import *

def project(x,y,j):
    return (x,y,x^y)[j]
def unfold(x):
    v=dec[x];return v&63,v>>6
def run():
    rng=random.Random(47913)
    tests=bad=miss=0
    nonzero=0
    for N in range(4096):
        l,h=unfold(N);C=n6(N);w=gi(C)
        u,v=g(l^h,w),g(h,w)
        assert enc[u|(v<<6)]==fi(N)
        assert g(l,w)==u^v
        # The z registers are HMR-erased against still-live W and the norm half.
        # Check both old and alternative grouping for every 6-bit projection.
        for j in range(3):
            assert project(u,v,j)==g(project(l^h,h,j),w)
        nonzero+=int(bool(C))
    # Multiplication by the retained scalar in two lifted halves.
    def pieces(a,z0,z1):
        a,b=unfold(a)
        r0,r1,r2=g(a,z0),g(b,z1),g(a^b,z0^z1)
        return enc[(r0^g(delta,r1))|((r0^r2)<<6)]
    for j in range(4096):
        s=rng.getrandbits(24) if j>=24 else (1<<j if j else 0)
        n=norm(s);lo,hi=unfold(n);C=n6(n);w=gi(C)
        z0,z1=g(lo^hi,w),g(hi,w)
        i=pieces(s&4095,z0,z1)|(pieces(s>>12,z0,z1)<<12)
        i=conj(i)
        assert i==kipow(s)
        for nw in (1,2,3,4):
            ts=[rng.getrandbits(24)for _ in range(nw)]
            ms=[rng.getrandbits(24)for _ in range(nw)]
            c=rng.getrandbits(24);d=rng.getrandbits(12)
            ref=dot(ki(s),c)^dot(fi(n),d)^total(dot(m,kref(t,ki(s)))for t,m in zip(ts,ms))
            out=dot(i,c)^dot(enc[z0|(z1<<6)],d)^total(dot(m,k(t,i))for t,m in zip(ts,ms))
            assert out==ref
            miss+=dot(ms[-1],k(ts[-1],i))
            tests+=1
    assert miss
    return dict(norm_cases=4096,phase_cases=tests,omitting_final_word_phase_errors=miss,errors=bad,
        layout_24=dict(N=12,W=6,z=6,static=45+15+19+45+75+15+4),
        layout_30=dict(N=12,W=6,z0z1=12,static=45+15+19+30+75+15+4),
        layout_36=dict(N=12,C=6,W=6,z0z1=12,static=45+15+19+30+75+4),
        scope='F(64) projector identity, contraction and existing 25-gate phase primitive contract. No claim to synthesize a lower-rank pair.')
if __name__=='__main__':print(json.dumps(run(),indent=2))

