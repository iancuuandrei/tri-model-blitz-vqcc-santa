# SPDX-License-Identifier: Apache-2.0
"""All 240 ordered pairs of tags occur at equal (U,T) for legal DQI groups."""
from radical import *
def poly(p,q):
    out=[0]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q):out[i+j]^=mul(x,y)
    return out
def horner(p,v):
    y=0
    for z in reversed(p):y=mul(y,v)^z
    return y
def at_pair(p,k):
    z=t=0
    for v in reversed(p):z,t=mul(t,k)^v,z^t
    return z,t
def pattern(difference):
    a=difference.bit_count();n=72-2*a
    # Polynomial P of degree 72. Its square root derivative has degree 35.
    rng=np.random.default_rng(116993+difference)
    for _ in range(32):
        points=list(map(int,rng.choice(4095,size=n+a-1,replace=False)+1))
        p=[1]
        for x in points[:n]:p=poly(p,[x,1])
        for i,k in enumerate(ROOTS):
            if difference>>i&1:p=poly(p,[k,1,1])
        if not p[71]:continue
        inv=power(p[71],4094)
        u=[power(mul(inv,x),2048) for x in p[1::2]]
        assert len(u)==36 and u[35]==1
        cr=[at_pair(u,k) for k in ROOTS]
        if (0,0) in cr:continue
        positions={}
        for x in points:
            z=horner(u,x)
            if not z:break
            g=power(sq(z),4094)
            assert mul(sq(z),g)==1
            q=0
            for i,k in enumerate(ROOTS):
                l,h=cr[i]
                beta=mul(mul(g,weight(x)),power(sq(x)^x^k,4094))
                alpha=mul(beta,x^1)
                r=power(alpha^mul(k,beta),2048)
                t=power(beta,2048)
                # Constant component of U(tau)*sqrt(g*M(x)/(x+tau)).
                q^=((mul(l,r)^mul(k,mul(h,t)))&1)<<i
            positions[x]=g,q
        if len(positions)!=len(points):continue
        def encode(chosen):
            xs=sorted(list(chosen)+points[n:])
            assert len(xs)==len(set(xs))==35
            tag=0
            for x in xs:tag^=positions[x][1]
            return tag,xs+[positions[x][0] for x in xs]
        found={}
        for _ in range(400):
            indices=rng.permutation(n)
            ta,pa=encode(points[i] for i in indices[:n//2])
            tb,pb=encode(points[i] for i in indices[n//2:])
            assert ta^tb==difference
            if ta not in found:found[ta]=pa,pb
            if len(found)==16:
                return [q for t in range(16) for q in found[t]]
    raise AssertionError(difference)
def main():
    fast='--fast' in sys.argv
    data=np.asarray([r for d in range(1,16) for r in pattern(d)],dtype=np.uint16)
    n=len(data);assert n==480
    z=dll('radical');s=np.empty_like(data);call(z.startS,data,s)
    a=np.empty_like(data);b=np.empty_like(data);c=np.empty_like(data)
    call(z.rad7,s,np.asarray(ROOTS,dtype=np.uint16),a,b,c,np.zeros(12,np.int64))
    assert np.array_equal(c,s)
    assert np.array_equal(b[::2],b[1::2])
    assert np.all(np.any(s[::2]!=s[1::2],axis=1))
    planes=pack(a);o,t,down=Radical(planes,n).run()
    assert o==pack(b)
    rev,empty,up=Radical(o,n).run(t)
    assert rev==planes and not empty
    tags=[sum((v>>i&1)<<j for j,v in enumerate(t)) for i in range(n)]
    observed=set(zip(tags[::2],tags[1::2]))
    assert observed=={(i,j) for i in range(16) for j in range(16) if i!=j}
    print('VERIFIED tag collisions',len(observed),'valid full rank supports',n,flush=True)
    if fast:return
    write("tag_witness",dict(VERIFIED=dict(scope="Every fixed independent compression of the four tags to fewer than four bits fails for this fixed U,T representation. No general space bound.",
        ordered_collisions=len(observed),cases=n,all_real_k=35,sha_positions_values=sha(data),sha_input=sha(s),sha_packet_erasing_tags=sha(b),
        sha_tags=sha(np.asarray(tags,np.uint8)),down_T=down["T"],up_T=up["T"],unpaid_HMR=0,errors=0,
        example=dict(tag_pair=tags[:2],xg=data[:2].tolist(),common_weighted_low_and_U=b[0].tolist()),peak_RSS_bytes=peak())))
if __name__=="__main__":main()
