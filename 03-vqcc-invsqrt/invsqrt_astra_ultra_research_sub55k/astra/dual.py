"""Exact interval witnesses for a direct, uncompensated Z truncation.

Only k=0 is needed, hence no power-of-four side information or scale qubits
are counted. The stream is deterministic and stores just the preceding bound.
"""
from common import *
def main():
    n=24
    # In 2^-64 turns, midpoint(H)=(2^25+2H+1)*2^28 at k=0.
    step=1<<(64-11-n)
    base=(1<<(64-11))+(step//2)
    S=1<<(22+2*n)
    D=1<<n
    data=[]
    for lo,hi,s in [(1<<20,(1<<24)//9,1),((1<<24)//9+1,N,-1)]:
        assert (9*lo<=1<<24)==(s==1) and (9*hi<=1<<24)==(s==1)
        low,high=(D//2,D-1) if s==1 else (0,D//2-1)
        md=hashlib.sha256()
        witness=0;last=-(1<<100);edges=0
        counts={}
        width=0
        for x in range(lo,hi+1):
            z=math.isqrt((1<<130)//x)
            target=(z+1)>>1; tol=z>>25
            hmin=max(low,(target-tol-base+step-1)//step)
            hmax=min(high,(target+tol-base)//step)
            assert hmin<=hmax
            if hmin==low or hmax==high:
                edges+=1
                continue
            # At the first step, Zbar is substituted for Z and never
            # corrected. All later updates use exact d and z. A residual
            # sign compares d*Y^2 to 1+s*(Z-Zbar)/2.
            # Zbar in units of S, same endpoint convention at every x.
            ztrue=(3*x)<<(2*n-1)
            u=x*(D+hmin)**2
            v=x*(D+hmax+1)**2
            left=ztrue+2*s*(S-u)
            right=ztrue+2*s*(S-v)
            l,r=(right,left) if s==1 else (left,right)
            assert l<=ztrue<=r
            width=max(width,r-l)
            if l>last:
                witness+=1;last=r
                md.update(x.to_bytes(4,'little')+l.to_bytes(10,'little')+r.to_bytes(10,'little'))
            for b in (12,18,19,20,21,22,23):
                unit=S>>b
                zhat=((ztrue+unit//2)//unit)*unit
                ok=(l<zhat<=r) if s==1 else (l<=zhat<r)
                counts[b]=counts.get(b,0)+int(not ok)
        data.append(dict(first=lo,last=hi,sign=s,omitted_edge_rows=edges,disjoint_intervals=witness,
            bits_needed=(witness-1).bit_length(),witness_sha256=md.hexdigest(),max_width_numerator=width,
            fixed_point_forbidden=counts))
    wbits=(N-(1<<20)).bit_length()
    d=dict(scope='k=0, exact W0, separately encoded approximate Z0, only first Z perturbed, no bias compensation, fixed final 24-bit midpoint',unit_denominator=S,
        rows=N-(1<<20)+1,disjoint=data,exact_W_bits=wbits,exact_W_Z_bits=2*wbits,
        lower_bound=wbits+max(r['bits_needed'] for r in data))
    print(d)
    save('dual',d,['dual.py','common.py'])
if __name__=='__main__':main()
