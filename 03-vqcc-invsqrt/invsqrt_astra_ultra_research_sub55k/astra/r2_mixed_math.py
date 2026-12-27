"""Calibrate the exact finite words at the Round 1 j=15 cut."""
from r2_gain import *
def coeff(p,b=10,r=27):
    g=roundq(p,b).clip(1<<b,(2<<b)-1)
    A=roundq(p+(g<<(27-b)),r) if r<40 else p+(g<<(27-b))
    return g,A
def phase(k,g,A,u,r=27):
    # G is Q10 and u is signed, after xoring the top bit
    # w = u+2^14. All denominators divide 2^48 turns exactly.
    return ((A.astype(U)<<(53-r+k).astype(U))-
        ((g*(u+16384)).astype(U)<<(16+k).astype(U)))
def main():
    active=np.zeros(1<<14,dtype=bool)
    D={str(r):{} for r in (25,26,27,28,30,40)}
    over=[]
    for xs in chunks(65536):
        k,n,p,H,u=trace(xs)
        ref=reference(xs)
        active[H]=1
        for a in D:
            r=int(a);g,A=coeff(p,r=r)
            theta=phase(k,g,A,u,r)
            check(D[a],xs,theta,ref)
    h=np.flatnonzero(active)
    G,A=coeff(prefix_word(h))
    cnt=np.bincount(G-1024,minlength=1024)
    profile=dict(prefix_count=len(h),gain_count=int(np.sum(cnt>0)),maximum_occupancy=int(cnt.max()),histogram=np.bincount(cnt).tolist(),
        cutoff=[int(A.min()),int(A.max())],active_le_hex=np.packbits(active,bitorder='little').tobytes().hex())
    print(D,profile['maximum_occupancy'])
    save('r2_mixed_math',dict(profile=profile,results=D),['common.py','bkm.py','r2_gain.py','r2_mixed_math.py'])
if __name__=='__main__':main()

