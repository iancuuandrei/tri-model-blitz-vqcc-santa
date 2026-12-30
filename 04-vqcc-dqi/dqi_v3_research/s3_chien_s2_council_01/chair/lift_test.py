# SPDX-License-Identifier: Apache-2.0
"""Can the 20/80 corrections of xform3 be resynthesized globally inside their old spaces?
Represent every quadratic modulo affine terms by its alternating 24 by 24 matrix."""
from field_gate import *
import itertools as it
def add(c,x,v=0):
    while x:
        k=x.bit_length()-1
        if k not in c:c[k]=(x,v);return True
        x^=c[k][0];v^=c[k][1]
    return False
def basis(rows):
    c={}
    for i,x in enumerate(rows):add(c,x,1<<i)
    return c
def locate(c,x):
    v=0
    while x:
        k=x.bit_length()-1
        if k not in c:return None
        x^=c[k][0];v^=c[k][1]
    return v
def rank2(v):return len(basis(v))
def wedge(a,b):
    return sum(((a>>i&1)*b^(b>>i&1)*a)<<(24*i) for i in range(24))
def polarized(d):
    u=d['u_cancel'];g=d['g_cancel']
    v=[wedge(a,b) for a,b,w in u]
    axes=[xor(wedge(a,b) for a,b,w in g if w>>j&1) for j in range(12)]
    pu=[[xor(t for t,(_,_,w) in zip(v,u) if w[p]>>j&1) for j in range(12)]for p in d['p_labels']]
    return axes,pu
def projection(rows,i,r):return rank2([(x>>(i*r))&((1<<r)-1) for x in rows])
def planes_of_symmetry(d):
    # Multiplication by omega in GF(4) acts without a fixed nonzero F2 covector.
    omega=next(x for x in range(2,4096) if M.mul(x,x)==x^1)
    def orbit(g):return sum(((M.mul(omega,1<<(i%12))&(g>>(12*(i//12)))).bit_count()&1)<<i for i in range(24))
    for k in ['u_cancel','g_cancel']:
        for a,b,_ in d[k]:assert wedge(a,b)==wedge(orbit(a),orbit(b)),(k,a,b,omega)
    w=omega
    out=[]
    for a in range(1,4096):
        b=orbit(a)
        assert a^b==orbit(b) and max(a,b)<4096
        if a<min(b,a^b):out.append((a,b))
    assert len(out)==1365
    return omega,out
def screen(d):
    omega,planes=planes_of_symmetry(d)
    gt=[wedge(a,b) for a,b,w in d['g_cancel']]
    ut=[wedge(a,b) for a,b,w in d['u_cancel']]
    bg,bu=basis(gt),basis(ut)
    assert len(bg)==20 and len(bu)==80
    # Both diagonal restrictions of the 80-space equal the same 20-dimensional g space.
    for offset in (0,12):
        diag=[wedge((a>>offset)&4095,(b>>offset)&4095) for a,b,_ in d['u_cancel']]
        assert rank2(diag)==20 and all(locate(bg,x)!=None for x in diag)
    def labels(mask,n):return [i for i in range(5) if (mask>>(n*i))&((1<<n)-1)]
    found=[];gc=collections.Counter();uc=collections.Counter()
    for a,b in planes:
        co=locate(bg,wedge(a,b))
        if co is not None:
            found.append((a,b))
            gc.update([tuple(labels(co,4))])
    # Invariant planes inside 24 bits project to either zero or one invariant plane on each half.
    # After fixing the first basis an intertwiner is multiplication by one of three GF(4)* elements.
    for a,b in found:
        for x,y in [(a,b),(a<<12,b<<12)]:
            co=locate(bu,wedge(x,y));assert co!=None
            uc.update([tuple(labels(co,16))])
        for z,t in found:
            for x,y in [(z,t),(t,z^t),(z^t,z)]:
                co=locate(bu,wedge(a^(x<<12),b^(y<<12)))
                if co is not None:uc.update([tuple(labels(co,16))])
    axes,pu=polarized(d)
    xg=[locate(bg,x) for x in axes];xu=[locate(bu,x) for x in sum(pu,[])]
    rankg=[projection(xg,i,4) for i in range(5)]
    ranku=[projection(xu[:9*12],i,16) for i in range(5)]
    out=dict(omega=omega,diagonal_candidates=len(planes),diagonal_matches=len(found),
             joint_candidates=2*len(found)+3*len(found)**2,
             g_rank2_planes={','.join(map(str,k)):v for k,v in sorted(gc.items())},
             u_rank2_planes={','.join(map(str,k)):v for k,v in sorted(uc.items())},
             rank_g_target=rank2(axes),rank_u_target=[rank2(xu[:m*12]) for m in range(1,17)],
             g_projection_ranks=rankg,u_projection_ranks_at_m9=ranku)
    print(out,flush=True)
    return out
def reduce_coset(c,x):
    tag=0
    for i,(w,h) in sorted(c.items(),reverse=True):
        if x>>i&1:x^=w;tag^=h
    return x,tag

def extension(d):
    # Multiplication by omega on binary covectors. Tables for all nonzero lines.
    omega,planes=planes_of_symmetry(d)
    w=[sum(((M.mul(omega,1<<i)>>j)&1)<<i for i in range(12)) for j in range(12)]
    def orb(g):return xor(w[i] for i in bits(g))
    def mixed(a,b):
        # The upper-right 12 by 12 block of (a,b) wedge (omega a,omega b).
        y,z=orb(a),orb(b)
        return sum((((a>>j&1)*z)^((y>>j&1)*b))<<(j*12) for j in range(12))
    gt=[wedge(a,b) for a,b,w in d['g_cancel']]
    ut=[wedge(a,b) for a,b,w in d['u_cancel']]
    bg,bu=basis(gt),basis(ut)
    grouped=collections.defaultdict(list)
    for a,b in planes:
        u,v=reduce_coset(bg,wedge(a,b))
        grouped[u].append(a)
    special=grouped.pop(0)
    hist=collections.Counter(map(len,grouped.values()))
    assert len(special)==25 and max(hist)==2
    # If two distinct 24-bit invariant planes in a coset have the same normalized first
    # half a, then mixed(a,b+b') belongs to the old mixed space. Compute all kernels.
    rect=basis(sum(((m>>(24*k+12))&4095)<<(12*k) for k in range(12)) for m in ut)
    assert len(rect)==40
    nullity=collections.Counter()
    for a,b in planes:
        images=[reduce_coset(rect,mixed(a,1<<j))[0] for j in range(12)]
        dim=12-rank2(images);nullity[dim]+=1
        assert dim==(4 if a in special else 0)
    # Both diagonal classes zero, but (a,b) outside. Enumerate the entire exception.
    local=collections.Counter()
    for a in special:
        for b in special:
            for t in (b,orb(b),b^orb(b)):
                m=wedge(a^(t<<12),orb(a)^(orb(t)<<12))
                tag=reduce_coset(bu,m)[0]
                if tag:local[tag]+=1
    hist2=collections.Counter(local.values())
    print('outside classes',hist,nullity,hist2,flush=True)
    # For every triple of place blocks the projection has full rank. This implies
    # direct sums of their output coefficient spaces, not just of their input polars.
    G,U=polarized(d)
    gcoords=[locate(bg,x) for x in G];ucoords=[locate(bu,x) for x in sum(U[:9],[])]
    mds=[]
    for pick in it.combinations(range(5),3):
        def sub(coords,length):
            mask=sum(((1<<length)-1)<<(k*length) for k in pick)
            return rank2([x&mask for x in coords])
        mds.append([sub(gcoords,4),sub(ucoords,16)])
    print('triple projection ranks',mds)
    # Enumerate quotient planes in g where all 3 nonzero classes double. Count how many
    # distinct class pairs survive; the crude max 6 already suffices for rank extension 2.
    dbl=[s for s,v in grouped.items() if len(v)==2]
    triples=sum((s^t) in dbl for i,s in enumerate(dbl) for t in dbl[:i])//3
    sizes=collections.Counter()
    for a in grouped:
        for b in grouped:
            if a<b and b<(a^b) and (a^b) in grouped:
                sizes[len(grouped[a])+len(grouped[b])+len(grouped[a^b])]+=1
    print('full line masses',sizes,flush=True)
    def dist(x):return rank2((x>>(24*i))&4095 for i in range(12))
    h=collections.Counter(dist(lin(G,i)) for i in range(1,1<<12))
    print("target ranks",h,flush=True)
    small=[lin(G,i) for i in range(1,1<<12) if dist(lin(G,i))==6]
    print('small subspace',rank2(small),collections.Counter(12-rank2([(s>>(24*i))&4095 for s in xy for i in range(12)]) for xy in it.combinations(small,2)))
    print('sum',collections.Counter(dist(x^y)for x,y in it.combinations(small,2)))
    # Signal independently that a padded binary [17,12,>=3] representation fails.
    # The 17 parity columns must be distinct and nonzero. A 3-subset summing to zero
    # maps into the rank-6 list. Two such triples sharing a column have sum of rank <=8.
    intersect=sum(dist(x^y)<=8 for x,y in it.combinations(small,2))
    minw=(32*6*len(small)-17**3)//(32*17-17**2)
    if minw%2==0:minw-=1
    even_max=(17+minw)//2
    assert minw==-13 and even_max==2 and len(small)==10 and intersect==10
    assert 2*7>len(small) and math.comb(8,2)>intersect
    assert all(v==[12,48] for v in mds)
    assert max(hist2)==1 and max(hist)==2
    # d extra quotient directions, n outside gates and h=n-d independent shared outputs.
    # Any three deficits have sum <=h. For d=1,2 all choices force total deficit <=n.
    ex=[]
    for e in (1,2):
        for n in range(e,2*((1<<e)-1)+1):
            h0=n-e
            cap=h0+2*(h0//3)
            assert cap<=n
            ex.append([e,n,h0,cap])
    return dict(binary_g_polar_ranks=dict(h),number_small_pair_sums_rank_at_most_eight=intersect,
                min_walsh_upper=minw,even_max=even_max,standalone_g_floor=18,one_or_two_extras=ex,
                g_outside_coset_counts=dict(hist),mixed_kernel_nullities=dict(nullity),
                u_exceptional_coset_counts=dict(hist2),triple_projection_ranks=mds,
                g_all_three_cosets_double=triples)

if __name__=='__main__':
    d=GEN['gf16_polarized_lift_data']()
    out=screen(d);e=extension(d)
    assert out['rank_g_target']==12 and out['rank_u_target'][8:]==[48]*8
    assert out['g_projection_ranks']==[4]*5 and out['u_projection_ranks_at_m9']==[16]*5
    assert out['g_rank2_planes']=={str(i):5 for i in range(5)}
    assert out['u_rank2_planes']=={str(i):85 for i in range(5)}
    sites=2*sum([15,13,11,9])
    assert sites==96
    got=2*sum(95*m+240 for m in (15,13,11,9))
    assert got==11040
    save("lift",dict(VERIFIED=dict(scope="Exact binary linear algebra for the pure cancellation terms of the fixed #76 cross witness, no search over mixed bilinear witnesses.",original_static=got,evaluation_sites=sites,original_pure_g_T=20*sites,original_pure_u_T=8*240,space=out,extension=e),
        PROJECTED=dict(standalone_g_best_possible_saving_T=sites*(20-e["standalone_g_floor"]),
            in_span_or_at_most_two_omega_invariant_extra_dimensions_T=0,
            net_saving=None,build=False)))
