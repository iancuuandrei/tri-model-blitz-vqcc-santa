"""Test a joint reverse t=12 prefix, with no intermediate sign required."""
from audit import column,spaces3,np,HERE,json,combinations

U=(1<<256)-1
X=[column(i for i in range(256) if i>>j&1) for j in range(8)]
LIN=[0]
for var in X:LIN += [v^var for v in LIN]
HI=column(i for i in range(256) if i.bit_count()>=5)
def high(f):
    for i,xi in enumerate(X): f^=(f<<(1<<i))&xi
    return f&HI

def planes(m,d):
    # Full graph on m-bit inputs. Output includes carry into the next position.
    n=1<<m
    row=[x|(((x+d)%(2*n))<<m) for x in range(n)]
    p=set()
    for x in range(n):
        for i,j in combinations(range(1,n),2):
            l=i^j
            if l<j or min(x^i,x^j,x^l)<x: continue
            a=row[x]^row[x^i]
            b=row[x]^row[x^j]
            if a^b==row[x]^row[x^l]:p.add((a,b))
    return p

def screen(care,truth,flats,tops):
    # Pivot interpolation of the full extension from its restriction to care.
    P={}
    def residue(v):
        while v&care:
            p=(v&care).bit_length()
            if p not in P: break
            v^=P[p]
        return v
    for i in range(256):
        if i.bit_count()>4: continue
        x=column(j for j in range(256) if (j&i)==i)
        x=residue(x)
        if x&care:P[(x&care).bit_length()]=x
    rank=len(P)
    if rank<163 or not residue(truth)&care:
        return dict(rank=rank,degree4_fit=not bool(residue(truth)&care))
    def interp(v):
        # Full reduction of care bits, including free nonpivot syndrome positions.
        used=0
        while v&care:
            p=(v&care).bit_length()
            if p in P: v^=P[p]
            else:
                used |= 1<<(p-1)
                v^=1<<(p-1)
        return v|used
    # Lookup the unique quartic correction per syndrome by reducing singletons.
    red=[interp(1<<j) for j in range(256)]
    rt=interp(truth&care)
    nums=[]; survivors=[];nested=[]
    for f in flats:
        r=rt
        v=f
        while v:
            lo=v&-v
            r^=red[lo.bit_length()-1]
            v^=lo
        if r&care:continue
        # r=(f xor truth_on_care) xor quartic. Therefore ext=r xor truth_on_care.
        ext=r^(truth&care)
        assert ext&care==truth&care and high(ext)==high(f)
        # Any first AND can be eliminated by fixing either of its two
        # linearly independent controls or their XOR to *either* value.
        # On each such hyperplane, the surviving cubic-product circuit has a
        # decomposable quartic leading component, or degree below four.
        # Multiplication by the selector gives a simple degree-five component.
        possible=set()
        for h in range(1,256):
            if LIN[h]&f:continue
            if high(ext&LIN[h]) in tops and high(ext&(U^LIN[h])) in tops:
                possible.add(h)
        nums.append(len(possible))
        if not any((i^j) in possible for i,j in combinations(possible,2)):continue
        # Repeat on each slice for the next gate. k and k+h are equivalent there.
        original=sorted(possible)
        for h in original:
            for side in (LIN[h],U^LIN[h]):
                u=side&ext
                if not high(u):continue
                ks={k for k in range(1,256) if k<(k^h) and
                    high(u&LIN[k]) in tops and high(u&(U^LIN[k])) in tops}
                if not any(i^j in ks for i,j in combinations(ks,2)):
                    possible.remove(h)
                    break
        nested.append(dict(ext=hex(ext),first=original,second=sorted(possible)))
        if any((i^j) in possible for i,j in combinations(possible,2)):survivors.append(hex(ext))
    return dict(rank=rank,degree4_fit=False,top_fits=len(nums),restriction_count_histogram=
        {str(i):nums.count(i) for i in sorted(set(nums))},nested=nested,survivors=survivors)

def main():
    z=np.load(HERE/'cuts.npz')
    n=np.unique(z['div'].astype('int32')|(z['target'].astype('int32')<<7)|(z['sign'].astype('int32')<<17))
    q=n&127; y=(n>>7)&1023; s=n>>17; t=y>>9; a=q|(t<<7)
    truth=column(np.unique(a[s==1]))
    flats=list(spaces3())
    tops={high(f) for f in flats}|{0}
    assert len(tops)==97156
    report=[]
    for m in range(2,7):
        v=np.unique((a<<m)|(y&((1<<m)-1)))
        hist=np.bincount(v>>m,minlength=256)
        ok=hist==(1<<m)
        care=column(np.flatnonzero(ok))
        signed_d=(257+2*q)*(1-2*s)
        ds=np.unique(signed_d[ok[a]]%(1<<m))
        pl=None;sizes=[]
        for d in map(int,ds):
            new=planes(m,d)
            pl=new if pl is None else pl&new
            sizes.append([d,len(pl)])
            if not pl:break
        assert not pl
        test=screen(care,truth,flats,tops)
        lb=5 if test.get('survivors')==[] else (4 if not test['degree4_fit'] else None)
        info=dict(m=m,complete=care.bit_count(),plane_intersection=sizes,screen=test,
                  joint_lower=(lb+m-1 if lb else None),regular_carry_products=m-1)
        report.append(info)
        print(m,care.bit_count(),sizes,{k:v for k,v in test.items() if k!='survivors'},len(test.get('survivors',[])),flush=True)
    (HERE/'fuse.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
