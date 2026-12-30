"""Recompute the affine kernel options, degrees and top-form obstructions."""
from reach import HERE,np,json
import os,subprocess
from itertools import combinations
os.chdir(HERE)
def compute_masks(z):
    a=z['div'].astype('uint32')|(z['target'].astype('uint32')<<7)|(z['other'].astype('uint32')<<17)
    a.tofile('pairs.tmp')
    z['sign'].tofile('tag.tmp')
    exe=HERE/'delta.exe'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','delta.cpp','-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
    b=np.fromfile('delta.tmp',np.uint8)
    for path in ('pairs.tmp','tag.tmp','delta.tmp','delta.exe'): (HERE/path).unlink()
    return b[:131072],b[131072:].reshape((2,15,512))

def kernel(b,proj):
    # A subspace containing d is invariant by adding d. Eliminate d if its
    # translate only overlaps in <512 points. No Fourier rounding.
    ok=np.flatnonzero(b!=3)
    intersections=np.count_nonzero(b[ok[:,None]^ok[None,:]]!=3,axis=1)
    assert np.array_equal(ok[intersections>=512],ok[ok%128==0])
    assert 512<=len(ok[ok%128==0])<1024
    msk=[];legal=[]
    x=np.arange(1024)
    parity=np.asarray([u.bit_count()&1 for u in x])
    for m in range(1,1024):
        ids=x[parity[x&m]==0]
        f=b[ids<<7]
        if np.any(f==3): continue
        msk.append(m)
        # Restriction of beta to the hyperplane. Pick the smaller of equivalent masks.
        for beta in x[x<(x^m)]:
            if np.all((f==0)|(f==1+parity[beta&ids])):
                legal.append([m,int(beta)])
    assert legal==[[256,512],[512,0]]
    # projected pair code 2*XOR(address)+XOR(label), only (0,1) absent.
    # A kernel lift at difference (a,L) with label c requires (a,1^c) absent.
    assert all(np.array_equal(np.flatnonzero(row==0),[1]) for row in proj.reshape(-1,512))
    return dict(possible=len(ok),without_low_q=int((ok%128==0).sum()),
        max_overlap_outside=int(intersections[ok%128!=0].max()),masks=msk,legal=legal,
        absent_code_per_external_unit=[[np.flatnonzero(row==0).tolist() for row in p]for p in proj])

def reduce_col(piv,x):
    while x:
        p=x.bit_length()-1
        if p not in piv: break
        x ^= piv[p]
    return x

def column(a):
    return sum(1<<int(i) for i in a)

def spaces3():
    # All linear three-dimensional flats sorted as 0,i,j,i+j,k,i+k,j+k,i+j+k.
    for i in range(1,256):
        for j in range(i+1,256):
            l=i^j
            if l<=j: continue
            lower=1|(1<<i)|(1<<j)|(1<<l)
            for k in range(l+1,256):
                if k<(k^i)<(k^j)<(k^l):
                    yield lower|(1<<k)|(1<<(k^i))|(1<<(k^j))|(1<<(k^l))

def audit_table(addr,out):
    pairs=np.unique(2*addr+out)
    assert len(np.unique(pairs>>1))==len(pairs)
    active=column(pairs>>1)
    target=column(pairs[pairs&1!=0]>>1)
    control=column(x for x in range(256) if ((x&31)==0)^((x&96)==96))&active
    piv={};degrees=[];flat_count=hits=positive=0
    for d in range(9):
        for idx in combinations(range(8),d):
            mask=sum(1<<i for i in idx)
            col=column(x for x in range(256) if x&mask==mask)&active
            v=reduce_col(piv,col)
            if v:piv[v.bit_length()-1]=v
        fits=reduce_col(piv,target)==0
        degrees.append(dict(degree=d,rank=len(piv),fits=fits,
            free=sum(1 for j in range(d+1) for _ in combinations(range(8),j))-len(piv) if fits else None))
        if d==4:
            for ind in spaces3():
                flat_count+=1
                hits+=int(not reduce_col(piv,(ind&active)^target))
                positive+=int(not reduce_col(piv,(ind&active)^control))
        if d==5:
            # Degree six with five products would have an indicator of a two-flat at its top.
            flats2=hits2=0
            for i,j in combinations(range(1,256),2):
                if j>=i^j: continue
                flats2+=1
                ind=1|(1<<i)|(1<<j)|(1<<(i^j))
                hits2+=int(not reduce_col(piv,(ind&active)^target))
    assert not hits and flat_count==97155 and positive>0
    return dict(care=len(pairs),degrees=degrees,three_flats=flat_count,hits=hits,positive=positive,two_flats=flats2,degree_six_compatible=hits2)

def main():
    z=np.load('cuts.npz')
    sig=kernel(*compute_masks(z))
    v=z['div'].astype('int32')
    t=z['target'].astype('int32')
    f=z['sign'].astype('int32')
    obj=dict(kernel=sig,tables=[audit_table(v|(((t>>8)&1)<<7),f^(t>>9)),audit_table(v|((t>>9)<<7),f)])
    (HERE/'audit.json').write_text(json.dumps(obj,indent=2)+'\n')
    print(obj)
if __name__=='__main__':main()
