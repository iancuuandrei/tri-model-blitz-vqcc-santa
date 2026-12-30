# SPDX-License-Identifier: Apache-2.0
"""A complete three-orbit test for all multiplicative C13 actions."""
from archive36 import *
import subprocess,os
def exp(x,k):
    z=1
    while k:
        if k&1:z=mul(z,x)
        k>>=1;x=mul(x,x)
    return z
def tr(x):
    y=x
    for _ in range(11):
        y=mul(y,y)^x
    assert y in (0,1)
    return y
def orbit(a,b,c,r):
    t=exp(2,315)
    for k in range(13):
        u=mul(a,exp(t,k));v=mul(b,exp(t,r*k%13));w=mul(c,exp(t,(-(r+1)*k)%13))
        yield [sum(tr(mul(e,1<<i))<<i for i in range(12)) for e in (u,v)]+[w]
def value(ops,i,j):
    z=0
    for u,v,w in ops:
        if u>>i&v>>j&1:z^=w
    return z
def surviving(r):
    return [(1<<i,1<<j)for i in range(12)for j in range(12) if (2**i+r*2**j-1-r)%13==0]
def check_orbit(r,a,b,c):
    terms=list(orbit(a,b,c,r));f=surviving(r);assert len(f)==11
    for i in range(12):
        for j in range(12):
            q=0
            for u,v in f:q^=mul(exp(mul(a,1<<i),u),exp(mul(b,1<<j),v))
            assert mul(c,q)==value(terms,i,j)
    return 144
def construct(r,pairs):
    from itertools import combinations
    points=[(1,1)]+[(exp(2,a),exp(2,b)) for a,b in pairs]
    rows=[]
    for i,j in surviving(r):
        rows.append([mul(exp(a,i),exp(b,j)) for a,b in points]+[int(i==j==1)])
    k=0
    for col in range(len(points)):
        pivot=next((m for m in range(k,len(rows)) if rows[m][col]),None)
        assert pivot is not None
        rows[k],rows[pivot]=rows[pivot],rows[k]
        inv=exp(rows[k][col],4094)
        rows[k]=[mul(h,inv) for h in rows[k]]
        for m,w in enumerate(rows):
            if m!=k:rows[m]=[x^mul(w[col],y) for x,y in zip(w,rows[k])]
        k+=1
    assert not any(row[-1] for row in rows[k:])
    terms=[t for (a,b),rr in zip(points,rows[:k])for t in orbit(a,b,rr[-1],r) if rr[-1]]
    assert len(terms)<=39
    for i in range(12):
        for j in range(12):assert value(terms,i,j)==mul(1<<i,1<<j)
    return terms
def run():
    assert len({exp(2,k) for k in range(4095)})==4095
    classes={}
    for r in range(1,12):
        a=[1,r,12-r]
        cl=sorted(set(a[j]*pow(a[i],-1,13)%13 for i in range(3) for j in range(3) if i!=j))
        classes[min(cl)]=cl
    assert list(classes)==[1,2,3] and sorted(sum(classes.values(),[]))==list(range(1,12))
    checks=sum(check_orbit(r,0xace,0x131,0x723) for r in range(1,12))
    target=ROOT/'tmp';os.environ['TEMP']=os.environ['TMP']=os.environ['TMPDIR']=str(target)
    cpp=ROOT/'chair/orbit13.cpp'
    exe=target/('orbit13_'+sha(cpp)[:15]+'.exe')
    args=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-static-libgcc','-static-libstdc++',
          '-Wl,--no-insert-timestamp',str(cpp),'-o',str(exe)]
    subprocess.run(args,cwd=target,check=True)
    sm='--fast' in sys.argv
    res=subprocess.run([str(exe)]+(['small']if sm else []),cwd=target,text=True,capture_output=True,check=True)
    print(res.stdout)
    rows=[];hits=[]
    for line in res.stdout.splitlines():
        t,*l=line.split();z=list(map(int,l))
        if t=='STATS':
            rec=dict(zip('r pairs vanishing signatures largest equivalent_pairs separating_signatures'.split(),z,strict=True))
            assert rec['pairs']==(4 if sm else 315)*4095
            rows.append(rec)
        else:
            assert t in ('TWO','THREE')
            hits.append(construct(z[0],list(zip(z[1::2],z[2::2]))))
    assert len(rows)==3
    return dict(classes=classes,order=13,field=0x1053,checked_basis_pairs=checks,rows=rows,
                witness=hits,terms_limit=39,cpp_sha256=sha(cpp),program_sha256=sha(Path(__file__)))
if __name__=='__main__':
    data=run()
    if '--fast' not in sys.argv:
        save('orbit13',data,scope='Only decompositions closed under a multiplicative subgroup of order 13 preserving the trilinear form for ordinary multiplication. No conclusion for the general binary tensor rank.')
