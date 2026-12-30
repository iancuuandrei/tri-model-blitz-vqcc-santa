# SPDX-License-Identifier: Apache-2.0
"""Independent field, orbit and binary output checks for the DQI multiplier."""
from quotient36 import *
from orbit13 import tr
import math,os,subprocess
def orbit(a):
    w=[]
    while a not in w:w.append(a);a=mul(a,a)
    assert a==w[0];return w
def mask(a):
    return sum(tr(mul(a,1<<j))<<j for j in range(12))
def certificate(words):
    cols=[symmetric(w) for w in words]
    d=matrix(cols);rows=[reduce_by(d,x)for x in target()]
    assert all(not x for x,y in rows)
    terms=[[w,w,sum((a>>i&1)<<j for j,(_,a)in enumerate(rows))]for i,w in enumerate(words)]
    for i in range(12):
        for j in range(12):
            assert xsum(c for a,b,c in terms if a>>i&b>>j&1)==mul(1<<i,1<<j)
    return terms
def check():
    # An independent convention check against the chip's polynomial.
    for u in range(4096):assert mul(u,2)==((u<<1)^(0x1053 if u&0x800 else 0))
    assert len({mask(u)for u in range(4096)})==4096
    witnesses=certificate([u for u,b,w in raw()[4]])
    assert len(witnesses)==42
    seen=set();short=[];hist=Counter()
    for v in range(1,4096):
        if v in seen:continue
        row=orbit(v);seen.update(row);hist[len(row)]+=1
        if len(row)<12:short.extend(row)
    assert hist=={1:1,2:1,3:2,4:3,6:9,12:335}
    basis=matrix([symmetric(mask(u))for u in short])
    qq=Counter([0])
    for n,r in hist.items():
        if n<12:
            for _ in range(r):qq.update({k+n:v for k,v in qq.items()})
    targetdir=ROOT/'tmp';os.environ['TEMP']=os.environ['TMP']=os.environ['TMPDIR']=str(targetdir)
    cpp=ROOT/'chair/frobdetail36.cpp';exe=targetdir/('frobdetail_'+sha(cpp)[:15]+'.exe')
    args=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-static-libgcc','-static-libstdc++',
          '-Wl,--no-insert-timestamp',str(cpp),'-o',str(exe)]
    subprocess.run(args,cwd=targetdir,check=True)
    sm='--fast'in sys.argv
    res=subprocess.run([str(exe)]+(['fast']if sm else []),cwd=targetdir,text=True,capture_output=True,check=True)
    print(res.stdout)
    rows=[];hit=[];useful=[]
    for line in res.stdout.splitlines():
        key,*s=line.split();a=list(map(int,s))
        if key=='RELAX':assert a==[len(basis),335,16]
        elif key=='RELAXED':
            names,rank,gap=a[:-2],a[-2],a[-1]
            lift=[symmetric(mask(u))for m in names for u in orbit(m)]
            assert len(matrix(lift))==rank and len(matrix(lift+target()))==rank+gap
            assert len(matrix(lift+[symmetric(mask(u))for u in short]))==len(matrix(lift+[symmetric(mask(u))for u in short]+target()))
            useful.append(dict(input=names,rank=rank,deficit=gap))
        elif key=='ROW':
            k,n,sub,relax,scans,h=a
            assert math.comb(24 if sm else 335,k)==n
            assert sum(v for j,v in qq.items()if j+12*k<=47)==sub
            rows.append(dict(full=k,sets=n,options=sub,relaxed=relax,visited=scans,witness=h))
        else:
            assert key=='HIT'
            words=[mask(w)for u in a[1:]for w in orbit(u)]
            assert len(words)==a[0]<=47
            hit=certificate(words)
    assert len(rows)==4
    return dict(relaxed=useful,order=hist,proper_rank=len(basis),representative_sets=sum(x['sets'] for x in rows),
                rows=rows,witness=hit,positive_pairs=144,field_checks=4096,cpp_sha=sha(cpp),script_sha=sha(Path(__file__)))
if __name__=='__main__':
    data=check()
    save('frobdetail36',data,scope='Symmetric bilinear multiplication with Frobenius-stable input masks in the trace basis. Each output coefficient can be arbitrary. No conclusion for non-stable, asymmetric or mixed products.')
