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
    cpp=ROOT/'chair/frobex36.cpp';exe=targetdir/('frobex_'+sha(cpp)[:15]+'.exe')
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
        elif key=='DEFICIT':
            rows.append(dict(deficit=a[0],count=a[1],fills=a[2]))
        else:
            assert key=='RELAXED'
            names,rank,gap,extra,growth=a[:-4],*a[-4:]
            lift=[symmetric(mask(u))for m in names for u in orbit(m)]
            assert len(matrix(lift))==rank and len(matrix(lift+target()))==rank+gap
            full=matrix(lift+target());initial=matrix(lift)
            eps=[symmetric(z) for z in range(1,4096)if not reduce_by(full,symmetric(z))[0] and reduce_by(initial,symmetric(z))[0]]
            assert len(eps)==extra and len(matrix(lift+eps))==rank+growth
            if gap==growth:
                ds=initial.copy();ws=[mask(u)for m in names for u in orbit(m)]
                for v0 in range(1,4096):
                    v1=symmetric(v0)
                    if v1 not in eps or not reduce_by(ds,v1)[0]:continue
                    ws.append(v0);ds=matrix([symmetric(y) for y in ws])
                assert len(ws)<=41
                hit=certificate(ws)
            useful.append(dict(input=names,rank=rank,deficit=gap,extra=extra,growth=growth))
    assert len(rows)==8 and sum(z['count']for z in rows)==math.comb(24 if sm else 335,3)
    return dict(order=hist,proper_rank=len(basis),rows=rows,small=useful,witness=hit,positive_pairs=144,field_checks=4096,cpp_sha=sha(cpp),script_sha=sha(Path(__file__)))
if __name__=='__main__':
    data=check()
    save('frobex36',data,scope='Three full symmetric Frobenius orbits plus possible extra columns. Deficit seven counts seven or more. At deficit below five a failure to fill the minimal span does not rule out more extra columns.')
