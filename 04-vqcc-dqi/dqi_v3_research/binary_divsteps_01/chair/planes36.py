# SPDX-License-Identifier: Apache-2.0
from tail36 import *
import subprocess,os
def planes(bases):
    target=ROOT/'tmp';os.environ['TEMP']=os.environ['TMP']=os.environ['TMPDIR']=str(target)
    cpp=ROOT/'chair/planes36.cpp'
    exe=target/('planes_'+sha(cpp)[:15]+'.exe')
    args=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-static-libgcc','-static-libstdc++',
          '-Wl,--no-insert-timestamp',str(cpp),'-o',str(exe)]
    subprocess.run(args,cwd=target,check=True)
    lines=[];results=defaultdict(list)
    for i,(V,L) in enumerate(bases):
        assert len(pivots(V))==len(V)
        lines.append('%d %d %d '%(i,len(V),len(L))+' '.join('%x'%x for x in list(V)+list(L)))
    p=subprocess.run([str(exe)],cwd=target,input='\n'.join(lines)+'\n',text=True,stdout=subprocess.PIPE,check=True)
    last=-1
    for line in p.stdout.splitlines():
        i,a,b=map(int,line.split())
        if b:
            results[i].append((a,b))
        else:
            assert i==last+1 and a==len(results[i])
            last=i
    assert last+1==len(bases)
    return [results[i] for i in range(len(bases))]
def gen():
    for w in narrow():
        pairs,out,sig,_=shortened(w)
        (peak,order,s),state,n=graph(pairs,out)
        for k in (9,10,11,12):
            rem=[ls(sig,x) for x in state((1<<k)-1)]
            yield canonical(rem+sig[k+6:])
def useful(V,L,pl):
    d=matrix(list(L)+list(V));out=[]
    for a,b in pl:
        r,c=reduce_by(d,ls(V,a)&ls(V,b));assert not r
        tag=c>>len(L)
        if tag in (0,a,b,a^b):continue
        out.append((a,b,c))
    return out
if __name__=='__main__':
    bases=list(dict.fromkeys(gen()))
    L=powers(Y)
    sets=planes([(v,L) for v in bases])
    found=[]
    for V,pl in zip(bases,sets):
        F=useful(V,L,pl)
        print('VERIFIED',len(V),len(pl),len(F),'cosets',len({c&((1<<len(L))-1) for a,b,c in F}))
        found.append(dict(V=V,pairs=F))
    save('planes',dict(bases=found,lower=L),scope='Product candidates for changing a terminal wire to a payable function. Not all are simultaneously accessible.')
