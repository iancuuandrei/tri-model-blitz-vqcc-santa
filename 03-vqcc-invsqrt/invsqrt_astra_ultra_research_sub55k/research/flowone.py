# SPDX-License-Identifier: Apache-2.0
"""Single-point counterfactuals propagated all the way to the final phase.
Filtered columns are retained only when a branch is physically invalid
or the better of the two U0 choices is below the gatekeeping margin."""
from common import *
import subprocess
from wildcasc import pp,read
data=np.dtype([('id','i4'),('j','i4'),('x','i4'),('key','u4'),('P','i4'),('altP','i4'),('q','i4'),('k','i4'),('fa','i4'),('fb','i4'),('sa','i8'),('sb','i8')])
def make():
    src=BASE/'research/wildcascade.cc'
    # Share the model without its standalone launcher.
    s=src.read_text().split('int main(')[0]
    f=BASE/'scratch/flowmath.hpp'
    s=s.replace('#include "wildgrid.cc"','#include "../research/wildgrid.cc"')
    f.write_text(s,newline='\n')
    path=BASE/'scratch/flowone.exe'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-pipe','-I','scratch','research/flowone.cc','-o',str(path),'-lpsapi'],check=True)
def go(phase,name,entries):
    r=BASE/f'scratch/{name}_request.txt';u=BASE/f'scratch/{name}.bin'
    assert not u.exists()
    d=''.join(' '.join(map(str,[j]+v))+'\n'for j,v in entries.items())
    if not r.exists():r.write_text(d,newline='\n')
    else:assert r.read_text()==d
    log=BASE/f'receipts/{name}.log'
    assert not log.exists() or log.stat().st_size==0
    with log.open('w')as f:
        subprocess.run([str(BASE/'scratch/flowone.exe'),f'scratch/wild_{phase}.bin',r,'65800000',u],check=True,stdout=f)
    results(name,phase,entries)
def solve(keys,bits):
    d={};bad=0;worst=0
    for i,(k,h) in enumerate(zip(keys,bits)):
        x=int(k);b=int(h)
        while x:
            p=x&-x
            if p not in d:d[p]=x,b;break
            y,z=d[p];x^=y;b^=z
        if not x and b:
            if bad==0:worst=i
            bad+=1
    mask=0
    for p in sorted(d,reverse=True):
        x,b=d[p]
        if (x&mask).bit_count()%2!=b:mask^=p
    return dict(rank=len(d),inconsistent=bad,first=worst if bad else None,mask=mask)
def results(name,phase,entries):
    t=np.memmap(BASE/f'scratch/{name}.bin',mode='r',dtype=data);out={}
    for i in entries:
        z=t[t['id']==i]
        out[i]={}
        for j in sorted(map(int,np.unique(z['j']))):
            v=z[z['j']==j]
            a=np.where(v['fa'],-1<<60,v['sa']);b=np.where(v['fb'],-1<<60,v['sb'])
            out[i][j]=[]
            for g in [0,15,30,38,40,44,48,53,60,65]:
                e=g*1000000;f=(np.minimum(a,b)<e)
                forbid=int(np.sum(np.maximum(a,b)<e))
                h=solve(v['key'][f],a[f]<e)
                h.update(need=int((a<e).sum()),impossible=forbid,threshold=e,required=int(f.sum()))
                if not h['inconsistent']and not forbid and h['need']:
                    print(i,j,g,h,flush=True)
                out[i][j].append(h)
    write(name,dict(inc=phase,configs=entries,n=N,reach=65800000,exact_fixed_phase=True,branches='independent U0, affine one-controller toggle',report=out))
if __name__=='__main__':
    if len(sys.argv)==1:
        if not (BASE/'scratch/flowone.exe').exists():make()
        subprocess.run([sys.executable,'-B','research/wildgrid.py','key12','exact12'],check=True)
        a,b=[(BASE/f'scratch/wild_{k}.bin').read_bytes() for k in ('key11','exact12')]
        assert a[264:16648]==b[264:16648]
        go('exact12','flowone12_exact',{1:pp(512,0),2:pp(768,0),3:pp(512,64)})
    else:
        go('key11','flowone11',{4:pp(0,64),5:pp(0,0)})
