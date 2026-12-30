# SPDX-License-Identifier: Apache-2.0
"""Retarget the high scale discriminant for new quotient and residue words."""
from mux4lp import *
from post import pack, xor
import subprocess,re
def masks(parent,n=2400000):
    assert re.fullmatch('[a-z0-9_]+',parent)
    info=read(parent)['winner'];t=table()[:255]
    q=t['q'].astype(I);u=t['U'].astype(I)
    y,r=main4(q,u^express(t,info['taps']))
    bits=[(y>>j)&1 for j in range(25)]+[(q>>j)&1 for j in range(3)]+[(r>>j)&1 for j in range(2)]
    X=[(1<<255)-1]+[pack(k) for k in bits]
    path=BASE/'scratch'
    f=path/f'pm_{parent}.bin';g=f.with_suffix('.txt');z=path/f'ps_{parent}.bin'
    if not g.exists():
        f.write_bytes(b''.join(int(v).to_bytes(32,'little') for v in X))
        subprocess.run([str(path/'post.exe'),str(f),str(g),str(n)],check=True)
    else:assert f.read_bytes()==b''.join(int(v).to_bytes(32,'little') for v in X)
    res=sorted(set(tuple(map(int,line.split()))for line in g.read_text().splitlines()))[:24]
    print('top',res[:2],flush=True)
    vals=[]
    for h,l,a,b in res:
        y0=xor(X,l)^(xor(X,a)&xor(X,b))
        ids=[j for j in range(255)if y0>>j&1]
        assert len(ids)==h and ids[:63]==list(range(63))
        vals.append(b''.join(sum(((v>>i)&1)<<j for j,i in enumerate(ids)).to_bytes(24,'little')for v in X))
    z.write_bytes(b''.join(vals))
    return res,z
def go(name,tries=8,width=30):
    sets,path=masks(name)
    ret=subprocess.check_output([str(BASE/'scratch/stump65.exe'),str(path),str(tries),str(width)],text=True)
    print(ret,flush=True)
    if 'answer ' in ret:
        ans=list(map(int,ret.split('answer ')[1].splitlines()[0].split()))
        row=int(ret.split('row ')[1].splitlines()[0])
        write('stump65_'+name,dict(name=name,first=sets[row],second=ans,attempts=row+1,digest=sha(path)))
if __name__=='__main__':go(sys.argv[1],*map(int,sys.argv[2:]))
