# SPDX-License-Identifier: Apache-2.0
"""Independent table oracle for the three exact binary bilinear tensors in R37."""
import collections, hashlib, re, sys, os, pathlib, json, shutil
os.environ['CUDA_VISIBLE_DEVICES']=''
root=pathlib.Path(__file__).resolve().parent
seeds=root/'seeds'
results=root/'results'
base={'wr12':62,'mul12':42,'mul24':99}
def mul(x,y):
    # Polynomial long division, independently of the generator's shift/reduce.
    v=0
    while y:
        b=y&-y
        v^=x<<(b.bit_length()-1)
        y^=b
    while v>=4096: v^=0x1053<<(v.bit_length()-13)
    return v
def oracle(t,x,y):
    if t=='mul12': return mul(x,y)
    if t=='wr12': return mul(x,y) ^ (mul(x,mul(y,y))<<12)
    assert t=='mul24'
    a,b,c,d=x&4095,x>>12,y&4095,y>>12
    bd=mul(b,d)
    return mul(a,c)^mul(2048,bd)^((mul(a,d)^mul(b,c)^bd)<<12)
def check(path,t):
    b=path.read_bytes()
    rows=[tuple(map(int,l.split())) for l in b.decode('ascii').splitlines() if l.strip()]
    nx=24 if t=='mul24' else 12
    nz=12 if t=='mul12' else 24
    r=len(rows)-1
    if not 0<r<=(105 if t=='mul24' else 63) or rows[0]!=(nx,nx,nz,r):
        raise ValueError(f'wrong shape/count {path}')
    out=[[0]*nx for _ in range(nx)]
    for u,v,w in rows[1:]:
        if not(0<u<1<<nx and 0<v<1<<nx and 0<w<1<<nz): raise ValueError(f'bad mask in {path}')
        for i in range(nx):
            if (u>>i)&1:
                for j in range(nx):
                    if (v>>j)&1:out[i][j]^=w
    for i in range(nx):
        for j in range(nx):
            if out[i][j]!=oracle(t,1<<i,1<<j):raise ValueError(f'tensor mismatch {path} at {i},{j}')
    return r, hashlib.sha256(b).hexdigest()
def scan(promote=False):
    ranks=collections.Counter()
    manifest={}
    best=dict(base)
    for f in sorted(seeds.glob('*.txt')):
        t=f.name.split('_')[0]
        if t not in base or not f.name.startswith(t+'_seed'):raise ValueError(f)
        r,h=check(f,t)
        ranks[t,r]+=1
        manifest[f.name]=h
        best[t]=min(r,best[t])
    for t,n in zip(base,(50,12,15)):
        if sum(v for (k,_),v in ranks.items() if k==t)<n or not ranks[t,base[t]]:raise ValueError(t)
    records={}
    for f in sorted(results.glob('best_*.txt')):
        m=re.fullmatch(r'best_(mul12|wr12|mul24)_R([1-9]\d*)\.txt',f.name)
        if not m:raise ValueError(f)
        t=m[1]
        r,h=check(f,t)
        if r!=int(m[2]) or r>=base[t]:raise ValueError(f)
        records[f.name]={'target':t,'rank':r,'sha256':h}
        best[t]=min(best[t],r)
    if promote:
        for name,d in records.items():
            dest=seeds/(d['target']+'_seed_discovered_'+name)
            if dest.exists():
                if check(dest,d['target'])[1]!=d['sha256']:raise ValueError(dest)
            else:
                tmp=dest.with_suffix('.tmp')
                shutil.copyfile(results/name,tmp)
                if check(tmp,d['target'])[1]!=d['sha256']:raise ValueError(tmp)
                tmp.replace(dest)
    return {'verified_bank':{f'{k}_r{r}':v for (k,r),v in ranks.items()},'rank':best,'records':records,
            'bank_sha256':hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()}
if __name__=='__main__':print(json.dumps(scan(),indent=2))
