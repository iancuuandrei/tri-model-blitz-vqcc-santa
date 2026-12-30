# SPDX-License-Identifier: Apache-2.0
from banks84 import *
def planted(m,kind='pure'):
    rng=np.random.default_rng(20261227+m)
    a=np.arange(1473);h=a//16
    G=gd(table('77')[0][:,:5])
    x,y=[rng.integers(0,1<<m,1473,dtype='u8') for _ in range(2)]
    checks=[]
    for i in range(m,30):
        u=int(rng.integers(1,1<<m))
        checks.append((i,(1<<i)|u))
        z=rng.integers(0,2,93,dtype='u8')[h]
        if kind=='mixed':z=rng.integers(0,2,len(x),dtype='u8')
        for v in x,y:v|=((np.bitwise_count(v&u).astype('u8')&1)^z)<<i
    return words(x,G),words(y,G),checks
def sweep():
    for m in [16,18,20,22,24]:
        x,y,c=planted(m);s=invariants(x,y)
        assert s['exact']==s['pure_high_exact']==30-m and s['m']==m
        for g in ([G87,G555] if m>=20 else [G87]):
            name=''.join(str(len(v)) for v in g)
            path='runs/plant_'+str(m)+'_'+name+'_planes.json'
            if not Path(path).exists():save(path,search(x,y,g,50+m,bw=12,tries=2))
            p=read(path)
            for checks in [[],c]:
                tag=f'plant_{m}_{name}_{len(checks)}'
                if Path('runs/'+tag+'.json').exists():continue
                raw,st=assemble(x,y,p,1,84,True,checks,label='M16_'+name)
                record(tag,raw,st,x,y,dict(m=m,r=30-m,source='synthetic',enabled=len(checks)))
    print('sweep peak',rss())
def better(case,k,seed=84,bw=32,tries=36):
    x,y=ends(table(case)[0],k)
    p=search(x,y,G555,seed,bw,tries)
    print(case,k,'planes',[(len(z['pairs']),z['pool'][-1]) for z in p],flush=True)
    tag=f'three_{case}_{k}'
    save('runs/'+tag+'_planes.json',p)
    raw,st=assemble(x,y,p,k,seed,use_gauge=case=='77',label='M16_three_fives')
    record(tag,raw,st,x,y)
if __name__=='__main__':
    better('77',14)
    better('77',12)
    sweep()

