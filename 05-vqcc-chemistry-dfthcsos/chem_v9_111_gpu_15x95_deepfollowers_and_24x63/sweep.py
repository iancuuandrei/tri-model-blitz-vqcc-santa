# SPDX-License-Identifier: Apache-2.0
from search import *
from resume111 import opened,baseline
def profile(p,base):
    q,e,w,o=read(base)
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    return q,e,w,o,g,h
def screen(p,name,data,layout,seed,omit=True,steps=4000,one=.14,term=1.,tries=1,rounds=5,base='margin'):
    q,e,w,o,g,h=data
    log('begin111',name=name,layout=layout,base=base,seed=seed,omit=omit,mode='screen',steps=steps,one=one,term=term,tries=tries,rounds=rounds)
    q,e,g,h=arrange(q,e,g,h,layout,seed,steps,one,term,omit=omit)
    z,w,order,parts=generate(q,e,w,g,h,layout,seed,omit,rounds,tries,one=one)
    save('runs/'+name+'.json',dict(layout=layout,seed=seed,omit=omit,take=order.tolist(),parts=[dict(lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi],P=c.P.tolist()) for c in parts]))
    del parts
    path=export(name+'_projection',z,e,w,o)
    grid=Grid(p,z[N:],w,e)
    e2=math.sqrt(grid.cost)*1000
    H=p.chem.base-full(o.ravel()@cpu(grid.Y.view(-1,D)))
    one=ev1(z[:N],e,H)[0]*1000
    z[:N],er=anneal(z[:N],e,H,mask(layout),n=0)
    # Estimator only. No passes declared without actual model, gap and raw replay.
    merit=e2**2+.28*max(0,(er*1000)**2-20**2)
    log('estimate',name=name,e1=one,polish=1000*er,e2=e2,loss=merit,sha256=sha(path))
    return merit
def fast(p,name,n=2,limit=4,cold=False):
    q,e,w,o,layout,omit,parts=opened(p,name)
    if n:q,w=gridpass(p,name,q,e,w,o,layout,parts,omit,n)
    del parts
    flush()
    return tune(name,q,e,w,o,layout,omit,limit,cold)
def portfolio(p,arms,seed=1110,steps=3600,base='margin'):
    data=profile(p,base)
    rank=[]
    for j,(name,arm) in enumerate(arms.items()):
        s=layout(arm)
        score=screen(p,name,data,s,seed+j,True,steps,one=.11,base=base)
        rank.append((score,name))
        if Path('halt').exists():break
        assert peak()<850000000
        flush()
    log('ranking',data=sorted(rank))
    return sorted(rank)
arms={
's5':'6-22+8-22+10-22+12-22+14-20',
's6':'4-24+6-24+8-22+10-22+12-22+14-22',
's6b':'4-24+6-24+8-24+10-24+12-22+14-22',
's7':'4-24+5-24+7-24+8-24+10-22+12-22+14-22',
's7b':'4-26+5-26+7-24+8-24+10-24+12-22+14-22',
's7c':'4-26+5-26+7-26+8-26+10-24+12-24+14-24',
's8':'4-26+5-26+7-26+8-26+10-26+11-26+13-24+14-24',
's8b':'4-26+5-26+7-26+8-26+10-24+11-24+13-24+14-24',
's9':'3-26+4-26+5-26+7-26+8-26+10-26+11-26+13-24+14-24',
's10':'3-26+4-26+5-26+7-26+8-26+9-26+11-26+12-26+13-26+14-26',
's11':'3-26+4-26+5-26+6-26+7-26+8-26+10-26+11-26+12-26+13-26+14-26',
's6deep':'4-20+6-20+8-20+10-16+12-16+14-16',
's5d':'6-20+8-20+10-16+12-16+14-16',
's4d':'8-20+10-16+12-16+14-16',
's3d':'10-16+12-16+14-16',
's2d':'12-16+14-16',
's1d':'14-16'}
def main(p,args):
    for arg in args:
        if arg=='sweep':portfolio(p,arms)
        elif arg=='baseline':baseline(p,'four')
        else:
            name,*z=arg.split(',')
            fast(p,name,*map(int,z))
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:compiled();main(Problem(),sys.argv[1:])
    finally:finish()
