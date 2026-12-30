# SPDX-License-Identifier: Apache-2.0
from search import *
def opened(p,tag,suffix='projection'):
    q,e,w,o=read(tag+'_'+suffix)
    cfg=json.loads(Path('runs/'+tag+'.json').read_text())
    layout={int(k):v for k,v in cfg['layout'].items()}
    omit=cfg['omit']
    parts=[]
    for (a,b,m),v in zip(groups(layout),cfg['parts']):
        c=Part.__new__(Part)
        c.pair=b-a==2;c.j=a+1;c.k=k=30-m;c.S=1<<k
        c.sl=slice(5*a,5*b)
        c.dim=1 if c.pair else b-a
        c.terminal=omit and m==16
        c.P=np.array(v['P'],'u2')
        c.look=i32(codes.lookup(c.P))
        c.lo=[gpu(x,t.long) for x in v['lo']]
        c.hi=[gpu(x,t.long) for x in v['hi']]
        c.index=rngs(len(q));c.z=rngs(1<<k)
        c.update()
        parts.append(c)
    check(q,layout,omit)
    return q,e,w,o,layout,omit,parts
def runmore(p,tag,suffix,name,n=2,solver=0,st=4):
    q,e,w,o,layout,omit,parts=opened(p,tag,suffix)
    if solver:q,w=recover(p,name,q,e,w,o,parts,layout,omit,solver,False)
    if n:q,w=gridpass(p,name,q,e,w,o,layout,parts,omit,n)
    tune(name,q,e,w,o,layout,omit,st)
def baseline(p,name,tag='compressed'):
    q,e,w,o=read(tag)
    pat={j:k for j,k in enumerate(audit(q)['M16']) if k<30}
    tune(name,q,e,w,o,pat,False,5)
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:
        compiled();p=Problem()
        for arg in sys.argv[1:]:
            a=arg.split(',')
            if a[0]=='base':baseline(p,*a[1:])
            else:runmore(p,*a[:3],*map(int,a[3:]))
            flush()
    finally:finish()
