# SPDX-License-Identifier: Apache-2.0
"""Enforce L12 for every selected edge, including all rank-20 chains."""
from quartet123 import *
from deep import P106,P111
from descent import block
def record(name,x,q,e,w,o,layout=None):
    if layout:terminal_ok(q,layout)
    m=re.screen(x,q,e,w,o)
    path=export(name,q,e,w,o)
    log('endpoint',name=path.stem,sha256=sha(path),layout=layout,**m,**stats())
    return m
def source(name):
    if name in ('margin','three'):
        path=P106 if name=='margin' else P111
        assert sha(path)==('7cc996d40002f09a73468bf49609409c58b189c94b40ec643f9059f5100278ae' if name=='margin' else 'bcb4886eb49dfc02598baa98b6f0e7af38f62342694351403b0167bd2e894791')
        with np.load(path) as a:
            w=a['W']
            return a['angle_words'],a['tree_edges'],w,a['H2_I']-w.sum(1)
    return read(name)
def polish(p,label):
    q,e,w,o=source(label)
    x=re.rawmodel(e)
    locked=np.zeros(75,bool)
    if label=='three':locked=mask({10:20,12:20,14:18})
    record(label+'_import',x,q,e,w,o)
    for i,eta in enumerate((1.05e-6,1.8e-6,2.7e-6)):
        H=x.base-full(o.ravel()@co.tensor(co.decode(q[N:],e),w))
        q[:N],_=anneal(q[:N],e,H,locked,12309+i,n=125)
        w,o,st=co.fit(x,q,w,o,440,24.,eta,.01937 if label=='margin' else .01974)
        m=record(label+'_fit'+str(i),x,q,e,w,o)
        if max(m['e1_mHa'],m['e2_mHa'])<19.92 and m['lambda_eff']<46.94:break
def relax(p,q,e,w,o,spec,parts,tag,effort):
    # Re-open only angles outside the union of affected batches.
    locked=mask(spec)
    sol=Lock(p,e,co.decode(q[N:],e),w,beta=1.e-6)
    sol.active[:,gpu(locked,t.bool)]=False
    sol.x=sol.join(gpu(((q[N:].astype(int)+64)%128-64)*STEP),gpu(w))
    theta,w0=sol.split(sol.x)
    u,aux=sol.chart.forward(theta)
    sol.guide=stiffness(theta,w0,e,u,aux[0])*.012*sol.active
    sol.solve(85 if effort else 35)
    sol.polish(5 if effort else 2,64 if effort else 36)
    log('free123',tag=tag,lm=sol.lm,**sol.measure())
    n=int(sol.active.sum());total=sol.nu-n
    for j,c in enumerate(np.unique(np.rint(np.geomspace(30,n,15 if effort else 6)).astype(int))):
        sol.lock(total+int(c),j+1)
        sol.solve(31 if effort else 12)
    th,w=sol.state()
    q[N:]=(np.rint(th/STEP).clip(-32,31).astype(int)%128).astype('u1')
    del sol
    terminal_ok(q,spec)
    # #98 / #113 relaxation restricted to the same signed chart.
    grid=Grid(p,q[N:],w,e)
    grid.canonical=True
    grid.forbid[:,gpu(locked,t.bool)]=True
    for j in range(2 if effort else 1):
        grid.refit(5,.6)
        for k in range(5 if effort else 3):grid.sweep(k%2==1)
    q[N:]=(np.rint(cpu(grid.q))%128).astype('u1')
    w=cpu(grid.w)
    del grid
    terminal_ok(q,spec)
    x=re.rawmodel(e)
    y=co.tensor(co.decode(q[N:],e),w)
    w,o=co.gap_retract(x,y,w,o)
    w,o=rotate(w,o,140)
    if effort:
        for i in range(2*len(parts)):
            q,taken,gain=block(p,q,e,w,o,spec,parts,.008,i)
            terminal_ok(q,spec)
            log('block123',tag=tag,i=i,taken=taken,gain=gain)
    return q,w,o
def spec_for(n,mode):
    if n<=7:idx=list(range(16-2*n,15,2))
    else:idx={8:[2,3,5,6,8,10,12,14],9:[2,3,5,6,8,9,10,12,14],
              10:[2,3,4,6,7,8,9,10,12,14],11:[2,3,4,5,7,8,9,10,11,12,14]}[n]
    return {j:(16 if mode=='mix' and j==14 else 20) for j in idx}
def arm(p,name,base,n,mode,seed,steps,effort):
    spec=spec_for(n,mode)
    log('arm123',tag=name,base=base,n=n,mode=mode,seed=seed,layout=spec,effort=effort)
    q,e,w,o=source(base)
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    del grid
    q,e,w,parts,index=project(q,e,w,g,h,spec,seed,steps)
    x=re.rawmodel(e)
    save('runs/'+name+'.json',dict(layout=spec,base=base,seed=seed,take=index.tolist(),parts=[
        dict(P=c.P.tolist(),lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi]) for c in parts]))
    record(name+'_project',x,q,e,w,o,spec)
    q,w,o=relax(p,q,e,w,o,spec,parts,name,effort)
    locked=mask(spec)
    nominal=1.6e-6
    for i in range(4 if effort else 2):
        y=co.tensor(co.decode(q[N:],e),w)
        H=x.base-full(o.ravel()@y)
        q[:N],v=anneal(q[:N],e,H,locked,seed+i,n=105 if effort else 50)
        if v>.01975:
            o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.01961)
        w,o=co.gap_retract(x,y,w,o)
        if i==0:record(name+'_grid',x,q,e,w,o,spec)
        w,o,st=co.fit(x,q,w,o,(380 if effort else 180)+60*i,(9.,23.,35.,43.)[i],nominal,.01968 if not i else .01985)
        m=record(name+'_fit'+str(i),x,q,e,w,o,spec)
        if m['e2_mHa']>21.0 or passed(m):break
        nominal*=1.8 if m['lambda_eff']>46.945 else .66
def bestbase():
    rows=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines()]
    opts=[a for a in rows if a['kind']=='endpoint' and a['name'].startswith(('margin_','D15_base')) and max(a['e1_mHa'],a['e2_mHa'])<19.97 and a['lambda_eff']<46.98]
    return min(opts,key=lambda x:x['e2_mHa']+3*max(0.,x['lambda_eff']-46.94))['name'] if opts else 'margin'
def main(p,args):
    compiled()
    for arg in args:
        if arg=='controls':
            for src in ('margin','three'):polish(p,src)
        else:
            name,base,n,mode,seed,steps,effort=arg.split(',')
            if base=='best':base=bestbase()
            arm(p,name,base,int(n),mode,int(seed),int(steps),int(effort))
        flush()
        if Path('halt').exists():raise SystemExit(4)
if __name__=='__main__':
    start()
    try:main(Problem(),sys.argv[1:])
    finally:finish()
