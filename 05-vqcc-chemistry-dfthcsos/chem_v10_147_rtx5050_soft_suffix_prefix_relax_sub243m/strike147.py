# SPDX-License-Identifier: Apache-2.0
from fast142 import *
from __main__ import car98,layout144,project147
def prep147(p,v):
    tag='order'+v;src=Path('inputs/base'+v+'.npz');out=Path('exports/'+tag+'.npz')
    if out.exists():return out
    q,e,w,o=load(src);u=co.decode(q,e)
    grid=Grid(p,q[76:],w,e);g,h=costs(grid,q[:76],o);del grid
    q,e,g,h=reorder(q,e,g,h)
    car=car98(len(q));q=frame(q,e,np.tile(car,(1,15))*64)[0]
    diff=float(np.abs(1-np.abs((u*co.decode(q,e)).sum(1))).max())
    assert diff<1e-12
    check(q,car,{})
    m=re.screen(re.rawmodel(e),q,e,w,o)
    before=json.loads(Path('receipts/base'+v+'.raw.json').read_text())
    assert before['sha256']==sha(src) and max(abs(m[k]-before[k]) for k in ('e1_mHa','e2_mHa'))<1.e-7
    out=export(tag,q,e,w,o,'exports')
    save('receipts/'+tag+'.json',dict(source=sha(src),sha=sha(out),max_ray_error=diff,metrics=m,batch_stiffness=h[76:].sum(0).reshape(15,5).sum(1).tolist()))
    log('prep',tag=tag,diff=diff,**m)
    return out
def refit(p,tag,src,q,layout,info,steps=24,iters=120,cycles=1):
    out=Path('exports/'+tag+'.npz');receipt=Path('receipts/'+tag+'.wave.json')
    if receipt.exists():
        r=json.loads(receipt.read_text());assert sha(src)==r['source_sha'] and sha(out)==r['sha256']
        return out,r
    t0=clock()
    old,e,w0,o=load(src);raw=re.rawmodel(e)
    car=car98(len(q));locked=mask(layout);fixed=q[:,locked].copy()
    ranks=check(q,car,layout)
    one=q[:76].copy()
    def invariant():
        assert np.array_equal(q[:,locked],fixed)
        assert np.array_equal(parity(q),np.tile(car,(1,15)))
    q,w,hist=prefix_relax(p,q,e,w0,locked,car,stages=10,steps=steps)
    invariant();flush()
    grid=Grid(p,q[76:],w,e);grid.canonical=True
    grid.mid=gpu(np.tile(car[76:],(1,15))*64)
    grid.forbid[:,gpu(locked,t.bool)]=True
    sweeps=[]
    for i in range(cycles):
        grid.refit(4)
        for k in range(5):
            n,improve=grid.sweep(k%2==1)
            q[76:]=(np.rint(cpu(grid.q))%128).astype('u1')
            invariant()
            sweeps.append([n,improve])
            if not n and k%2:break
    grid.refit(5);w=cpu(grid.w);del grid;flush()
    u=co.decode(q[76:],e).reshape(*w.shape[:2],76)
    # Preserve the input copy frame and one-body eigenvalue branch.
    y=co.tensor(u,w);y0=co.tensor(co.decode(old[76:],e),w0)
    target=o.ravel()@y0
    z=o.ravel()
    z=z+np.linalg.solve(y@y.T+np.eye(len(y))*.0003,y@(target-z@y))
    o=z.reshape(o.shape)
    records=[];states=[]
    def record(label):
        invariant()
        m=re.screen(raw,q,e,w,o)
        row=dict(label=label,metrics=m,passed=passing(m),seconds=clock()-t0)
        records.append(row);states.append((q.copy(),w.copy(),o.copy()))
        log('refit',tag=tag,**row,**stats())
        return m
    w,o=co.gap_retract(raw,y,w,o)
    record('transport')
    for i,eta in enumerate((5.e-7,1.3e-7,4.e-8)):
        y=co.tensor(u,w)
        H=raw.base-co.unpack(o.ravel()@y)
        q[:76],rows,err=co.polish_one(H,q[:76],e,rounds=5,protected=locked)
        invariant()
        o=co.absorb_one(raw,y,w,o,rows,cut=.01964)
        w,o=co.gap_retract(raw,y,w,o)
        if i==0:record('absorb')
        w,o,st=co.fit(raw,q,w,o,iters,12.,eta,.01983)
        m=record('joint'+str(i))
        if passing(m) or (i==0 and m['e2_mHa']>24) or (i==1 and m['e2_mHa']>21):break
    def key(i):
        row=records[i];m=row['metrics']
        return (not row['passed'],max(0,max(m['e1_mHa'],m['e2_mHa'])-20),m['e2_mHa']+.2*max(0,m['lambda_eff']-46.94))
    best=min(range(len(records)),key=key)
    q,w,o=states[best];invariant()
    assert check(q,car,layout)==ranks
    out=export(tag,q,e,w,o,'exports')
    m=records[best]['metrics']
    data=dict(tag=tag,source=str(src),source_sha=sha(src),sha256=sha(out),layout=layout,rank=ranks,locked_sha=__import__('hashlib').sha256(fixed.tobytes()).hexdigest(),projection=project147(len(q),layout,m['lambda_eff']),trial=info,relax=hist,sweeps=sweeps,steps=records,best=records[best],seconds=clock()-t0)
    save(receipt,data);log('wave',tag=tag,passed=passing(m),seconds=clock()-t0,**m,**stats())
    flush()
    return out,data
def run(p,name):
    v=name[-2:]
    if name.startswith('extra'):
        import extra147
        return extra147.run(p,name)
    if name.startswith('prep'):prep147(p,v)
    elif name.startswith('retry'):
        key=name[5:];src=Path('inputs/'+key+'.npz')
        refit(p,name,src,load(src)[0],layout144(key),dict(mode='prefix'),steps=40,iters=220,cycles=2)
    else:
        import waves147
        waves147.run(p,name)

