# SPDX-License-Identifier: Apache-2.0
"""Serial #135 GPU relaxation, with immutable projected columns and row-wise L15."""
import guard135
guard135.start135()
from followers import Grid,costs,reorder
from discrete import *
import coupled as co,recover as re
from table import export
from project135 import apply,validate,columns,word,signed
from snap132 import snap_h2i_manifold
def trial(p,name,source,layout,existing,order=False):
    begin=clock()
    with np.load('exports/'+source+'.npz') as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        o=z['H2_I']-w.sum(1)
    validate(q,existing)
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    del grid
    if order:
        assert not existing
        q,e,g,h=reorder(q,e,g,h)
    q=apply(q,h,layout,existing)
    protected=columns(layout)
    fixed=q[:,protected].copy()
    raw=re.rawmodel(e)
    grid=Grid(p,signed(q[N:]),w,e)
    grid.canonical=True
    grid.mid=t.zeros_like(grid.q)
    grid.forbid[:,gpu(protected,t.bool)]=True
    history=[]
    init=grid.summary()
    log('projection',name=name,initial=init,layout=layout,**stats())
    # Give near-feasible states full budgets, screen remote controls more cheaply.
    strong=init['e2']<30 or name.endswith('_repair') or '_l12_' in name
    for j in range(4 if strong else 2):
        grid.refit(6)
        for k in range((8 if j==0 else 5) if strong else 3):
            n,c=grid.sweep(k%2==1)
            history.append([int(n),float(c)])
            if k>0 and history[-2][0]==n==0:break
    grid.refit(12 if strong else 6)
    q[N:]=word(np.rint(cpu(grid.q)).astype(int))
    w=cpu(grid.w)
    del grid
    flush()
    u=co.decode(q[N:],e).reshape(*w.shape[:2],N)
    p.chem.prev=None
    w,o,_=p.chem.correct(u,w,iterations=850,spin=120)
    events=[]
    def record(label,always=False):
        assert np.array_equal(q[:,protected],fixed)
        ranks=validate(q,layout)
        m=re.screen(raw,q,e,w,o)
        good=max(m['e1_mHa'],m['e2_mHa'])<=20.000001 and m['E_gap']>3.914898 and m['Lambda']>49
        entry=dict(stage=label,metrics=m,rank=ranks)
        if always:
            dest=export(name if always else name+'_'+label,q,e,w,o,'exports')
            entry.update(file=dest.name,sha256=sha(dest))
        events.append(entry)
        log('refit',name=name,step=label,elapsed=clock()-begin,**m,**stats())
        return m
    m=record('grid')
    near=m['e2_mHa']<24.5 or name.endswith('_repair')
    schedule=[(1.2e-6,305),(3e-7,305),(1e-7,305)] if near else [(3.e-7,135 if strong else 85)]
    for i,(eta,steps) in enumerate(schedule):
        Y=co.tensor(u,w)
        H=raw.base-co.unpack(o.ravel()@Y)
        q[:N],_,_=co.polish_one(H,q[:N],e,rounds=10 if near else 4,protected=protected)
        w,o=co.gap_retract(raw,Y,w,o)
        w,o,st=co.fit(raw,q,w,o,steps,12. if near or strong else 1.5,eta,.01983)
        m=record('joint'+str(i),always=i==len(schedule)-1)
        events[-1]['solver']=st
    if m['e1_mHa']>19.5 and near:
        o,s=snap_h2i_manifold(co.decode(q[:N],e),u,w,o,raw.base,raw.g0,gap_target=3.91491205,max_iter=70)
        if s['end_e1_mHa']<m['e1_mHa'] and co.summary(raw,co.tensor(u,w),w,o)[0]['E_gap']>3.914898:
            record('snap',always=False)
            if 'file' not in events[-1]:
                dest=export(name+'_snap',q,e,w,o,'exports')
                events[-1].update(file=dest.name,sha256=sha(dest))
            events[-1]['snap']=s
    save('receipts/'+name+'.fit.json',dict(name=name,source=source,initial=init,layout=layout,locked_columns=int(protected.sum()),fixed_entries=int(fixed.size),permuted=order,sweeps=history,events=events))
def run(tag,phase):
    p=Problem()
    base=tag+'_base'
    if phase=='more' and Path('receipts/'+tag+'_bestbase.raw.json').exists():base=tag+'_bestbase'
    orig={12:(12,12),14:(12,12)} if tag=='D24_k2' else {}
    def go(suffix,layout,source=base,existing=orig,order=False):
        name=tag+'_'+suffix
        if not Path('receipts/'+name+'.fit.json').exists():
            trial(p,name,source,layout,existing,order)
            flush()
    if phase=='repair':go('repair',orig)
    if phase=='even':
        for count in range(2 if not orig else 3,6):
            go('l12_'+str(count),{**{j:(16,12) for j in range(16-2*count,15,2)},**orig},order=not orig)
        go('repair',orig)
    if phase=='more':
        choices=[]
        for path in (ROOT/'receipts').glob(tag+'_l12_*.raw.json'):
            d=json.loads(path.read_text())
            n=int(d['name'].split('_l12_')[1][0])
            choices.append((not d['chemistry_pass'],-n if d['chemistry_pass'] else max(d['e1_mHa'],d['e2_mHa']),d['metrics']['lambda_eff'],n,d['name']))
        if choices:
            missed,_,_,n,src=min(choices)
            before={**{j:(16,12) for j in range(16-2*n,15,2)},**orig}
            for m in (20,16):
                js=[j for j in [4,5,7,8] if j<min(before)-1]
                if not js:js=[3,4]
                go('mix'+str(n)+'_m'+str(m),{**before,**{j:(m,15) for j in js}},src,before)
        if tag=='24_63_22' and choices and n!=3:
            before={j:(16,12) for j in (10,12,14)}
            for m in (20,16):
                go('mix3_m'+str(m),{**before,**{j:(m,15) for j in [4,5,7,8]}},tag+'_l12_3',before)
        if not orig and tag!='26_63_20':
            for n in (6,8,10,12):
                for m in (20,18,16):
                    go('pure'+str(n)+'_m'+str(m),{j:(m,15) for j in range(15-n,15)},order=True)
if __name__=='__main__':
    run(*sys.argv[1:])
    guard135.release135('_'.join(sys.argv[1:]))





