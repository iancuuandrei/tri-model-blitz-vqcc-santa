# SPDX-License-Identifier: Apache-2.0
"""#119. Constrained leader edits on N1, new terminal-pair and chain layouts.
Every trial is screened against the full packed tensor; replay119 is separate.
"""
from search import *
from audit111 import proof
from replay119 import selected
from pathlib import Path
C100=next(ROOT.parent.glob('chem_astra100_*/release/submission.npz'))
C98=next(ROOT.parent.glob('chem_astra_gpu102_*/inputs/shl11.npz'))
def gate():
    rows=selected()
    best=min(rows,key=lambda a:a['e2_mHa'])
    t0=json.loads(next(Path('checkpoints').glob('*trust_extra.json')).read_text())
    tr0=t0['trace']
    assert len(tr0)==13 and tr0[-1]['attempts']==156
    delta=tr0[-5]['e2_mHa']-tr0[-1]['e2_mHa']
    assert all(v['eta']==tr0[-1]['eta'] for v in tr0)
    assert len(rows)==36 and (best['e2_mHa']>19.5 or (best['e2_mHa']>17.5 and abs(delta)<.01))
    raw=json.loads(Path('replay_continuous.json').read_text())
    assert len(raw['checks'])==36 and {r['sha256'] for r in raw['checks']}=={r['sha256'] for r in rows}
    assert not any(json.loads(f.read_text())['e2_mHa']<=16.5 and json.loads(f.read_text())['lambda_eff']<=47.05
                   for f in Path('checkpoints').glob('*.json'))
    save('gate.json',dict(decision='KILL',basis='operational plateau below 0.01 mHa over the final 48 LM attempts at fixed penalty; no global bound',gain_last48_mHa=delta,best=min(r['e2_mHa'] for r in rows),count=len(rows),time=time.time()))
    for folder in ('checks','runs','exports'):Path(folder).mkdir(exist_ok=True)
    assert sha(C100)=='5556476401824e1a440e97cc3e8c0da11ebdc7808955be4f6a6d89624369d292'
    assert sha(C98)=='cc2b3222cff149f381699ee5c2395b902ff137e365c7cb2e22d5b5dae7ad8fbf'
def load_file(file):
    with np.load(file) as z:
        w=z['W']
        return z['angle_words'].astype('u1'),np.ascontiguousarray(z['tree_edges'],dtype='i8'),w,z['H2_I']-w.sum(1)
def carrier(q):
    v=((q>>5)^(q>>6))&1
    assert np.all(v==v[np.arange(len(v))//16*16][:,np.arange(75)%5])
    return v<<6
def price(m):
    return m['e2_mHa']+.2*max(0,m['e1_mHa']-19.8)+15*max(m['e1_mHa']-19.959,0)+40*max(0,m['lambda_eff']-46.94495)
def green(m):
    return m['e2_mHa']<=19.96 and m['e1_mHa']<=19.96 and m['lambda_eff']<=46.945 and m['E_gap']>3.914898
def record(name,x,q,w,o,layout,**extra):
    ranks=audit(q)
    assert ranks['pure_columns']==75 and ranks['same_lane_carriers']
    masks=proof(q)
    terminals=[j for j in range(1,15) if ranks['M16'][j]<=16 and masks[j]['all_raw_zero']]
    for j,m in layout.items():
        assert ranks['M16'][j]<=m
        if m==16:assert j in terminals
    rec=re.screen(x,q,x.e,w,o)
    path=export(name,q,x.e,w,o)
    data=dict(name=name,ranks=ranks['M16'],terminals=terminals,layout=layout,passed=bool(green(rec)),
              sha256=sha(path),words_sha256=hashlib.sha256(q.tobytes()).hexdigest(),**rec,**extra)
    save(path.with_suffix('.json'),data)
    log('trial119',**data,**stats())
    assert peak()<850000000
    return data
def fit(name,x,q,w,o,layout,params):
    rows=[]
    for i,(iters,alpha,eta,cut) in enumerate(params):
        w,o,st=co.fit(x,q,w,o,iters,alpha,eta,cut)
        m=record(name+'_'+str(i),x,q,w,o,layout,solver=st)
        rows.append((m,w,o))
        if i>=1 and green(m):break
        if i>=1 and m['e2_mHa']>21.5:break
    return min(rows,key=lambda a:(not green(a[0]),price(a[0])))
def tune100(p):
    q,e,w,o=load_file(C100)
    x=re.rawmodel(e)
    if not Path('checks/import100.json').exists():rec=record('import100',x,q,w,o,N1,source=sha(C100))
    frozen=q.copy()
    # Full coupled normalization correction at fixed #100 words.
    if Path('checks/fixed100_2.json').exists():
        m=min([json.loads(f.read_text()) for f in Path('checks').glob('fixed100_*.json')],key=price)
        _,_,w,o=load_file(Path('checks')/(m['name']+'.npz'))
    else:
        m,w,o=fit('fixed100',x,q,w,o,N1,[(350,9.,1.1e-6,.01985),(480,19.,1.6e-6,.01990),(520,30.,2.8e-6,.01990)])
    for i in range(3):
        y=co.tensor(co.decode(q[N:],e),w)
        H=x.base-full(o.ravel()@y)
        q[:N],_=anneal(q[:N],e,H,mask(N1),119+i,90)
        z=Grid(p,q[N:],w,e)
        z.forbid[:,gpu(mask(N1),t.bool)]=True
        z.canonical=True
        z.carrier119=gpu(carrier(q)[N:])
        change=[]
        for j in range(5):
            n,im=z.sweep((j+i)%2==1)
            change.append([n,im])
            if j and not n and not change[-2][0]:break
        q[N:]=(cpu(z.q).round().astype(int)%128).astype('u1')
        w=cpu(z.w)
        del z
        assert np.array_equal(q[:,15:],frozen[:,15:])
        assert np.array_equal(carrier(q),carrier(frozen))
        log('free_edits',cycle=i,count=int((q!=frozen).sum()),moves=change)
        m,w,o=fit(f'leaders{i}',x,q,w,o,N1,[(320,9.,.37e-6,.01983),(390,20.,.50e-6,.01990),(420,32.,1.3e-6,.01990)])
        if green(m) and i>=1:break
    return q,e,w,o
def prefix(p,src,rank,seed):
    # Cost the free B1,B2 pair. Strip the known common sign carrier for
    # coding, then restore it. All higher transition words remain intact.
    q,e,w,o=src
    x=re.rawmodel(e)
    offset=carrier(q)
    g,h=costs(Grid(p,q[N:],w,e),q[:N],o)
    C=cost(q^offset,g,h)*float(4e6*STEP**2)
    C[:N]*=.14
    part=Part(1,3,rank,seed,C,True)
    ix=rngs(len(q));rng=np.random.default_rng(seed)
    part.seed(q^offset,ix,rng)
    for _ in range(4):part.retag(ix,rng)
    words,val=part.trace(ix,32)
    new=q.copy();new[:,part.sl]=words^offset[:,part.sl]
    layout={2:rank,**N1}
    name=f'prefix{rank}_{seed}'
    m=record(name,x,new,w,o,layout,projected_penalty=float(sum(val)))
    if m['e2_mHa']<26:fit(name,x,new,w,o,layout,[(220,3.,1e-6,.01980),(320,12.,1.5e-6,.01988)])
def fresh(p,name,layout,seed):
    q,e,w,o=load_file(C98)
    q=gauge(q,e)
    g,h=costs(Grid(p,q[N:],w,e),q[:N],o)
    q,e,g,h=arrange(q,e,g,h,layout,seed,5400,.15,.96,ex=.67,omit=True)
    q,w,take,parts=generate(q,e,w,g,h,layout,seed,True,rounds=5,tries=1,K=32,one=.15)
    x=re.rawmodel(e)
    m=record(name+'_project',x,q,w,o,layout,seed=seed)
    del parts
    flush()
    for i in range(2):
        u=co.decode(q[N:],e).reshape(*w.shape[:2],N)
        z=covariance(u,w,w.shape[-1],p.target,5)
        w=.18*w+.82*z
        y=co.tensor(u,w)
        H=x.base-full(o.ravel()@y)
        q[:N],_=anneal(q[:N],e,H,mask(layout),seed+i,35)
        w,o=co.gap_retract(x,y,w,o)
        w,o=rotate(w,o,55)
        if i==0:record(name+'_refit',x,q,w,o,layout)
    fit(name,x,q,w,o,layout,[(210,2.,9e-7,.01978),(300,10.,1.6e-6,.01985),(410,24.,3e-6,.01988)])
def main():
    gate()
    os.environ['COUPLED_GPU']='1'
    compiled()
    p=Problem()
    q,e,w,o=load_file(C98)
    if not Path('checks/grid98.json').exists():record('grid98',re.rawmodel(e),q,w,o,{},source=sha(C98))
    src=tune100(p)
    flush()
    for rank in [20,16]:
        prefix(p,src,rank,119)
        flush()
    for name,layout,seed in [('seven16',{j:16 for j in range(2,15,2)},1379),
        ('five16',{2:20,3:20,4:20,6:16,8:16,10:16,12:16,14:16},966),
        ('four16',{3:20,4:20,5:20,6:20,8:16,10:16,12:16,14:16},2103),
        ('full10',F10,9805)]:
        fresh(p,name,layout,seed)
        flush()
if __name__=='__main__':
    start()
    try:main()
    finally:finish()



