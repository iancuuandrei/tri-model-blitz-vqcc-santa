# SPDX-License-Identifier: Apache-2.0
"""J=5 word-specific symbolic compilation. Every replacement runs both checkers."""
from schedule96 import *
import council96 as c
from receipt92 import checkenv,cpu_info,savejson
from orientation import planted_shift,pure
from hybrid96 import bank,masks,localproof
def attest(ops,a,b):
    assert not any(t[0] in ('CCZ','CCZ_IF','Z_POW') for t in ops)
    return sym85.verify_trace(ops,a,b)['ccx']
def followers(q,k,m,deep):
    # Apply the council terminal and deferred 3/4/5 schedules at the observed rank.
    c.aw=q
    x,y=col.ends(q,k)
    X,idx,fan=f.coeffs(x,y)
    assert len(idx)==m
    best=None
    def add(ops,st,method,**extra):
        nonlocal best
        cost=attest(ops,x,y)
        if best is None or cost<best[0]:best=(cost,ops,dict(method=method,**extra,ccx=cost,hi=st.get('hi'),lo=st.get('lo'),W=st.get('W')))
    if m in (20,22):
        perms=list(itertools.permutations(range(4)))
        for perm in perms[:(12 if deep else 2)]:
            found=c.hunt4(k,perm)
            if not found:continue
            for join in (1,0):
                for seed in range(89,93 if join else 91):
                    try:
                        op,st=c.b4cache(*found,k,perm,seed,join)
                        add(op,st,'terminal_345',seed=seed,join=join,perm=list(perm),late=found,stages=st['late_writes'],T=st['tail_functional'])
                        break
                    except (ValueError,TypeError,StopIteration,AssertionError,IndexError):continue
                if best:break
            if best:break
        if best:return best
        for n in range(8):
            try:
                head=f.front(X,fan,1 if n<4 else 0,89+n)
                tail=f.group(X,f.G555[2],fan,12 if m==22 else 8,891+n)
                tail['late']=min(range(5),key=lambda j:sum((p[1]|p[2])>>j&1 for p in tail['pairs']))
                ops,st=f.assemble(x,y,head+[tail],k,94+n,True)
                add(ops,st,'joined_555',trial=n)
            except (ValueError,AssertionError,StopIteration):continue
            if best:break
    for i in range(4 if deep or not best else 0):
        try:
            groups=f.search(x,y,f.G555 if m>=20 else f.G87,82+i,16,3)
            ops,st=f.assemble(x,y,groups,k,590+i,True)
            add(ops,st,'split_555' if m>=20 else 'split_87',trial=i)
        except (ValueError,AssertionError,StopIteration):continue
        if best:break
    if not best:
        op,st=sym85.compile80(x,y,seed=80,beam=96)
        add(op,st,'planes80')
    return best
def stronger_leader(q,k,prior,deep):
    x,y=col.ends(q,k)
    c.aw=q
    front=prior['opts'][:4]
    p=planes(q,k,front)
    if not k:
        for sched in [[374,12,8,68,47500000,27,17],[294,11,8,69,32500000,27,17]][:2 if deep else 1]:
            seed,n,anc,start,lim,pool,cut=sched
            c.prep38=lambda _:((p,controls(1473)),dict(sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,prefix_start=start,budget=lim,pairs_cached=p,verify=False,pool=pool,cut=cut,hop=None))
            try:
                res,tries=c.b0_tuned(trials=range(5))
                if 'chosen' in res:
                    ops,st=res['chosen']
                    yield ops,dict(method='preserved_anchors',front=front,sched=sched,trials=tries)
            except (AssertionError,ValueError,KeyError,StopIteration,IndexError,TypeError):continue
    else:
        raw=col.dbits(x^y)
        base=c.highbase(3,{17+i*7:v for i,v in enumerate(controls(len(q)))},184)
        for i in range(4 if deep else 1):
            try:
                ordered=c.order_pairs(p[0],len(base),[c.projected(v,184) for v in base.values()],12,592+17*i)
                ev,st=c.b1cache(ordered,base,raw,k,1098+17*i,92,12)
                ops,st=c.emit38(k,raw,base,ev,st)
                yield ops,dict(method='terminal_38',front=front,trial=i,T=st['tail_functional'],high=st['high'])
            except (AssertionError,ValueError,KeyError,StopIteration,IndexError,TypeError):continue
def compile_batch(q,k,dest,mode,deep=False):
    x,y=col.ends(q,k)
    n=dest/f'B{k:02d}.json.gz'
    if mode=='local':
        ops,meta=localproof(x,y,dict(masks=masks(80,8).tolist(),d=80,L=8))
        ops=[('CZ' if t[0]=='CZ_IF' else t[0],*t[1:]) for t in ops]
        details=dict(method='local_80',m=None,L=8,d=80)
    elif mode=='omega':
        assert np.array_equal(col.gd(x),col.gd(y))
        bank.materialize(bank.pack5(x^y),bank.output_basis(16,87),12)
        best=None
        for seed in [80,85,93,191,210]:
            ops,st=sym85.compile80(x,y,seed=seed,beam=96)
            ccx=attest(ops,x,y)
            if best is None or ccx<best[0]:best=ccx,ops,st
            if best[0]<=183:break
        _,ops,st=best
        details=dict(method='omega_12',seed=st['seed'],m=st['m'],L=st['L'])
    elif mode:
        _,ops,details=followers(q,k,int(mode),deep)
        details.update(m=int(mode),L=15)
    else:
        row=emit_leader(q,k,n,deep)
        row.update(method='leader38',fb=0)
        if row['ccx']>(270 if k else 281) and (deep or k<2):
            for ops,better in stronger_leader(q,k,row,deep):
                ccx=attest(ops,x,y)
                if ccx<row['ccx']:
                    row=dict(verify(ops,x,y,n),k=k,fb=0,m=30,**better)
                    if ccx<=(270 if k else 281):break
        return row
    r=verify(ops,x,y,n)
    if 'ccx' in details:assert r['ccx']==details['ccx']
    return dict({**r,**details},k=k,fb=0)
def compile_full(path,deep=False):
    checkenv()
    p=Path(path).resolve()
    assert p.is_relative_to(D)
    rc=json.loads(p.with_suffix('.cpu.json').read_text())
    assert rc['sha256']==sha(p) and rc['passes']
    q=np.load(p)['angle_words'];pure(q)
    arms=json.loads((p.parent/'config.json').read_text())['batches']
    dest=p.parent/('deep' if deep else 'proof')
    dest.mkdir(exist_ok=True)
    rows=[]
    for k in range(15):
        fpath=dest/f'B{k:02d}.json'
        if fpath.exists():
            row=json.loads(fpath.read_text())
            assert row['qhash']==hashlib.sha256(q.tobytes()).hexdigest() and sha(D/row['trace'])==row['sha256']
        else:
            row=compile_batch(q,k,dest,arms.get(str(k)),deep)
            row['qhash']=hashlib.sha256(q.tobytes()).hexdigest()
            savejson(fpath,row)
        print(k,row['method'],row['ccx'],row['nq'],row['killed'],peak_rss(),flush=True)
        rows.append(row)
    report=total(rows,q)
    report.update(process=cpu_info(),shape=[11,127,37],Q=405,T_nl=6439,walk=6439+2*report['ccx'],J=5)
    savejson(dest/'proof.json',report)
    print(p,report['ccx'],report['checked'],report['killed'],flush=True)
if __name__=='__main__':compile_full(sys.argv[1],'--deep' in sys.argv)

