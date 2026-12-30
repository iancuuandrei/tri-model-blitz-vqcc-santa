# SPDX-License-Identifier: Apache-2.0
"""Isolated discrete fits on components of the locked transition graph."""
from recover92 import *
from reopen92 import gradient,local_near
from codes92 import om,gauge,project85,localproof
from pairs92 import offsets
from prefix92 import polish_one as pairs
import weights92
import sym85 as sym
import gzip
def roots(components):
    # Route each 2-node component independently through the exact shared XOR.
    def common(cur,target,H,head):
        chunks=[];p=head
        for size in components:
            end=p+5*size
            total=np.zeros((len(cur),5,64))
            for j in range(p,end,5):
                sl=slice(j,j+5)
                cost=bank.angle_costs(target[:,sl],H[:,sl])
                total+=np.take_along_axis(cost,(cur[:,sl,None]&63)^np.arange(64),axis=2)
            v=total.argmin(2)
            chunks.extend(bank.physical((cur[:,j:j+5]&63)^v,cur[:,j:j+5]) for j in range(p,end,5))
            p=end
        assert p==75
        return np.hstack(chunks)
    weights92.common_words=common
def verify_code(q,m):
    for k in m['locks']:
        a,b=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
        if m['kind']=='omega': bank.materialize(bank.pack5(a^b),np.asarray(m['code']['P'],'u1'),12)
        else: localproof(a,b,m['code'])
def emit(q,m,dest):
    rec=[]
    import sym87
    for k in m['locks']:
        a,b=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
        if m['kind']=='local':
            ops,row=localproof(a,b,m['code'])
            row.update(nq=row['q'],checked=row['directed'],killed=len(row['mutations']))
        else:
            bank.materialize(bank.pack5(a^b),np.asarray(m['code']['P'],'u1'),12)
            best=None
            for seed in [80,85,93,191,210]:
                op,info=sym.compile80(a,b,seed=seed,beam=96)
                if best is None or info['ccx']<best[0]:best=info['ccx'],op,info
                if best[0]<=183:break
            ccx,ops,info=best
            row=sym.verify_trace(ops,a,b)
            assert row['ccx']==ccx
            row.update(z_pow=0,phase_all_outcomes=True,**{v:info[v] for v in ['m','L','evictions','solver','seed']})
        f=dest/f'B{k}.json.gz'
        f.write_bytes(gzip.compress(json.dumps(dict(k=k,ops=ops),separators=(',',':'),default=js).encode(),mtime=0))
        assert json.loads(gzip.decompress(f.read_bytes()))['ops']==[list(t) for t in ops]
        assert row['nq']<=128 and row['checked']==2946 and row['killed']>=6
        row.update(k=k,proof=f.name,trace_sha256=digest(f))
        rec.append(row)
    return rec
def reset_offsets(x,q,w,o):
    # Rebuild a density in the current W frame, then retract to the physical gap.
    y=tensor(decode(q[N:],x.e),w)
    o0,d=x.offsets(y,w,start=pack(1.5*np.eye(N)))
    w,o=gap_retract(x,y,w,o0)
    return rotate(w,o,iters=300)
def reopen(x,q,w,o,m,alpha,idx):
    g,H=gradient(x,q,w,o,alpha)
    result=q.copy();edits=[]
    for k in m['locks']:
        sl=slice(5*k-5,5*k+5)
        cur=q[:,sl].reshape(len(q),2,5)
        h=np.ascontiguousarray(H[:,sl].reshape(cur.shape))
        t=np.ascontiguousarray((bank.signed(cur)-(g[:,sl].reshape(cur.shape)/(2.45*h+1e-20)).clip(-4,4)).clip(-32,31))
        if m['kind']=='local':out=local_near(cur,t,h,dict(m,depth=1))
        else:out=project85(cur,h,np.array(m['code']['P'],'u1'),False,initial=cur,target=t,trials=3,seed=192+idx)
        result[:,sl]=out.reshape(len(q),-1)
        edits.append(int(np.count_nonzero((cur[:,0]^cur[:,1])!=(out[:,0]^out[:,1]))))
    return result,edits
def run(x,name,mode):
    root=HERE/'runs'/name; prep=HERE/'prep'/name
    m=json.loads((prep/'meta.json').read_text())
    adjacent='locks' not in m
    if adjacent:
        m['locks']=[13,14]
        nodes=[3]
    else:nodes=[2]*m['depth']
    roots(nodes)
    start=15-sum(nodes)
    meta=dict(m,depth=14-start)
    if mode in ('main','reset','guide'):
        src=root/'grid.npz'
        assert digest(src)==json.loads((root/'report.json').read_text())['grid_sha256']
        with np.load(src) as z:q,w,o,x.e=z['q'],z['w'],z['o'],z['e']
        if mode=='guide':
            src=prep/'seed.npz'
            with np.load(src) as z:q,w,o=z['q'],z['guide'],z['go']
    else:
        phase,count=mode.split('-')
        prev=phase if count=='1' else phase+'-'+str(int(count)-1)
        src=root/prev/'table.npz'
        with np.load(src) as z:q,w,x.e=z['angle_words'],z['W'],z['tree_edges'];o=z['H2_I']-w.sum(1)
    dest=root/mode;assert not dest.exists() or not list(dest.iterdir());dest.mkdir(exist_ok=True)
    t0=clock();trace=[]
    def record(label,**kw):
        trace.append(dict(step=label,elapsed=clock()-t0,**kw,**diagnostics(x,q,w,o)))
        print(name,mode,label,'elapsed',round(clock()-t0,2),'rss',peak_rss(),flush=True)
    def replant():
        v=om.replant(q,x.e,gauge(len(q)))
        assert np.array_equal(v[:,start*5:],q[:,start*5:])
        return v
    def polish(num):
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N],_=free_one(h,q[:N],x.e,start*5,num)
        return polish_one_shared(x,q,w,o,start)
    q=replant()
    if mode=='reset':
        w,o=reset_offsets(x,q,w,o)
        record('fresh_offsets')
    if mode in ('main','guide','reset'):
        q=polish(12)
        plan=[(94,.15,2.e-6,9),(104,.34,2.e-6,0)]
    else:
        i=int(count)
        plan=[(116,.074,1.05e-6,13),(160,.56,1.65e-6,0)]
        if i>=3:plan=[(105,.06,.8e-6,15),(180,.64,1.25e-6,0)]
        if not adjacent:
            q,edits=reopen(x,q,w,o,m,.032,i)
            w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
            record('reopen',delta_counts=edits)
        q,take=refine(x,q,w,o,meta,11,.026)
        record('legal_edits',accepted=take)
    for num,alpha,eta,rounds in plan:
        w,o,rec=fit(x,q,w,o,num,alpha,eta,.01922 if rounds else .01939)
        record('refit',solver=rec)
        if rounds:
            q,take=refine(x,q,w,o,meta,rounds,.031)
            record('legal_edits',accepted=take)
    w,o=rotate(w,o,iters=350)
    q=polish(10)
    q=replant()
    if trace[-1]['e2_mHa']<21.5 and trace[-1]['lambda_eff']<=46.935:
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N],_,_=pairs(h,q[:N],x.e,start*5,4)
        q=replant()
        o=offsets(x,q,w,o)
    record('done')
    f=dest/'table.npz'
    store(x,q,w,o,f)
    proof=emit(q,m,dest)
    info=dict(name=name,mode=mode,locks=m['locks'],trace=trace,proof=proof,source_sha256=digest(src),
        table_sha256=digest(f),stage_wall_s=clock()-t0,process=cpu_info())
    savejson(dest/'recovery.json',info)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True)
    return json.loads(f.with_suffix('.cpu.json').read_text())
if __name__=='__main__':
    x=Raw()
    for arg in sys.argv[1:]:
        name,mode=arg.split('/')
        run(x,name,mode)

