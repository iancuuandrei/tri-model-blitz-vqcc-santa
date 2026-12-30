# SPDX-License-Identifier: Apache-2.0
"""#123. Greedy independent tree rotations plus cherry matching, long gradual locking and grid relaxation."""
from treesearch import *
from discrete import Grid,Lock,load
from fine4 import lock_batch
import stage_lm
import coupled as co
import recover as re
from table import gauge,export
P106=ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'exports'/'15_95_29_margin.npz'
P111=ROOT.parent/'chem_v9_111_gpu_15x95_deepfollowers_and_24x63'/'exports'/'15_95_29_F03_target_retag_three181_1.npz'
def refined(p,u,w,o,tag):
    assert sha(P106)=='7cc996d40002f09a73468bf49609409c58b189c94b40ec643f9059f5100278ae'
    with np.load(P106) as a:old=tree(a['tree_edges'])
    roots=[old,cluster(u,w)]
    obj=Profile(u,w,o,p.chem)
    obj.add([z for x in roots for z in splits(x)])
    def raw(x):return np.sum([obj.cost[k] for k in splits(x)],0)
    base=raw(old)
    coef=np.array([.11,.065,.09,.19,.17,.35,.025])/base
    def val(x):return raw(x)@coef
    def leafpair(x):
        return isinstance(x,tuple) and all(isinstance(z,int) for z in x)
    def replace(x,d):
        if x in d:return d[x]
        return x if isinstance(x,int) else (replace(x[0],d),replace(x[1],d))
    # Evaluate a non-local leaf exchange by repricing every ancestor it changes.
    # Shortlist using just the two new bottom splits.
    def align_pairs(x):
        pairs=[z for z in nodes(x) if leafpair(z)]
        opts=[]
        for i,(a,b) in enumerate(pairs):
            for c,d in pairs[:i]:
                opts.extend([{(a,b):(a,c),(c,d):(b,d)},{(a,b):(a,d),(c,d):(b,c)}])
        obj.add([k for perm in opts for y in perm.values() for k in splits(y)])
        def gain(perm):return sum(val(k)-val(v) for k,v in perm.items())
        opts=sorted(opts,key=gain,reverse=True)[:42]
        zs=[replace(x,d) for d in opts]+[x]
        obj.add([k for z in zs for k in splits(z)])
        return min(zs,key=val)
    def improve(x):
        for j in range(20):
            opts=list(propose(x))
            obj.add([k for a,z in opts for k in splits(z)])
            changed={}
            for a,z in opts:
                gain=val(a)-val(z)
                if gain>changed.get(a,(0,None))[0]+1e-10:changed[a]=(gain,z)
            def dp(a):
                if isinstance(a,int):return 0.,a
                l,r=map(dp,a)
                return max((l[0]+r[0],(l[1],r[1])),changed.get(a,(0,a)),key=lambda z:z[0])
            gain,z=dp(x)
            if j%3==0 or gain<1e-10:z=align_pairs(z)
            if val(z)>=val(x)-1.e-10:break
            x=z
        return x
    candidates=[old]+list(map(improve,roots))
    win=min(candidates,key=val)
    ed=edges(win)
    assert np.max(abs(dm.reconstruct_u_vectors(angles(u.reshape(-1,N),ed)/np.pi,ed)-u.reshape(-1,N)))<2e-12
    data=dict(ref106=sha(P106),ref111=sha(P111),scores=[float(val(x)) for x in candidates],
              projected=[(raw(x)/base).tolist() for x in candidates],edits=len(set(splits(win))-set(splits(old))),tested=len(obj.cost))
    log('tree123',tag=tag,**data)
    save('runs/'+tag+'.tree.json',dict(edges=ed.tolist(),**data))
    return ed
def schedule(n):
    counts=[]
    for end,steps in zip((332,1072,3462,11182,25008,n),(240,248,248,248,60,100)):
        start=counts[-1] if counts else 20
        for c in np.rint(np.geomspace(start,end,steps+1)[1:]).astype(int):
            counts.append(max(int(c),counts[-1]+1 if counts else 20))
        assert counts[-1]==end
    return counts
def run(p,tag,source=None):
    if source:
        with np.load(source) as a:u,w,o=a['U'],a['W'],a['H2_I']
    else:u,w,o=load_wave(15)
    zero=clock()
    path=ROOT/'runs'/f'{tag}.npz'
    ed=np.array(json.loads(Path('runs/'+tag+'.tree.json').read_text())['edges']) if path.exists() else refined(p,u,w,o,tag)
    flush()
    job=Lock(p,ed,u,w,9.8e-7)
    job.eps=6e-5
    start=0
    if path.exists():
        with np.load(path) as a:
            assert np.array_equal(a['edges'],ed)
            job.x=job.join(gpu(a['theta']),gpu(a['w']))
            job.active=gpu(a['active'],t.bool)
            start=int(a['stage'])
    else:log('continuous',tag=tag,**job.measure(),**stats())
    counts=schedule(job.nu)
    for j,target in enumerate(counts,1):
        if j<=start:continue
        if j<1144:
            job.lock(target,j)
        else:
            # One unrestricted word per packet. Round the final active set with #113.
            th,w=job.state()
            inactive=~cpu(job.active)
            new,q=lock_batch(th,inactive,64*np.floor((np.rint(th/STEP)+32)/64),cpu(job.h),[0]*14,7,1,np.random.default_rng(123))
            th[~inactive]=q[~inactive]*STEP
            job.x=job.join(gpu(th),gpu(w))
            job.active.zero_()
            job.guide.zero_()
            assert new.all()
        iters=148 if j<=48 else 114 if j<=984 else 80
        job.solve(iters if j<1144 else 610)
        if j in (1,48,120,190,240,310,385,450,518,590,660,730,800,863,918,984,1044,1100,1143):
            job.polish(4,86)
        if j in (240,488,736,984,1044):
            th,weights=job.split(job.x)
            ml=stage_lm.StageLM(p.target,ed,th.reshape(job.r,job.b,75),weights,(~job.active).reshape(job.r,job.b,75),damping=.00025)
            update=ml.step(cg=16)
            log('stage113',j=j,**update,**stats())
            job.x=job.join(ml.theta,ml.w)
            del ml
            flush()
        if Path("halt").exists() or j%40==0 or j in (1,1144,240,488,736,984,1044):
            job.checkpoint(tag,j)
            if j in (240,488,736,984,1044):job.checkpoint(tag+str(j),j)
            log('lock123',tag=tag,j=j,locked=target,elapsed=clock()-zero,it=job.it,lm=job.lm,**job.measure(),**stats())
            assert peak()<850000000
            if Path('halt').exists():raise SystemExit(4)
    del job
    flush()
    grid=Grid(p,*load(tag))
    grid.descent(tag+'grid',6)
    del grid
    flush()
    recov(p,tag)
def recov(p,tag):
    q,w,e=load(tag+'gridfinal')
    raw=re.rawmodel(e)
    q=gauge(q.astype('u1'),e)
    Q,W,O=re.onebody(raw,q,w,e,.095,210,123)
    for j,(count,alpha,eta,cut) in enumerate([(380,6.,1.e-6,.01918),(520,18.,1.25e-6,.01929),(530,32.,1.95e-6,.01936),(510,34.,3.2e-6,.01938)]):
        W,O,st=co.fit(raw,Q,W,O,count,alpha,eta,cut)
        m=re.screen(raw,Q,e,W,O)
        path=export(tag+'_base'+str(j),Q,e,W,O)
        log('endpoint',name=path.stem,sha256=sha(path),**m,**stats())
        if m['lambda_eff']<46.935 and m['e1_mHa']<19.5:break
if __name__=='__main__':
    start()
    try: run(Problem(),*sys.argv[1:])
    finally:finish()


