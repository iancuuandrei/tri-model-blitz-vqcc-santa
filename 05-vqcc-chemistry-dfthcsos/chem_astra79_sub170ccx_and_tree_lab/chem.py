"""Matched, fixed-weight comparisons. Uses original reference.py + dfthc_math.py."""
from synth import *
from grid import csvsave
from full_colors import test
from search import metrics
import gc
def official_raw():
    pins=json.load(open('source_hashes.json'))
    for f in [dm.__file__,ref.__file__,ref.PACKAGED_FIXED_SHIFTS,ref.PACKAGED_FCIDUMP]:
        assert sha(f)==pins[str(f)]
    for name,val in json.load(open('cache/hashes.json')).items():assert val==sha('cache/'+name)
    raw=dict(np.load('cache/meta.npz'))
    for k in ['electrons','ecore','orbitals']:raw[k]=raw[k].item()
    raw['tei']=np.load('cache/tei.npy',mmap_mode='r')
    return raw
def official(q,e,w,o,raw):
    s,b=shifts()
    v=dm.evaluate_dfthc_angle_words(q,w,o,s,b,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    return {k:float(x) if k!='gap_in_domain' else bool(x) for k,x in v.items()}
def widths(q):
    pp=[payload(y) for y in np.split(q,15,axis=1)]
    return [rank(x^y) for x,y in zip(pp,pp[1:])]
def gauge_check(q,e):
    n=len(q)
    g=high_label((n+7)//8,5)[np.arange(n)//8]
    planted=plant(q,e,g)
    g16=high_label((n+15)//16,5)[np.arange(n)//16]
    w16=plant(q,e,g16)
    return dict(pre=widths(q),post8=widths(planted),post16=widths(w16),
        payload_changes=int(np.count_nonzero((planted^q)&63)),
        payload_changes16=int(np.count_nonzero((w16^q)&63)),
        structural_safety=test(e).reshape(15,5).sum(1).tolist())
def label(m=10):
    # A common P for every transition in the chain, chosen prior to scoring.
    rng=np.random.default_rng(7955+m)
    a=rng.integers(1,1<<m,size=(5,6),dtype='u2')
    for j in range(5):
        a[j,0]=1<<j
        if j+5<m:a[j,1]=1<<(j+5)
    return a
def lut(p):
    return np.bitwise_xor.reduce((((np.arange(64)[:,None]>>np.arange(6))&1)[None,:,:]*p[:,None,:]).astype('u2'),axis=2)
def project(q,prices,L,r,goal=None,rad=5):
    q=np.ascontiguousarray(q,'u1'); h=np.ascontiguousarray(prices,'f8');g=np.zeros_like(h)
    n,m=q.shape
    L=np.ascontiguousarray(L,'u2')
    cost=np.empty((n,1<<r))
    new=np.empty_like(q)
    if goal is not None:goal=np.ascontiguousarray(goal,'u2')
    f=ct.CDLL(str(HERE/'trellis.dll')).project
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*7+[ct.c_int,ct.c_double];f.restype=ct.c_int
    code=f(n,m,r,q.ctypes.data,g.ctypes.data,h.ctypes.data,L.ctypes.data,cost.ctypes.data,
        None if goal is None else goal.ctypes.data,new.ctypes.data,rad,0.)
    if code or (goal is None and np.max(cost)>1.e90):
        assert rad<63;return project(q,prices,L,r,goal,63)
    if goal is None:return cost
    assert np.array_equal(np.bitwise_xor.reduce(L[np.arange(5),new&63],axis=1),goal)
    return new
def chain(q,e,curv,r,start=1):
    """Minimize a common per-row syndrome + learned high-bank labels for k >= start.
    No overlapping-pair conflicts. The whole suffix obeys all adjacent constraints.
    """
    n=len(q);p=label(r);L=lut(p);R=1<<r
    cost=np.empty((15-start,n,R),'f4')
    ids=np.arange(n);bank=ids//16;grid=np.arange(R,dtype='u2')
    for k in range(start,15):
        sl=slice(5*k,5*k+5)
        cost[k-start]=project(q[:,sl],curv[:,sl],L,r)
    goals=np.zeros((len(cost),bank[-1]+1),dtype='u2')
    def anchor():
        z=np.zeros((n,R),'f8')
        for a,b in zip(cost,goals):
            z+=a[ids[:,None],grid^b[bank,None]]
        return z.argmin(1).astype('u2'),float(z.min(1).sum())
    base,v=anchor();history=[v]
    for _ in range(3):
        for a,b in zip(cost,goals):
            x=a[ids[:,None],grid^base[:,None]]
            g=np.add.reduceat(x,np.arange(0,n,16),axis=0,dtype='f8')
            b[:]=g.argmin(1)
        base,v=anchor();history.append(v)
        if history[-1]>=history[-2]-1.e-12:break
    del cost
    out=q.copy()
    for k in range(start,15):
        sl=slice(5*k,5*k+5)
        out[:,sl]=project(q[:,sl],curv[:,sl],L,r,base^goals[k-start,bank])
    assert np.all(np.asarray(widths(out))[start:]<=30-r)
    return out,dict(P=p,common=base,label_bank=goals,loss=np.asarray(history),first_anchor=start)
def evaluate(c,tag,q,e,w,o,ec,raw,r=0,controls=None):
    gg=gauge_check(q,e)
    if test(e).all():
        assert gg['payload_changes']==gg['payload_changes16']==0 and gg['post8']==gg['post16']==gg['pre']
    fname=f'tests/{c}_{tag}_r{r}.npz'
    np.savez(fname,angle_words=q,tree_edges=e,W=w,o=o,**(controls or {}))
    v=official(q,e,w,o,raw)
    e2val=1000*v['error_2'];e1val=1000*v['error_1']
    local=e2(decode(q[76:],e),w)
    assert abs(e2val-local)<2.e-8
    ph=plant(q,e,high_label((len(q)+7)//8,5)[np.arange(len(q))//8])
    if r or tag in ('tree_min_q','tree_max_followers'):
        actual=official(ph,e,w,o,raw)
        assert abs(actual['error_2']-v['error_2'])<1.e-10 and abs(actual['error_1']-v['error_1'])<1.e-10
    else:actual=None
    ok=v['gap_in_domain'] and v['E_gap']>3.914898 and v['Lambda']>49 and max(e1val,e2val)<=20
    rec=dict(case=c,tag=tag,r=r,e1_mHa=e1val,e2_mHa=e2val,ec_mHa=ec,extra_mHa=math.sqrt(max(0.,e2val**2-ec**2)),
        lambda_eff=v['lambda_eff'],gap=v['E_gap'],chem_pass=ok,
        safe_edges=sum(gg['structural_safety']),safe_transitions=sum(a==b==5 for a,b in zip(gg['structural_safety'],gg['structural_safety'][1:])),
        changes=gg['payload_changes'],count6=sum(x<=24 for x in gg['post8']),count8=sum(x<=22 for x in gg['post8']),count10=sum(x<=20 for x in gg['post8']),
        min_post=min(gg['post8']),max_post=max(gg['post8']),peak_rss=rss(),path=fname,sha256=sha(fname))
    save(f'results/{c}_{tag}_r{r}.json',dict(summary=rec,official=v,official_after_61=actual,gauge=gg,packed_e2_mHa=local))
    print(c,tag,r,round(e1val,5),round(e2val,5),gg['post8'],ok,rss(),flush=True)
    check()
    return rec
def continuous(c,raw):
    u,w,o,e,z=loadcase(c)
    h=h1(u,w,o);eig=np.linalg.eigh(h)[1].T
    s,b=shifts()
    v=dm.evaluate_dfthc_vectors(np.vstack([eig,u]),w,o,s,b,raw,energy_upper=ref.UPPER_ENERGY)
    save('results/'+c+'_continuous.json',v)
    val=v['error_2']*1000
    assert abs(e2(u,w)-val)<2.e-8
    return val
def run(c,raw,addrec):
    ec=continuous(c,raw)
    if c in ['R11B','B28']:
        for name in (['ref','2x6','2x7','1x8'] if c=='R11B' else ['ref']):
            d=np.load('inputs/'+c+'_'+name+'.npz')
            w=d['W'];o=d['H2_I']-w.sum(1)
            q,e=d['angle_words'],d['tree_edges']
            assert np.max(abs(decode(q[76:],e)-d['U'].reshape(-1,76)))<1.e-12
            addrec(evaluate(c,'released_'+name,q,e,w,o,ec,raw))
    u,w,o,_,_=loadcase(c)
    h=stiffness(u,w)
    stats={}
    for tag in ['balanced','skew','huffman','tree_min_q','tree_max_followers']:
        e=np.load('trees/'+c+'_'+tag+'.npy')
        stats[tag]=metrics(u,w,h,e)
        s=snap(u,e)
        v=decode(s,e)
        vals,vec=np.linalg.eigh(h1(v,w,o))
        one=snap(vec.T,e)
        q=plant(np.vstack([one,s]),e,np.zeros((len(s)+76,5),'u1'))
        addrec(evaluate(c,tag,q,e,w,o,ec,raw))
        if c in ['R11B','B28'] and tag in ['tree_max_followers','tree_min_q']:
            curv=np.r_[vals*vals,h][:,None]*(np.vstack([vec.T,u])**2@support(e).T)
            for r in [6,8,10]:
                qc,ctrl=chain(q,e,np.maximum(curv,1.e-14),r)
                addrec(evaluate(c,tag,qc,e,w,o,ec,raw,r,ctrl))
    save('results/'+c+'_trees.json',stats)
if __name__=='__main__':
    raw=official_raw();records=[];start=time.perf_counter()
    def addrec(row):
        records.append(row);csvsave('chemistry.csv',records)
    for c in ['R11B','B28','R11','R14']:run(c,raw,addrec)
    save('results/chem_run.json',dict(peak_rss=check(),n=len(records),seconds=time.perf_counter()-start))
