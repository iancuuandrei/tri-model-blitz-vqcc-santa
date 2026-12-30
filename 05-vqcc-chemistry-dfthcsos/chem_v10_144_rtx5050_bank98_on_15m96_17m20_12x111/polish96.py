# Modified by Astra #144 for dynamic shapes and bounded RTX search.
# SPDX-License-Identifier: Apache-2.0
"""Discrete sweeps with exact Gram acceptance and joint weight/offset recovery."""
from project96 import *
from grouped import bestblock,greedy,y_of
from physics import STEP,summary,active_offsets,absorb_one,one_grid,polish_one,soften,gap_retract,rotate
from fit96 import fit,Copies
import shutil
def proposal(q,g,h,spec,start,margin,conditional=False):
    n=len(q)
    x=q^OFF[start:start+n]
    new=x.copy()
    groups=[];free=np.ones(75,bool)
    base=bank.signed(x)
    for ch in spec:
        lo,hi,m=ch['start'],ch['stop'],ch['mode']
        s=slice(5*lo,5*hi);free[s]=False
        if type(m)==int and not conditional:
            T=np.array(ch['tags'][start:start+n],'u2')
            if m>=20 or hi-lo>2:
                new[:,s]=project_regular(x[:,s],g[:,s],h[:,s]*margin,ch,T,-1)
            else:
                P=np.array(ch['P']*2,'u2')
                new[:,s]=solve(x[:,s],g[:,s],h[:,s]*margin,P,30-m,goals=T[:,0],radius=3,floor=-1)[0]
            groups.append(list(range(s.start,s.stop)))
        else:
            # Try all 64 choices for a lane root with its incident deltas fixed.
            c=np.arange(64,dtype='u1')
            ids=np.arange(s.start,s.stop)
            for lane in range(5):
                jj=ids[lane::5]
                val=bank.signed(x[:,jj,None]^c)-base[:,jj,None]
                obj=(val*(g[:,jj,None]+h[:,jj,None]*val*margin)).sum(1)
                new[:,jj]=bank.physical(x[:,jj]^c[obj.argmin(1)][:,None],x[:,jj])
                groups.append(jj.tolist())
    a=np.flatnonzero(free)
    if len(a):
        movement=np.rint(-g[:,a]/np.maximum(2*margin*h[:,a],1.e-23)).clip(-2,2)
        new[:,a]=((base[:,a]+movement).clip(-32,31)%128).astype('u1')
        groups.extend([[i] for i in a])
    delta=bank.signed(new)-base
    gain=-delta*(g+h*delta)
    return new^OFF[start:start+n],np.stack([gain[:,j].sum(1) for j in groups],1),groups
def two(raw,q,w,spec,steps):
    q=q.copy()
    prev=None
    for j in range(steps):
        u,y,e,g,h=derivatives(raw,q[76:],w,raw.e)
        norm=np.vdot(e,e)
        if prev is not None:assert abs(prev-norm)<1e-10
        cond=j%3==2 or (j>1 and j%2==1 and any(z['mode'] in (16,18) for z in spec))
        trial,gain,groups=proposal(q[76:],g,h,spec,76,1.008 if j<6 else 1.0001,cond)
        idx,alt=bestblock(q[76:],trial,gain,groups,260)
        q[76:],changes,delta=greedy(q[76:],idx,alt,u,w,raw.e,y,e)
        prev=norm+delta
        del u,y,e
        if j==0 or j%3==2 or j+1==steps:info('two',j,changes,1000*np.sqrt(prev))
        if not cond and (changes==0 or delta>-1.e-11):break
    verify_partition(q,spec)
    return q
def one(q,H,e,spec,rounds=10):
    q=q.copy()
    v=decode(q,e)
    err=np.linalg.norm(matched(H,v)[0])
    for j in range(rounds):
        g,h=prices1(q,H,e)
        trial,gain,groups=proposal(q,g,h,spec,0,1.005,j%3==2)
        ids,alt=bestblock(q,trial,gain,groups,76)
        shifts=decode(alt,e)
        old=err
        for i,k in enumerate(ids):
            prev=v[k].copy();v[k]=shifts[i]
            val=np.linalg.norm(matched(H,v)[0])
            if val+1.e-13<err:q[k]=alt[i];err=val
            else:v[k]=prev
        if j%3!=2 and err>=old-1.e-10:break
    return q,err
def one_recovery(raw,q,w,o,spec,cycles,reset=False):
    y=y_of(decode(q[76:],raw.e),w)
    if reset:
        o=soften(raw,y,raw.offsets(y,w)[0],.115)
        w,o=gap_retract(raw,y,w,o)
        y=y_of(decode(q[76:],raw.e),w)
        H=raw.base-unpack(o.ravel()@y)
        grid=one_grid(H,raw.e,share=.06,inner=55)
        grid=polish_one(H,grid,raw.e,rounds=12)[0]
        q[:76]=frame(grid,raw.e,OFF[:76])[0]
        g,h=prices1(q[:76],H,raw.e)
        # Reconstruct a feasible seed under the old parity labels.
        for ch in spec:
            a,b=ch['start']*5,ch['stop']*5;s=slice(a,b)
            if type(ch['mode'])==int:
                xx=q[:76,s]^OFF[:76,s]
                t=np.array(ch['tags'][:76],'u2')
                q[:76,s]=project_regular(xx,g[:,s],h[:,s],ch,t)^OFF[:76,s]
    for j in range(cycles):
        H=raw.base-unpack(o.ravel()@y)
        q[:76],err=one(q[:76],H,raw.e,spec,9 if j==0 else 6)
        rows=decode(q[:76],raw.e)
        if err>.01938:o=absorb_one(raw,y,w,o,rows,cut=.01938)
        o=active_offsets(raw,y,w,o,rows,cut=.01945)
        w,o=gap_retract(raw,y,w,o)
        w,o=rotate(w,o,120)
        y=y_of(decode(q[76:],raw.e),w)
        achieved=summary(raw,y,w,o,rows)[0]
        info('one',j,err*1000,achieved)
        if achieved['e1_mHa']<19.52:break
    verify_partition(q,spec)
    return q,w,o
def save_result(raw,path,name,q,w,o,records,inputs):
    f=path/(name+'.npz')
    store(raw,q,w,o,f)
    rec=table(f,inputs)
    savejson(f.with_suffix('.cpu.json'),rec)
    records[name]=rec
    info('exact',name,rec['passes'],rec['official'])
    return rec
def select_key(v):
    a=v['official']
    e1,e2=1000*a['error_1'],1000*a['error_2']
    if v['passes']:return (0,a['lambda_eff'],e2)
    return (1,max(0.,e2-20)+1.4*max(0.,e1-20),e2+e1)
def loadq(path):
    z=dict(np.load(path))
    return z['angle_words'],z['W'],z['H2_I']-z['W'].sum(1)
def solve_arm(raw,path,inputs,steps=15,full=True):
    cfg=json.loads((path/'config.json').read_text())
    spec=cfg['chains']
    assert cfg['initial']==digest(path/'projected.npz')
    q,w,o=loadq(path/'projected.npz')
    raw.e=np.load(path/'projected.npz')['tree_edges']
    verify_partition(q,spec)
    records={}
    def write(label):return save_result(raw,path,label,q,w,o,records,inputs)
    from one96 import fresh
    # The compressed angular chart changes H. Rebuild the one-body solution
    # from that H, optimising only complete one-body banks and applying a
    # separate joint coefficient fit to each selected viable starting point.
    seed_specs={'projected':copy.deepcopy(spec)}
    def record(label):
        seed_specs[label]=copy.deepcopy(spec)
        return write(label)
    def restore():
        idx=min(records,key=lambda k:select_key(records[k]))
        spec[:]=copy.deepcopy(seed_specs[idx])
        return loadq(path/(idx+'.npz'))
    writ=table(path/'projected.npz',inputs)
    records['projected']=writ;savejson(path/'projected.cpu.json',writ)
    info('projection',writ['official'])
    comparison={'A0','B1mixs','A1soft','B1','A1mixr','A1','B2','B3','A2','A3'}
    if path.parent.name=='arms' and path.name not in comparison:
        from rebase96 import anchor
        w,o=anchor(path)
    q=two(raw,q,w,spec,steps)
    qi=q.copy();wi=w.copy()
    # Report the unrelaxed word-grid floor as a diagnostic only.
    yy=y_of(decode(q[76:],raw.e),w)
    unshifted=1000*np.linalg.norm(yy.T@yy-raw.M)
    info('discrete',unshifted)
    del yy
    old=path.parent.name=='development'
    if unshifted<22.5 or full:
        for i,kappa in enumerate((.10,.145,.175) if old else (.10,.145,.136,.155)):
            spec[:]=copy.deepcopy(seed_specs['projected'])
            q,w,o=fresh(raw,path,qi.copy(),wi.copy(),spec,kappa,cfg['seed']+i)
            rec=record('fresh'+str(i))
            v=rec['official']
            if v['error_1']<.0198 or not full or (unshifted>23 and i==0) or (i>(0 if old else 1) and v['error_1']>.024):break
        start=min((k for k in records if k!='projected'),key=lambda k:(records[k]['official']['error_1']+.1*records[k]['official']['error_2']))
        spec[:]=copy.deepcopy(seed_specs[start])
        q,w,o=loadq(path/(start+'.npz'))
    else:
        q,w,o=one_recovery(raw,q,w,o,spec,2)
        record('greedy')
    for i,(n,alpha,eta,cut) in enumerate([(285,3.8,1.35e-6,.0195),(310,12.,5.5e-7,.01971)]):
        w,o,st=fit(raw,q,w,o,n,alpha,eta,cut)
        r=record('coupled'+str(i))
        v=r['official']
        if v['error_2']>.023 or r['passes'] or (not full and v['error_2']>.021):break
    if old and full:
        for i in range(3):
            q,w,o=restore()
            best=min(records.values(),key=select_key)
            if best['passes'] or select_key(best)[1]>2.:break
            q=two(raw,q,w,spec,9)
            q,w,o=one_recovery(raw,q,w,o,spec,2)
            w,o,_=fit(raw,q,w,o,340,16.,(5e-7,1.8e-7,7e-8)[i],.01986)
            record('rescue'+str(i))
    if full and not old:
        from surface96 import sweep
        from fixed96 import continuation
        # The Hungarian optimum can jump during the line search. First retune
        # the physical one-body grid, then follow a fixed eigenvalue assignment
        # while ranking trial steps against the actual, unrestricted assignment.
        q,w,o=restore()
        for i in range(3):
            best=min(records.values(),key=select_key)
            if best['passes'] or select_key(best)[1]>3.6:break
            q,err=sweep(raw,spec,q,w,o,i)
            rr=record('surface'+str(i))
            if rr['passes']:break
            if i==0 and not any(ch['mode']=='omega' for ch in spec):
                w,o,st=fit(raw,q,w,o,245,9.,8e-7,.01968)
            else:
                w,o,st=continuation(raw,q,w,o,([10.,18.,30.] if any(ch['mode']=='omega' for ch in spec) else [10.,10.,22.])[i],4.e-7,.01968)
            info('branch',i,st)
            rr=record('branch'+str(i))
            if rr['passes']:break
            if i==2 or rr['official']['error_1']>.024:break
        q,w,o=restore()
        for i in range(2):
            best=min(records.values(),key=select_key)
            if best['passes'] or select_key(best)[1]>1.8:break
            q=two(raw,q,w,spec,7 if i==0 else 4)
            q,w,o=one_recovery(raw,q,w,o,spec,2)
            w,o,_=fit(raw,q,w,o,320,9.,(5e-7,1.8e-7)[i],.01975)
            q,err=sweep(raw,spec,q,w,o,'extra')
            rr=record('rescue'+str(i))
            if rr['passes']:break
            w,o,st=continuation(raw,q,w,o,13.,6e-7,.01969)
            info('extra',i,st)
            record('extra'+str(i))
    q,w,o=restore()
    savejson(path/'selected_partition.json',spec)
    best_name=min(records,key=lambda k:select_key(records[k]))
    best=records[best_name]
    if best['passes']:
        z=dict(np.load(path/(best_name+'.npz')))
        sc=path/'scale';sc.mkdir(exist_ok=True)
        for f in Copies(raw,z).optimize(sc):
            p=Path(f);assert np.array_equal(q,np.load(p)['angle_words'])
            rr=table(p,inputs);savejson(p.with_suffix('.cpu.json'),rr)
            records['scale/'+p.stem]=rr
            info('copy',rr['passes'],rr['official'])
    selected=min(records,key=lambda k:select_key(records[k]))
    rec=records[selected]
    dest=path/'result.npz'
    shutil.copyfile(path/(selected+'.npz'),dest)
    verify_partition(np.load(dest)['angle_words'],spec)
    check=table(dest,inputs)
    assert rec['sha256']==check['sha256'] and rec['official']==check['official']
    savejson(path/'result.cpu.json',check)
    savejson(path/'report.json',dict(selected=selected,configuration=digest(path/'config.json'),process=cpu_info(),
        measurements={k:dict(passes=v['passes'],sha256=v['sha256'],official=v['official']) for k,v in records.items()}))
    info('FINISH',path.name,check['passes'],check['official'])
if __name__=='__main__':
    checkenv()
    arm=sys.argv[1]
    path=HERE/'arms'/arm
    raw=Raw();raw.dual()
    if not (path/'config.json').exists():
        path.mkdir(parents=True,exist_ok=True)
        base=HERE/'runs/endgame/base.npz'
        assert digest(base)==json.loads(base.with_suffix('.cpu.json').read_text())['sha256']
        cfg=copy.deepcopy(ARMS[arm])
        project(raw,path,base,cfg,*((4,1) if '--quick' in sys.argv else (7,2)))
    solve_arm(raw,path,load(),*((7,False) if '--quick' in sys.argv else (18,True)))

