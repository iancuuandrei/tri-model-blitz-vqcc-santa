# SPDX-License-Identifier: Apache-2.0
"""Isolated CPU recovery on a frozen two-body grid. No changes are made to its physical words."""
from working_set import limit_rss,peak_rss
limit_rss(1040)
from one95 import *
from receipt92 import table,checkenv
import v8_plsb_splitL_patch as v8
from layout95 import PIN,SOURCE,states
from lattice95 import Flexible,chosen,choose
from locks94 import order
import hashlib
def ablation(cfg,n):
    active=[k for k,r in enumerate(cfg['widths']) if r]
    return active[:n]
def prefix(widths):
    return next((5*(i-1) for i,r in enumerate(widths) if r),75)
def refit1(x,h,q2,cfg,patch,share=.065,fast=False):
    e=x.e
    lock=Flexible(cfg['widths'],cfg['plant'],cfg['checks'],patch)
    lock.prime(q2)
    if not any(cfg['widths']):
        q,*_=v8.one_grid_solve(h,e,lock.g[:N,:5]>>6,share=.065,inner=42,polish_rounds=14)
        return q,dict(selected=1000*np.linalg.norm(matched(h,decode(q,e))[0]))
    q=constrained_grid(h,e,lock,share=share,inner=24 if fast else 40)
    def score(a):
        return 1000*np.linalg.norm(matched(h,decode(a,e))[0])
    def check(a):
        lock.relaxed.check(a[:32],0)
        lock.normal.check(np.vstack([a[32:],q2[:4]]),32)
    check(q)
    costs=dict(constrained=score(q))
    g=(lock.g[:N,:5]>>6).astype('u1')
    lim=np.r_[np.full(32,prefix(lock.relaxed.widths)),np.full(44,prefix(lock.normal.widths))]
    fixed=np.arange(75)[None,:]>=lim[:,None]
    free=32 if lim[0]==75 else 0
    q0=q.copy()
    if not fixed.all():
        q1,*_=v8.one_grid_solve(h,e,g,init_q=q0,fixed_mask=fixed,share=share,inner=21 if fast else 32,polish_rounds=0,free_rows=free,n_pref=lim)
        check(q1); costs['one_grid']=score(q1)
        if costs['one_grid']<score(q):q=q1
        q3=v8.polish_one_fast(h,q,e,g,free_rows=free,n_pref=lim,rounds=5 if fast else 14)
        check(q3);costs['polish']=score(q3)
        if costs['polish']<score(q):q=q3
    from coset95 import relax
    if not fast and len(set(cfg['widths'])-{0})==1:
        from rowproj95 import projection
        alt=projection(h,e,q2,lock)
        if not fixed.all():
            alt,*_=v8.one_grid_solve(h,e,g,init_q=alt,fixed_mask=fixed,share=share,inner=30,polish_rounds=4,free_rows=free,n_pref=lim)
        check(alt);costs['projection']=score(alt)
        if score(alt)<score(q):q=alt
    for j in range(1 if fast else 3):
        q,probes=relax(h,q,e,lock,rounds=2 if fast else 5)
        check(q);costs['legal_moves'+str(j)]=probes
        if not fixed.all():
            t=v8.polish_one_fast(h,q,e,g,free_rows=free,n_pref=lim,rounds=5 if fast else 10)
            check(t)
            if score(t)<score(q):q=t
        costs['round'+str(j)]=score(q)
    costs['selected']=score(q)
    return q,costs
def pilot():
    # A numerical test of 1-body quantization with *continuous* old Y.
    # These are neither angle table receipts nor estimates of two-body pass.
    checkenv();x=Raw();x.dual()
    z=states.read(SOURCE);assert states.digest(SOURCE/'state.json')==PIN
    u,w,e0,tie=(z[k] for k in ('u','w','edges','tie'))
    y=tensor(u,w);o,_=x.offsets(y,w)
    h=x.base-unpack(o.ravel()@y)
    out={}
    for name in ('S1_r8_12_fb2','S2_r8_14_planted','S3_r6_14_planted','S4_graded_14_planted','S6_r8_10','S7_r8_9'):
        cfg=json.loads((HERE/'layouts95.json').read_text())[name]
        C=chosen(max(cfg['widths']));cfg['checks']=C
        e=x.e=e0[cfg['perm']]
        th=chart(angles(u[:4],e),e,76)[0]
        lock=Lock(cfg['widths'],cfg['plant'],2041,C)
        h2=(u[:4]*u[:4])@splitmass(e).T
        for ii in np.argsort(-h2.ravel()):
            i,j=divmod(int(ii),75)
            th[i,j]=choose(lock,76+i,j,th[i],h2[i])*STEP
        q2=words(th)
        out[name]={}
        for n in (15,4,2,0):
            t0=clock()
            q,info=refit1(x,h,q2,cfg,ablation(cfg,n),fast=True)
            out[name][n]=info
            print(name,n,info,clock()-t0,peak_rss(),flush=True)
            savejson(HERE/'one_pilot_final.json',dict(note='One-body simulation on continuous #83 Y with first four 2-body rows rounded. No physical two-body table.',records=out,process=cpu_info()))
def initial(x,z,cfg):
    x.e=z['e'];w=z['w'];q2=z['q']
    u=decode(q2,x.e);y=tensor(u,w);o,_=x.offsets(y,w)
    w,o=gap_retract(x,y,w,o)
    y=tensor(u,w)
    h=x.base-unpack(o.ravel()@y)
    # Compensate for Y drift relative to the original continuous state. Measure
    # candidates against the same physical gap, including the cost of retraction.
    cold=states.read(SOURCE);assert states.digest(SOURCE/'state.json')==PIN
    y0=tensor(cold['u'],cold['w'])
    o0,_=x.offsets(y0,cold['w'])
    raw=load()[0]
    cache=dict(tril_i=I,tril_j=J,w_pair=SC,h1_thc=raw['h1_thc'],S=x.S,beta_1=x.beta,electrons=raw['electrons'],ecore=raw['ecore'],energy_upper=ref.UPPER_ENERGY)
    shape=(*o.shape,N,N)
    oc=v8.compensate_offsets(unpack(y0).reshape(shape),unpack(y).reshape(shape),o0,cache)
    rec={}
    for key,offset in [('dual',o),('compensated',oc)]:
        row,hh=summary(x,y,w,offset)
        rec[key]=dict(**row,residual_to_initial=float(np.linalg.norm(offset.ravel()@y-o0.ravel()@y0)))
    if rec['compensated']['E_gap']>3.914902 and rec['compensated']['lambda_eff']<=rec['dual']['lambda_eff']+.009:
        o=oc;rec['selected']='compensated'
    else:rec['selected']='dual'
    w,o=rotate(w,o,iters=180)
    y=tensor(u,w)
    h=x.base-unpack(o.ravel()@y)
    eig=np.sort(np.abs(np.linalg.eigvalsh(h)))[::-1]
    rec.update(e2_mHa=1000*np.linalg.norm(y.T@y-x.M),top32_fraction=float(eig[:32]@eig[:32]/(eig@eig)),
               two_body_word_sha256=hashlib.sha256(q2.tobytes()).hexdigest())
    return q2,w,o,h,y,rec
def run(name,counts,fast=False):
    t0=clock();checkenv()
    folder=HERE/'runs'/name
    cfg=json.loads((folder/'report.json').read_text())
    assert cfg['grid_sha256']==digest(folder/'grid.npz')
    z=dict(np.load(folder/'grid.npz'));x=Raw();x.dual()
    q2,w,o,h,y,rec=initial(x,z,cfg)
    inputs=load()
    rec.update(run=name,grid=cfg['grid_sha256'],trials={})
    print('initial',name,rec,flush=True)
    for count in counts:
        patch=ablation(cfg,count);tag='all' if count>=cfg['nf'] else str(count)
        dest=folder/f'patch{tag}';dest.mkdir(exist_ok=True)
        relax=Flexible(cfg['widths'],cfg['plant'],cfg['checks'],patch)
        q1,one=refit1(x,h,q2,cfg,patch,fast=fast)
        q=np.vstack((q1,q2));relax.check(q)
        rr=rec['trials'][tag]=dict(patch=patch,one=one,tables={})
        savejson(dest/'config.json',dict(cfg,patch=patch,one=one))
        def record(key,ww,oo):
            f=dest/(key+'.npz');store(x,q,ww,oo,f)
            v=table(f,inputs)
            v['frozen_two_body']=bool(np.array_equal(q[76:],z['q']))
            savejson(f.with_suffix('.cpu.json'),v)
            rr['tables'][key]=v
            a=v['official']
            print(name,tag,key,1000*a['error_1'],1000*a['error_2'],a['lambda_eff'],v['passes'],round(clock()-t0,2),peak_rss(),flush=True)
            rec.update(process=cpu_info(),seconds=clock()-t0)
            savejson(folder/'recovery.json',rec)
            return v
        v=record('initial',w,o)
        assert abs(1000*v['official']['error_2']-rec['e2_mHa'])<1e-7
        if not fast and one['selected']>19.90 and rec['e2_mHa']<22:
            one_rows=decode(q1,x.e)
            aligned=absorb_one(x,y,w,o,one_rows,.01985)
            if np.linalg.norm(aligned-o)>1e-12:
                a=record('offsets',w,aligned)
                assert abs(a['official']['error_2']-v['official']['error_2'])<1e-10
        if fast:continue
        if rec['e2_mHa']<21.5 and (one['selected']<80 or tag=='all'):
            ww,oo=w,o
            for j,(num,alpha,eta,cut) in enumerate([(130,.085,6e-7,.01948),(175,.45,1.3e-6,.01962)]):
                ww,oo,fitrec=fit(x,q,ww,oo,num,alpha,eta,cut)
                rr.setdefault('fit',[]).append(fitrec)
                v=record('fit'+str(j),ww,oo)
                if v['passes']:break
                if j==0 and v['official']['error_2']>.022:break
    return rec
if __name__=='__main__':
    if sys.argv[1]=='pilot':pilot()
    else:run(sys.argv[1],list(map(int,sys.argv[2].split(','))),'--fast' in sys.argv)
