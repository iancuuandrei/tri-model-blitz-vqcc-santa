# SPDX-License-Identifier: Apache-2.0
"""Strict FP32 local/Colab driver. Each accepted result has an official raw receipt."""
import argparse, os, sys, json, shutil, subprocess
from pathlib import Path
os.environ.update(TITAN_TF32='0', NVIDIA_TF32_OVERRIDE='0', LM_GRAPH='0', COUPLED_GPU='1')
if os.name=='nt':
    from guard135 import start135, release135
from v9_lock_repaired import *
from table import gauge,export,audit
from discrete import Grid
import coupled as co
import gentle164 as gentle
from joint_tree_1body import solve_one
from shared_residue import plan,parity
assert co.AIM==AIM==3.914904
from contextlib import contextmanager

@contextmanager
def evaluator():
    # Keep one read-only FCIDUMP load for all passes.
    child=subprocess.Popen([sys.executable,'-u','-B','replay164.py'],cwd=ROOT,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',COUPLED_GPU='0'))
    def check(path):
        child.stdin.write(str(path)+'\n')
        child.stdin.flush()
        line=child.stdout.readline()
        if not line:raise RuntimeError('raw replay stopped for '+str(path))
        rec=json.loads(line)
        assert rec['sha256']==sha(path)
        log('VERIFIED',file=rec['name'],passed=rec['chemistry_pass'],
            e1=rec['e1_mHa'],e2=rec['e2_mHa'],lam=rec['metrics']['lambda_eff'],
            gap=rec['metrics']['E_gap'],replay_rss=rec['rss_peak'])
        return rec
    try:yield check
    finally:
        child.stdin.close()
        if child.wait()!=0:raise RuntimeError('FCIDUMP helper failed')

def key(r):
    return not r['chemistry_pass'],max(0,r['e1_mHa']-20,r['e2_mHa']-20),r['e2_mHa'],r['metrics']['lambda_eff']

def verify_fit(p,tag,q2,ed,w,check,one=None,m=None,rounds=120,fit_iters=240):
    """Measure an unretracted endpoint first. Retain every raw pass."""
    u=co.decode(q2,ed).reshape(*w.shape[:2],N)
    # Remove the dual tilt as well as avoiding gap retraction for the raw trial.
    w=covariance(u,w,w.shape[2],p.M,8)
    raw=p.chem
    raw.M=np.load(ROOT/'M.npy',mmap_mode='r')
    raw.e=ed
    y=tensor(u,w)
    d=density(raw.base,lambda z:(y@z)@y,raw.d,n=1000)
    o=-(y@d).reshape(len(w),-1)
    w,o=rotate(w,o,n=120)
    y=tensor(u,w)
    H=raw.base-full(o.ravel()@y)
    if one is None:
        one,o,_=solve_one(H,ed,np.zeros((N,5),int),plan(0),w,o,y,raw.g0,
                          bits=7,seed=401,rounds=rounds,limit=1.e6)
    q=np.vstack((one,q2)).astype('u1')
    choices=[]
    def record(label):
        assert not parity(q).any()
        if m is not None:gentle.validate(q,m)
        path=export(tag+'_'+label,q,ed,w,o,'exports')
        rec=check(path)
        choices.append(rec)
        return rec
    before=record('before')
    # Preserve the trial even when the gap is already legal and the fit passes.
    if not before['chemistry_pass']:
        rows=co.decode(q[:N],ed)
        if before['e1_mHa']>19.65:
            o=co.absorb_one(raw,y,w,o,rows,cut=.01945)
        w,o=co.gap_retract(raw,y,w,o)
        if fit_iters:
            w,o,_=co.fit(raw,q,w,o,fit_iters,18.,2e-7,.01978)
        after=record('joint')
        if fit_iters and after['e1_mHa']>20 and after['e2_mHa']<20.35:
            H=raw.base-full(o.ravel()@tensor(u,w))
            mask=np.arange(75)>=20 if m else None
            x,rows,_=co.polish_one(H,q[:N],ed,rounds=12,protected=mask)
            q[:N]=x if m else gauge(x,ed)
            w,o,_=co.fit(raw,q,w,o,fit_iters,30.,6e-8,.01990)
            record('rescue')
    best=min(choices,key=key)
    save('receipts/'+tag+'.selection.json',dict(selected=best['name'],trials=[r['name'] for r in choices]))
    return best

def grid(job,tag,ns):
    th,w=job.state()
    ed=job.chart.ed
    q=gauge((np.rint(th/STEP).astype(int)%128).astype('u1'),ed)
    if not ns:return q,w
    flush()
    grid=Grid(job.p,((q.astype(int)+64)%128-64),w,ed)
    grid.canonical=True
    grid.mid=t.zeros_like(grid.q)
    for it in range(ns):
        n,_=grid.sweep(it%2==0)
        if it%3==2:grid.refit(4)
    grid.refit(8)
    q=(np.rint(cpu(grid.q)).astype(int)%128).astype('u1')
    w=cpu(grid.w)
    log('grid_done',tag=tag,sweeps=ns,**stats())
    del grid
    flush()
    return q,w

def follow(p,path,tag,m,check,args):
    with np.load(path,allow_pickle=False) as z:
        ed,w,q,u,o=z['tree_edges'],z['W'],z['angle_words'],z['U'],z['H2_I']-z['W'].sum(1)
    q=gauge(q,ed)
    job=Lock(p,ed,u,w,args.beta)
    th=((q[N:].astype(int)+64)%128-64)*STEP
    job.x=job.join(gpu(th),gpu(w))
    g,h=job.prices()
    H=p.chem.base-full(o.ravel()@tensor(u,w))
    one=co.decode(q[:N],ed)
    diff,_,_,vals,_=co.matched(H,one)
    g1,amp=co.chart_gradient(q[:N],ed,2*vals[:,None]*(one@diff))
    h1=2*(vals[:,None]*amp)**2
    grad=np.vstack([g1,cpu(g)])*STEP
    hess=np.vstack([h1,cpu(h)])*STEP**2
    # Fit the low bits across *all* legal addresses including one-body rows.
    y=gentle.project(q,grad,hess,m)
    log('projected_codes',tag=tag,m=m,ranks=gentle.validate(y,m),changed=int((y!=q).sum()))
    th0=((y[N:].astype(int)+64)%128-64)*STEP
    job.x=job.join(gpu(th0),gpu(w))
    job.active.fill_(False)
    job.gentle=True
    job.period=t.ones_like(job.guide)
    job.period[:,20:]=4.
    job.offset=gpu(((y[N:]&3)*STEP))
    job.offset[:,:20]=0.
    delta=gpu(th0-th)
    job.residual=(g*delta).abs()+.5*h*delta.square()
    job.residual[:,:20]+=1.e-5*g[:,:20].abs()
    job.bcd(10)
    # Reoptimize W, free prefix and the closest allowed 4-step cosets.
    for j in (2,3):
        job.reopen(.18)
        job.cycle(tag+'_p'+str(j),j,args.relock_stages,args.relock_steps)
    th,w=job.state()
    y[N:]=(np.rint(th/STEP).astype(int)%128).astype('u1')
    ranks=gentle.validate(y,m)
    save('receipts/'+tag+'.ranks.json',dict(m=m,batches=list(range(5,15)),ranks=ranks))
    return verify_fit(p,tag,y[N:],ed,w,check,one=y[:N],m=m,fit_iters=args.fit_iters)

def run(args,check):
    p=Problem()
    assert not (t.backends.cuda.matmul.allow_tf32 or t.backends.cudnn.allow_tf32)
    src=ROOT/'inputs'/(args.seed+'.npz')
    receipt=ROOT/'receipts'/(src.stem+'.raw.json')
    base=json.loads(receipt.read_text()) if receipt.is_file() else check(src)
    assert base['sha256']==sha(src) and base['inputs']==json.loads((ROOT/'raw_replay.json').read_text())['inputs']
    name='_'.join(map(str,base['shape']))
    tag=args.tag or name
    with np.load(src,allow_pickle=False) as z:u,w,o=z['U'],z['W'],z['H2_I']
    assert base['kind']=='continuous' and abs(p.error(gpu(u),gpu(w))-base['e2_mHa'])<1e-7
    f=ROOT/'runs'/f'{name}.tree.json'
    ed=np.array(json.loads(f.read_text())['edges']) if f.exists() else select(u,w,o,p,name)
    flush()
    job=Lock(p,ed,u,w,args.beta)
    log('schedule',seed=sha(src),parameters=vars(args),tree=sha(f),**stats())
    results=[]
    for j in range(1,4):
        label=f'{tag}_p{j}'
        path=ROOT/'runs'/(label+'.npz')
        partial=None
        if args.resume and path.is_file():
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(ed,z['edges']) and float(z['beta'])==args.beta
                done=not bool(z['active'].any())
                job.x=job.join(gpu(z['theta']),gpu(z['w']))
                job.active=gpu(z['active'],t.bool)
                job.residual=gpu(z['residual'])
                job.guide=gpu(z['guide'])
                if not done:partial=(int(z['stage']),int(z['start_free']),int(z['flips']))
        else:done=False
        if not done:
            if j>1 and not partial:job.reopen(.18 if j==2 else .20)
            job.cycle(label,j,args.stages if j==1 else args.relock_stages,
                      args.steps if j==1 else args.relock_steps,partial)
        sel=ROOT/'receipts'/(label+'.selection.json')
        if args.resume and done and sel.exists():
            rec=check(ROOT/'exports'/(json.loads(sel.read_text())['selected']+'.npz'))
        else:
            q,wout=grid(job,label,args.sweeps)
            rec=verify_fit(p,label,q,ed,wout,check,rounds=args.one_rounds,fit_iters=args.fit_iters)
        results.append(rec)
        log('pass_done',tag=label,selected=rec['name'],e2=rec['e2_mHa'],**stats())
        save('receipts/'+tag+'.passes.json',results)
    best=min(results,key=key)
    del job
    flush()
    if args.followers=='always' or (args.followers=='pass' and best['chemistry_pass']):
        for m in (24,23):
            rec=follow(p,ROOT/'exports'/(best['name']+'.npz'),f'{tag}_m{m}',m,check,args)
            results.append(rec)
            flush()
            save('receipts/'+tag+'.passes.json',results)
    best=min(results,key=key)
    save('receipts/'+tag+'.summary.json',dict(base=base,results=results,best=best,parameters=vars(args)))
    log('complete',tag=tag,best=best['name'],**stats())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('seed')
    parser.add_argument('--tag')
    parser.add_argument('--beta',type=float,default=2e-7)
    parser.add_argument('--stages',type=int,default=220)
    parser.add_argument('--steps',type=int,default=112)
    parser.add_argument('--relock-stages',type=int,default=38)
    parser.add_argument('--relock-steps',type=int,default=56)
    parser.add_argument('--one-rounds',type=int,default=140)
    parser.add_argument('--fit-iters',type=int,default=240)
    parser.add_argument('--sweeps',type=int,default=4)
    parser.add_argument('--followers',choices=['always','pass','none'],default='pass')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if os.name=='nt':start135()
    else:start()
    try:
        with evaluator() as check:run(args,check)
    finally:
        if os.name=='nt':release135(args.seed)
        else:finish()
if __name__=='__main__':main()


