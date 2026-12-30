# SPDX-License-Identifier: Apache-2.0
"""Single visible Colab device. No GPU initialization on import."""
import os,sys,json
from apex import Engine,Raw,Native,Log,angles,splitmass,dm,STEP,np,t,MIB
from guided94 import Guided,angular_costs
from v8_utils import ROOT,waves,sha,atomic_json,snapshot,restore
import states

def continuous(log,raw,native,origin,r,c,seed,target):
    folder=log.path
    snaps=sorted(folder.glob('s[0-9]*/run.json'))
    cone=r<11
    if snaps:
        meta,z=restore(snaps[-1].parent)
        start=meta['steps']
        u,w,tie,e=[z[k] for k in ('u','w','tie','edges')]
        initial=meta['source']
        assert meta['seed']==seed and meta['shape']==[r,127,c] and start<=target
    elif origin=='cold':
        from cholesky import overparam_psd_init
        tie=np.arange(r*127).reshape(r,127)
        e=np.load(ROOT/'cold/refined83.npy',allow_pickle=False)
        u,w=overparam_psd_init(r,127,c,raw.M,seed)
        u=u.reshape(-1,76)
        warm=Engine(raw,tie,e,c,native,log,cone=True)
        warm.next_dual=10**9
        u,q,n=warm.solve(u,np.sqrt(w),7600,'warm',gamma=0.,beta=0.,check=True)
        if n!=7600:raise ArithmeticError(f'warmup stopped at {n}')
        w=q*q
        del warm
        initial=f'Cholesky-{seed}';start=0
    else:
        folder0=ROOT/'cold'/origin
        z=states.read(folder0);initial=sha(folder0/'state.json')
        start={'k137':137000,'r9':55500,'r10':62000}[origin]
        u,w,tie,e=[z[k] for k in ('u','w','tie','edges')]
        if w.shape[-1]!=c:
            from shrink90 import reduce_vectors
            w=reduce_vectors(raw,u,w,c,log)
        if cone:
            log('positive_projection',below_floor=int((w<1e-10).sum()),minimum=w.min())
            w=np.maximum(w,1e-10)
    assert w.shape==(r,127,c)
    if start==target:return
    eng=Engine(raw,tie,e,c,native,log,cone=cone)
    eng.next_dual=10**9;eng.replay_radius2=.0009
    def save(it):
        total=start+it
        if it%10000 and total!=target:return
        dest=folder/f's{total:06d}'
        if dest.exists():return
        a,b=eng.state()
        meta=dict(source=initial,steps=total,shape=list(w.shape),gamma=0.,beta=1e-5,
                  cone=cone,seed=seed,target_mHa=eng.full(eng.x)[1])
        snapshot(dest,meta,u=a,w=b*b if cone else b,edges=e,tie=tie)
        log('checkpoint',stage=True,**meta)
    eng.snapshot96=save
    _,_,n=eng.solve(u,np.sqrt(w) if cone else w,target-start,'continuous',gamma=0.,beta=1e-5,check=True)
    if n!=target-start:raise ArithmeticError(f'continuous stalled at {start+n}, requested {target}')
    save(n)

def lock(log,raw,native,source,density):
    folder=log.path
    meta,z=restore(ROOT/'runs'/source)
    u,w,e,tie=[z[k] for k in ('u','w','edges','tie')]
    th=angles(u,e)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-u))<1e-11
    locked=np.zeros_like(th,bool)
    counts=waves(th.size,density)
    ledger=[];hashes={};at={};done=steps=0
    for p in sorted(folder.glob('*/run.json'),key=lambda p:json.loads(p.read_text())['wave']):
        row,a=restore(p.parent)
        assert row['parent']==meta['state_sha256'] and row['density']==density
        done=row['wave'];steps=row['steps']
        th,w,locked=[a[k] for k in ('theta','w','locked')]
        assert counts[done-1]==int(locked.sum()) and np.array_equal(a['edges'],e)
        ledger.extend(row['rows'])
        if not p.parent.name.startswith('resume'):
            hashes[p.parent.name]=row['state_sha256'];at[p.parent.name]=done
    assert len(ledger)==done
    last=done
    eng=Guided(raw,tie,e,w.shape[-1],native,log)
    eng.next_dual=10**9;eng.replay_radius2=.0009
    eng.setmode(True);eng.free.fill_(True)
    sub=splitmass(e);prev=int(locked.sum())
    for j,count in enumerate(counts[done:],done+1):
        h=angular_costs(th,w,e,sub)
        near=np.rint(th/STEP)
        pr=h*(1.03-2.*np.minimum(.5,abs(th/STEP-near)))**.64
        pr[locked]=-1.
        ix=np.argpartition(-pr.ravel(),count-prev-1)[:count-prev]
        tau=pr.ravel()[ix].min()
        locked.ravel()[ix]=True
        th[locked]=near[locked]*STEP
        prev=count
        eng.set_guide(h,locked,tau)
        budget=148 if j<=48*(density//1280) else (114 if count<=11182 else 80)
        if j==len(counts):budget=650
        th,w,it=eng.solve(th,w,budget,'early',locked=locked,beta=1e-5,gamma=0.,check=j==1)
        row=dict(wave=j,locked=count,budget=budget,it=it,steps=steps+eng.accepted)
        ledger.append(row)
        key='final' if count==th.size else ('n'+str(count) if count in (332,1072,3462,11182,25008) else None)
        if key or j%40==0 or j==1:
            row.update(fit_mHa=eng.full(eng.x)[1])
            log('wave',stage=True,**row)
        if key or j%80==0:
            assert int(locked.sum())==count and np.max(abs(th[locked]/STEP-np.rint(th[locked]/STEP)))<1e-9
            p=folder/(key or f'resume{j}')
            snapshot(p,dict(wave=j,steps=row['steps'],parent=meta['state_sha256'],density=density,rows=ledger[last:]),
                     theta=th,w=w,edges=e,locked=locked)
            last=j
            if key:hashes[key]=sha(p/'state.json');at[key]=j
    assert locked.all() and len(hashes)==6
    atomic_json(folder/'report.json',dict(source=source,source_state=meta['state_sha256'],shape=list(w.shape),
                                        density=density,waves=len(counts),ledger=ledger,states_at=at,hashes=hashes))

def main():
    if not __debug__ or os.getenv('CUDA_VISIBLE_DEVICES') in ('','-1') or not t.cuda.is_available():
        raise RuntimeError('Select a Colab GPU and enable Python assertions.')
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_device(0)
    cap=int(os.environ.get('COLAB_MAX_VRAM_MIB','40000'))*MIB
    t.cuda.set_per_process_memory_fraction(min(.95,cap/t.cuda.get_device_properties(0).total_memory))
    t.empty(1,device='cuda')
    native=Native()
    if sys.argv[1]=='probe':
        print(t.cuda.get_device_name(),t.cuda.get_device_capability(),t.__version__,t.version.cuda)
        return
    kind,name,*args=sys.argv[1:]
    log=Log(ROOT/'runs'/name)
    log('start',stage=True,gpu=t.cuda.get_device_name(),torch=t.__version__,cuda=t.version.cuda)
    raw=Raw();del raw.raw;raw.dual()
    if kind=='continuous':continuous(log,raw,native,args[0],*map(int,args[1:]))
    elif kind=='lock':lock(log,raw,native,args[0],int(args[1]))
    else:raise ValueError(kind)
if __name__=='__main__':main()
