# SPDX-License-Identifier: Apache-2.0
"""Astra #91. Only this process gets a CUDA context. Each shape has a new process."""
import os,sys,ctypes as ct,subprocess,gc
from working_set import limit_rss,peak_rss
limit_rss(1160)
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
from pathlib import Path
import apex
from apex import np,t,Engine,Log,Native,Raw,mem,HERE,MIB,N,savejson,digest,clock
from cholesky import overparam_psd_init
import states

def slot():
    k=ct.WinDLL("kernel32",use_last_error=True)
    k.CreateMutexW.restype=ct.c_void_p
    k.CreateMutexW.argtypes=[ct.c_void_p,ct.c_int,ct.c_wchar_p]
    handle=k.CreateMutexW(None,False,"Local\\FeMoCoV5ApexDevice0")
    if not handle or ct.get_last_error()==183: raise RuntimeError("Trainer mutex in use")
    return handle
def flush():
    gc.collect()
    t.cuda.synchronize()
    t.cuda.empty_cache()

def run(shape,log):
    r,b,c=shape
    apex.B=b
    tie=apex.layout(r)[0]
    native=Native()
    raw=Raw()
    del raw.raw
    raw.dual()
    log('cold',stage=True,inputs=raw.hashes,seed=42,disjoint=True)
    u,w=overparam_psd_init(r,b,c,raw.M,seed=42)
    u=u.reshape(-1,N)
    edges=np.stack([np.zeros(N-1,dtype=int),np.arange(1,N)],axis=1)
    flush()
    log('psd_init',stage=True,steps=600)
    engine=Engine(raw,tie,edges,c,native,log,cone=True)
    u,q,steps=engine.solve(u,np.sqrt(w),7600,"positive",gamma=0.,beta=0.,check=True)
    assert steps==7600
    w=q*q
    del engine,q
    flush()
    log('warm',stage=True,steps=steps)
    eng=Engine(raw,tie,edges,c,native,log)
    records=[]
    stop='30k'
    for step in (5000,10000,15000,30000):
        n=step-eng.accepted
        u,w,k=eng.solve(u,w,n,'signed',gamma=0.,check=step==5000)
        assert k==n and step==eng.accepted
        name=f's{step:05d}'
        folder=log.path/name
        sha=states.save(folder,u=u,w=w,tie=tie,edges=edges)
        log('snapshot',stage=True,step=step,state_sha256=sha)
        proc=subprocess.run([sys.executable,'-B','-u',str(HERE/'check91.py'),str(folder)],check=True,
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
        v=apex.json.loads((folder/'cpu.json').read_text())
        assert v['state_sha256']==sha and v['process']['pid']!=os.getpid() and v['shape']==list(shape)
        records.append(v)
        log('checked',stage=True,step=step,receipt=digest(folder/'cpu.json'),reader_pid=v['process']['pid'])
        if b<=16 and step==15000 and v['e_c_mHa']>35 and records[-2]['e_c_mHa']-v['e_c_mHa']<1:
            stop='15k_flat_above_35'
            break
    return dict(shape=shape,stop=stop,steps=eng.accepted,checkpoints=[v['source'] for v in records],
                e_c_mHa=records[-1]['e_c_mHa'],lambda_eff=records[-1]['lambda_eff'],
                max_anchor_drift=eng.drift,backtracks=eng.backtracks,evals=eng.calls)
def main():
    mutex=slot()
    shape=tuple(map(int,sys.argv[1].split('_')))
    assert mem()==0 and len(shape)==3 and max(shape)<=100
    log=Log(HERE/'runs'/sys.argv[1])
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(1)
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(1960*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device='cuda')
    try:
        log('start',stage=True,pid=os.getpid(),shape=shape,python=sys.version,torch=t.__version__,cuda=t.version.cuda,
            gpu=t.cuda.get_device_name(),numpy=np.__version__,scipy=apex.la.__package__,tf32=False,
            sources={x:digest(HERE/x) for x in ('apex.py','working_set.py','fcicache90.py','scout91.py','cholesky.py','states.py')})
        out=run(shape,log)
    finally:
        flush()
        log('clear',stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)
    out.update(peak_host_bytes=peak_rss(),sampled_peak_MiB=log.peak,allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB,wall_s=clock()-log.t0)
    savejson(log.path/'report.json',out)
if __name__=='__main__': main()
