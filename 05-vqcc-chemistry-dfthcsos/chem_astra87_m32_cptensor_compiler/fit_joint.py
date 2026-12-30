# SPDX-License-Identifier: Apache-2.0
from lab import *
import recover
def train(key,iters,check=False):
    f=Path(f'joint/{key}.npz')
    out=Path(f'joint/{key}.fit.json')
    if out.exists():return
    start=time.time()
    print('fit',key,os.getpid(),rss(),flush=True)
    data=dict(np.load(f))
    q,e,w,o,pre=[data[k] for k in ('q','e','w','o','pre')]
    u=decode(q,e)
    v=decode(pre,e)
    h0=np.load('h0.npy')
    gap0=recover.h1(v[:76],v[76:],w,o,h0)[2]
    objective=recover.Joint(u,w,o,h0,np.load('ref_packed.npy',mmap_mode='r'),gap0)
    print('prep',key,time.time()-start,rss(),flush=True)
    fd=objective.check() if check else None
    if fd:assert max(x['diff'] for x in fd)<1.e-6,fd
    w1,o1,trace=objective.fit(iters)
    np.savez(f'joint/{key}.fit.npz',w=w1,o=o1)
    save(out,dict(pid=os.getpid(),peak_bytes=rss(),iterations=iters,trace=trace,seconds=time.time()-start,gradient=fd))
    print(key,trace,time.time()-start,rss(),flush=True)
if __name__=='__main__':
    assert sha('ref_packed.npy')==read('provenance.json')['cache']['ref_packed.npy']
    for k in sys.argv[1:]:
        train(k,64 if '_1_' in k else 35,k=='42_1_183')
