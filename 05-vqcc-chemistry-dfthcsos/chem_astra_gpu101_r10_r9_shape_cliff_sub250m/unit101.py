# SPDX-License-Identifier: Apache-2.0
"""Shape and certification checks on small native kernels and legal partial banks."""
from trial101 import *
from tree101 import verify_signs
from physics import angles,words
from bank98 import price
from designs101 import designs
def test():
    checkenv()
    report=[]
    for rank in [10,9]:
        p=HERE/'runs'/f'start{rank}'
        z=states.read(p)
        w,e=z['w'],z['edges']
        if rank==10:e=np.load(HERE/'runs/archived10.npy')
        q0=words(angles(np.vstack([np.eye(76),z['u']]),e))
        n=len(q0)
        q=frame(q0,e,planted_shift(n))[0];pure(q)
        rng=np.random.default_rng(rank)
        h=rng.uniform(1e-6,1.e-3,q.shape)
        off=planted_shift(n)
        for k in ['L3','N1','H4']:
            cfg=designs()[k]
            cfg.update(improve=8,quad=7)
            idx=arrangement(q,w,e,h,cfg)
            q1=frame(q[:,idx],e[idx],off)[0]
            print(n,k,verify_signs(q1,e[idx]),flush=True)
        a=q[:,:10].reshape(n,2,5)
        hh=h[:,:10].reshape(n,2,5)
        d=omega_delta(a,hh)
        assert d.shape==(n,5)
        bank.materialize(bank.pack5(d),GP,12)
        ys=local_finish(bank.signed(a),hh,d)
        x=bank.physical(ys.reshape(n,10),q[:,:10])
        sl=slice(80,n-n%16)
        x[sl]=price(x[sl],np.zeros((n,10))[sl],h[sl,:10])
        bank.materialize(bank.pack5(x[:,:5]^x[:,5:]),GP,12)
        report.append(dict(shape=list(w.shape),A=n,tail=n%16,closed=sl.stop-sl.start,process=cpu_info()))
        print(report[-1],flush=True)
    savejson(HERE/'unit101.json',report)
if __name__=='__main__':test()
