# SPDX-License-Identifier: Apache-2.0
"""No GPU use. Replay packed chemistry, native trellis, follower and preset contracts."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import np,sys,json,sha,ROOT,ref,dm,fixed,peak
from lambda_floor_polish import read,metrics,context,hprime,factors
from follow100 import enforce,validate
from raw_check import resource
from campaign113 import jobs,config
import codes
def run():
    assert ref.check_fcidump().is_file()
    base,g0=context()
    raw=json.loads((ROOT/'raw_replay.json').read_text())
    m=np.load(ROOT/'M.npy',mmap_mode='r')
    assert sha(ROOT/'M.npy')==json.loads((ROOT/'inputs.json').read_text())['packed_sha256']
    info={}
    for path in [*sorted((ROOT/'checks').glob('15_95_29_*.npz')),
                 *(ROOT/'checkpoints'/(k+'.npz') for k in ('15_95_29','24_63_24','26_63_20','16_95_26','24_63_20'))]:
        z,u,w,o,one=read(path)
        f=fixed()[0]
        for k in f:
            if k in z:assert np.array_equal(f[k].ravel(),z[k].ravel()),(path,k)
        y=factors(u,w)
        loss=0.
        for j in range(0,len(m),96):
            e=y[:,j:j+96].T@y-m[j:j+96]
            loss+=np.vdot(e,e)
        s=metrics(hprime(y,o,base),w,o,g0,one)
        s['e2_mHa']=float(np.sqrt(loss)*1000)
        if one is not None:
            row=next(r for r in raw['checks'] if r['sha256']==sha(path))
            assert all(abs(s[k]-v)<1e-6 for k,v in row['metrics'].items())
            q=z['angle_words']
            exact=dm.reconstruct_u_vectors(q.astype(float)/64,z['tree_edges'])
            assert np.max(abs(exact[76:]-u.reshape(-1,76)))<1e-12
            weights=np.random.default_rng(113).random(q.shape)
            for n in (4,8,10,12):
                a=enforce(q,weights,n)
                validate(a,n)
                assert np.array_equal(enforce(a,weights,n),a)
            converted=q^(np.tile(np.arange(len(q))[:,None]%2,(1,75)).astype('u1')*64)
            for n in (4,8,10,12):
                validate(enforce(converted,weights,n),n)
            for k in (10,14):
                P=codes.masks(k,113)
                goal=codes.parity(q[:4,:10],P)
                v,prices=codes.solve(q[:4,:10],np.zeros((4,10)),weights[:4,:10],P,k,goal,radius=63)
                assert np.array_equal(v,q[:4,:10]) and np.all(prices==0)
            s['resources']=resource(w.shape,s['lambda_eff'])
        assert s['e2_mHa']<20.0001,(path,s)
        info[path.name]=s
    del m
    if '--numpy-only' not in sys.argv:
        import v9_lock,discrete,followers,coupled,relax98
        from turbo import load_seed
        for key in 'ABC':
            for job in jobs(key,[113,114,115]):
                cfg=config(ROOT/'runs',job)
                assert cfg.stages==240 and cfg.iters==4000 and cfg.lm_steps==2
                u,w,o=load_seed(cfg.input or ROOT/'checkpoints'/(job[0]+'.npz'))
                assert tuple(map(int,job[0].split('_')))==w.shape
    print(json.dumps(dict(inputs=info,peak=peak()),indent=2))
if __name__=='__main__':run()
