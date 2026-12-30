# SPDX-License-Identifier: Apache-2.0
"""Independent CPU control. Start from #146 words with an exact unpenalized W refit."""
from cpu164 import *
from orientation import frame
from common import sha,save
seed=sys.argv[1]
tag='warm_'+seed
with np.load(ROOT/'exports'/f'bcd_{seed}_before.npz',allow_pickle=False) as z:
    w,o,ed,q=z['W'],z['H2_I']-z['W'].sum(1),z['tree_edges'],z['angle_words']
with np.load(ROOT/'inputs'/('9_127_'+seed[-2:]+'.npz'),allow_pickle=False) as z:u=z['U']
assert np.array_equal(ed,np.array(json.loads((ROOT/'runs'/('9_127_'+seed[-2:]+'.tree.json')).read_text())['edges']))
ideal=co.angles(u.reshape(-1,N),ed)/STEP
rounded=np.rint(ideal)
canon,orient,_=frame((rounded.astype(int)%128).astype('u1'),ed,0)
target=canon+orient*(ideal-rounded)
signed=(q[N:].astype(int)+64)%128-64
delta=((signed-target+64)%128-64).clip(-.5,.5)*STEP
M=np.load('M.npy',mmap_mode='r')
job=CPU(M,ed,signed*STEP,w,beta=2e-7)
best=job.anchor()
job.flips=0
job.residual=np.zeros_like(job.active,dtype=float)
one=co.decode(q[:N],ed)
print('W-only anchor',best,flush=True)
for j,frac in ((2,.18),(3,.20)):
    prior=job.x.copy()
    th,w=job.split(prior)
    job.anchor()
    job.active.fill(True)
    grad=job.split(job.pull(job.y0_f32@job.e0_f32))[0]
    h=2*schur_stiffness_cpu(th,w,ed,job.u0,job.amp)
    if j==2:job.residual[:]=abs(grad*delta)+.5*h*delta**2
    k=int(frac*job.nu)
    ix=np.argpartition(job.residual.ravel(),-k)[-k:]
    job.active.fill(False)
    job.active.flat[ix]=True
    job.guide.fill(0.)
    job.bcd(6)
    job.lm(12)
    job.solve(30)
    for count in np.rint(np.geomspace(80,k,14)).astype(int):
        job.lock_one(job.nu-k+count)
        if count<k:job.solve(7)
        if count==80:job.lm(6)
        print(j,count,job.flips,peak_rss(),flush=True)
    job.bcd(24)
    test=job.anchor()
    th,w=job.split(job.x)
    q2=gauge((np.rint(th/STEP).astype(int)%128).astype('u1'),ed)
    x=co.decode(q2,ed).reshape(*w.shape[:2],N)
    y=tensor(x,w)
    raw=Chemistry()
    ot=co.absorb_one(raw,y,w,o,one,cut=.01945)
    path=export(tag+f'_p{j}',np.vstack((q[:N],q2)),ed,w,ot,'exports')
    subprocess.run([sys.executable,'-u','-B','replay164.py',str(path)],check=True)
    if test<best:
        best=test
        o=ot
    else:job.x=prior
    print('Retained error',best,'trial error',test,'peak',peak_rss(),flush=True)

