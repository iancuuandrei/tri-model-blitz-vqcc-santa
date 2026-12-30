# SPDX-License-Identifier: Apache-2.0
from polish import *
from dfthcsos.verify import load_fixed_shifts
for n in names:
 f=load(n);f.update(load_fixed_shifts())
 q=f['angle_words'];e=f['tree_edges'];dead=comp.compute_givens_deadmask(q,e)
 q2=q.copy();rng=np.random.default_rng(168)
 mask=rng.integers(1,64,dead.sum(),dtype=np.uint8)
 q2[dead]^=mask^((mask&32)<<1)
 assert np.array_equal(comp.compute_givens_deadmask(q2,e),dead)
 err=np.max(abs(h.decode_u(q,e)-h.decode_u(q2,e)))
 assert err<1e-14
 if n=='167':p=dict(np.load('167L/submission.npz'))
 else:
  p=polish(f,150)
  p=soft.rotate_copy_space_cpu(p,240)
  p.update(load_fixed_shifts())
  np.savez(n+'c.npz',**p)
 post=h.eval_official_raw_fcidump(p)
 print(n,err,post,flush=True)
 dump(n+'.trackc.json',dict(dead=dead.sum(),maxU=err,post=post))

