# SPDX-License-Identifier: Apache-2.0
from islands import *
for n in sys.argv[1:]:
 tag=f'bank_{n}_25_16'
 if not Path(tag+'.npz').exists():continue
 f=load(tag);m=h.eval_official_raw_fcidump(f)
 t=h.fit_w_cpu(f,it=65)
 t=h.gap_retract_cpu(h.fit_offset_cpu(t,it=20,aim_gap=aim),aim)
 mask=np.zeros((76,75,6),bool);mask[:,25:]=True
 t=h.solve_h1_rows_cpu(t,protected_bit_mask=mask,rounds=10)
 t=h.gap_retract_cpu(h.fit_offset_cpu(t,it=16,aim_gap=aim),aim)
 t=soft.rotate_copy_space_cpu(t,100)
 post=h.eval_official_raw_fcidump(t)
 print(tag,post,flush=True)
 assert np.array_equal(f['angle_words'][:,25:],t['angle_words'][:,25:])
 np.savez(tag+'r.npz',**t)
 dump(tag+'.route.json',dict(name=tag,base=n,pre=m,post=post,specs=[]))

