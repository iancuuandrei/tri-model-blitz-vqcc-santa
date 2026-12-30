# SPDX-License-Identifier: Apache-2.0
from polish import *
f=load('167')
p=polish(f,2400,19.9997)
p=soft.rotate_copy_space_cpu(p,1200)
m=h.eval_official_raw_fcidump(p);print(m)
np.savez('167L.npz',**p);dump('167L.polish.json',m)

