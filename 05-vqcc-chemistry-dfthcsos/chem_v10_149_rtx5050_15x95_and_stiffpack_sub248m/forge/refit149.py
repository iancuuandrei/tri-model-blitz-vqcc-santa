# SPDX-License-Identifier: Apache-2.0
import os,sys,ctypes as ct
os.environ['CUDA_VISIBLE_DEVICES']=''
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(760000000),4)
from polish147 import *
def tryfit(src):
    z=dict(np.load(src));w=z['W'];o=z['H2_I']-w.sum(1);q=z['angle_words'];e=z['tree_edges']
    raw=re.rawmodel(e)
    target=Path(src).stem
    for i,(n,alpha,eta,cut) in enumerate([(200,14,1.3e-7,.019945),(290,18,3.e-8,.019967),(350,23,1.e-8,.019978)]):
        w,o,st=co.fit(raw,q,w,o,n,alpha,eta,cut)
        m=re.screen(raw,q,e,w,o)
        if i==2 or m['e2_mHa']<20:
            w,o=polish(w,o,70)
            m=re.screen(raw,q,e,w,o)
        print(target,i,m,peak(),flush=True)
        dst=ROOT.parent/'exports'/f'{target}_fit{i}.npz'
        np.savez(dst,**dict(z,W=w,H2_I=o+w.sum(1)))
        if m['e2_mHa']>21.7:break
for src in sys.argv[1:]:tryfit(src)

