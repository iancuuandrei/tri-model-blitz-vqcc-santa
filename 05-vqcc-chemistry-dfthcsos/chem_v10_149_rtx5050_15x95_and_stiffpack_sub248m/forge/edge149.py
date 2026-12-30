# SPDX-License-Identifier: Apache-2.0
"""Tighten continuous W/H2 offsets while leaving the exact L14 parity constraint untouched."""
import os,sys,ctypes as ct
os.environ['CUDA_VISIBLE_DEVICES']=''
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(725000000),4)
from polish147 import *
def go():
    src=Path('exports/b8rescue_fit1.npz')
    z=dict(np.load(src));w=z['W'];o=z['H2_I']-w.sum(1);q=z['angle_words'];e=z['tree_edges']
    raw=re.rawmodel(e)
    co.AIM=3.9148986
    best=None
    for i,(n,alpha,eta,cut) in enumerate([(200,28,1e-8,.01985),(280,32,1.e-8,.01988),(340,40,5.e-8,.0199),(340,29,1.7e-7,.01984),(320,45,6e-7,.0199)]):
        w,o,st=co.fit(raw,q,w,o,n,alpha,eta,cut)
        w,o=polish(w,o,70)
        m=re.screen(raw,q,e,w,o)
        print('B8',i,m,peak(),flush=True)
        dst=ROOT.parent/'exports'/f'B8edge{i}.npz'
        np.savez(dst,**dict(z,W=w,H2_I=o+w.sum(1)))
        if max(m['e1_mHa'],m['e2_mHa'])<=20.0:
            if best is None or m['lambda_eff']<best[0]:
                best=m['lambda_eff'],w.copy(),o.copy()
        elif best is not None:w,o=best[1:]
if __name__=='__main__':go()

