# SPDX-License-Identifier: Apache-2.0
"""STE, fixed-word refit, discrete coordinate search. No inherited numerical inputs."""
from discrete import *
import sys
def stages(name,bits,quick=False):
    a=name+'_a'+str(bits);d=name+'_d'+str(bits)
    if not Path(a+'.npz').exists():trial(name,a,bits,False,55 if quick else 100,260 if quick else 440,8e-8)
    if not Path(d+'.npz').exists():polish(a,d,bits,iters=7 if quick else 12,cycles=1 if quick else 2,pen=5.e-8)
    print('completed',d,flush=True)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    names=['r10b94c38','r15b63c26','r12b79c32','r30b31c13','r16b59c24']
    for b in (7,8,6):
        for name in names:stages(name,b,quick=b!=7)

