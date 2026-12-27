# SPDX-License-Identifier: Apache-2.0
"""Paired semantic tests of each cut, including arbitrary HMR outcomes."""
import lower,carry,scale,sys
from core import *
from front import div1,div2
from numeric import frontend, main
from h1 import correction
import traceback
carry.activate()
def run(width):
    c=Tape(width)
    F,d,v=lower.start(c)
    D=div1(c,d,v)
    P=div2(c,D,v)
    F=scale.saturate(c,F,P,v)
    U=lower.correction(c,P,v)
    def ref(x):
        k,q,p=frontend(x)
        p^=np.array(scale.CODE)[np.maximum(0,k-7)]
        return [np.minimum(7,k),q,2*p+correction()[(p>>7)+2048]]
    print(width,c.summary(),flush=True)
    test(c,[F,v,U],ref,n=3000)
if __name__=='__main__':
    for w in sys.argv[1:] or [35,34,33,32]:
        try:run(int(w))
        except Exception:traceback.print_exc()

