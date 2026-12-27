# SPDX-License-Identifier: Apache-2.0
"""Fixed word normalization profile for a genuine near-46.9 control."""
from weights import *
from measure import evaluate
def run(src,dst):
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    target=M+.00232*np.outer(D,D)
    q,W,E=load_grid(src)
    for k,price in enumerate((2.5e-6,1.3e-5,6.0e-5)):
        W=refit(q,W,E,target,2200,price)
        tag=dst+str(k)
        grid_save(tag,q,W,E,M,price=price)
        clear()
if __name__=='__main__':
    init()
    run(sys.argv[1],sys.argv[2])
