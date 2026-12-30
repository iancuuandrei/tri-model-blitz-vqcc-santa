# SPDX-License-Identifier: Apache-2.0
"""Measured opening-loader prices on shortened tables, only for counterfactual arithmetic."""
from run145 import *
def shortened(A,J):
    folder=W/'leaders'/f'A{A}_J{J}'
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'angle_k_0.json').exists():return
    data,gauge=regauge(main,J,'random')
    y=data['angle_words'][:A,:J].copy()
    x=np.zeros_like(y)
    np.savez(folder/'synthetic.npz',prev=x,nxt=y)
    dump(folder/'shortened.json',dict(A=A,J=J,from_gauge=gauge))
    raw,meta=compile145(x,y,3,1450,slack=10 if J<=6 else 7)
    save(folder,0,x,y,raw,meta)
if __name__=='__main__':
    for j in map(int,sys.argv[1:]):
        for a in (1311,1406):
            try:shortened(a,j)
            except Exception:
                print('FAIL',a,j)
                traceback.print_exc()

