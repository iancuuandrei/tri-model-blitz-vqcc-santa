# SPDX-License-Identifier: Apache-2.0
"""Probe engine38 settings on one 3|8 loader (original table), then window-reschedule."""
from pipe import *
import itertools
def probe(k,budget,early,anchors,peel,seeds):
    global E38_ENV
    pack=dict(np.load('guarded.npz'));w=pack['angle_words'].copy()
    dead=np.zeros_like(w)
    E38_ENV.update(VQ_E38_BUDGET=str(budget),VQ_E38_ANCHORS=str(anchors),VQ_E38_PEEL=str(peel))
    out=Path(f'../runs/probe38/k{k}_b{budget}_e{early}_a{anchors}_p{peel}_s{seeds}')
    t=time.time()
    w2,plan,info=e38(k,w,dead,out,early,seeds)
    b=window_best(k,plan,w2,out,seeds=(0,1))
    print(k,'budget',budget,'early',early,'anchors',anchors,'peel',peel,'seeds',seeds,'e38',info['toffoli'],'window',b[0] if b else None,b[1]['creations'] if b else None,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    k=int(sys.argv[1])
    for budget,early,anchors,peel,seeds in [(20,27,3,1,1),(22,27,3,1,1),(17,27,3,1,4),(20,30,3,1,1),(20,27,5,1,1)]:
        probe(k,budget,early,anchors,peel,seeds)
