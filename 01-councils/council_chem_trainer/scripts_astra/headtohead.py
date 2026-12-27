"""Identical 10-CPU-second terminal budget on the stored 8-CPU-second fits. Alternate execution order."""
from quant import *
if __name__=='__main__':
    out=[]
    for i,seed in enumerate([42,8731,5507]):
        for src in (['flat','legacy'] if i%2==0 else ['legacy','flat']):
            it=run(seed,'sinpair',10.,source=src)
            print(it,flush=True)
            out.append(it);save('headtohead.json',dict(cpu_per_arm=10.,results=out,peak=peak()))
