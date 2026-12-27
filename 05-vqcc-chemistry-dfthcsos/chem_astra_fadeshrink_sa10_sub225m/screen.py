# SPDX-License-Identifier: Apache-2.0
"""Early precision check against the actual absorbed matrix, using fitted offsets."""
from clean import *
from dual import minimum,makeY
import angles,onebody
from evaluate import metrics,assignment
import json,time
def screen(name):
    z=np.load(name)
    u,w=z['V'],z['W']
    ctx=context()
    y=makeY(u,w)
    e=np.linalg.norm(y.T@y-ctx['M'])
    print('float64 error_2',e,'saved',float(z['err2']),flush=True)
    t0=time.monotonic()
    path=Path('density.npy')
    if not path.exists():
        D,g=minimum(ctx['h1_base'],ctx['C0'],v=ctx['M'],steps=500)
        np.save(path,D)
    D,g=minimum(ctx['h1_base'],ctx['C0'],y=y,D=np.load(path),steps=400)
    print('minimum gap approx',g,flush=True)
    off=-(y@pack(D))
    h=ctx['h1_base']-unpack(off@y)
    ev,V=np.linalg.eigh(h)
    c=ctx['C0']+abs(ev).sum()-ev.sum()
    scale=np.sqrt(.5*np.sum(off**2)/(3.915-c))
    off=off.reshape(w.shape[0],-1)/scale
    w=w*scale
    e2=np.linalg.norm(scale**2*(y.T@y)-ctx['M'])
    out={'checkpoint':str(name),'initial_error_2':e,'minimum_gap_estimate':g,'scale':scale,'probes':[]}
    for b in [6,7,8,9]:
        angles.edges=onebody.edges=bit_tree()
        ow=angles.words(angles.encode(V.T),b)
        before=assignment(h,angles.from_words(ow,b))
        ow,err=onebody.polish(h,ow,b,steps=14)
        stats=metrics(h,ctx['C0'],w,off,angles.from_words(ow,b),e2)
        stats.update(brot=b,before=before,elapsed=time.monotonic()-t0)
        out['probes'].append(stats)
        print(stats,flush=True)
        Path('screen.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':screen('boost_9_127_48_pos.npz')
