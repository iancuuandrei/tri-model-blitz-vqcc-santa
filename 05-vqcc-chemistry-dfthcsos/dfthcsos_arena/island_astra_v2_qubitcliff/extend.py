# SPDX-License-Identifier: Apache-2.0
"""Continue compact fits from the saved 135-step checkpoints."""
import time
from compact import solve,err,load,np,json,Path
def extend(key,rounds):
    f,e=load()
    h=f['H2_mat']
    stem=Path('fits')/key
    with np.load(stem.with_suffix('.npz')) as d:
        u,w=d['U'],d['W']
    history=json.loads(stem.with_suffix('.json').read_text())
    start=time.monotonic()
    for i in range(rounds):
        v,b,nit=solve(u,w,h,e,90,512)
        val=err(v,b,h)
        accept=val<history[-1]['error_2']
        if accept:u,w=v,b
        history.append(dict(stage='continued LBFGS',iterations=nit,proposed=val,
                            error_2=min(history[-1]['error_2'],val),accepted=accept))
        print(key,history[-1],time.monotonic()-start,flush=True)
        Path(str(stem)+'.continued.json').write_text(json.dumps(history,indent=2))
        np.savez(str(stem)+'.continued.npz',U=u,W=w)
if __name__=='__main__':
    extend('40x40x10',4)
    extend('20x24x17',2)
