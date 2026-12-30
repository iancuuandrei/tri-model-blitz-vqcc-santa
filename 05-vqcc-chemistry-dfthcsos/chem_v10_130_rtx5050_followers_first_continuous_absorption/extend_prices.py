# SPDX-License-Identifier: Apache-2.0
"""Compare the #121 dense strategy on the already priced suffix leaders."""
from compile130 import *
import stream121
for key in ['C5b_k3','C5a_k3']:
    p=ROOT/'compiled'/key
    with np.load(ROOT/'waves'/f'{key}.npz') as z:q=(z['x'][:,45:].astype(int)%128).astype('u1')
    for j in (2,4):
        k=9+j
        x,y=q[:,5*j-5:5*j],q[:,5*j:5*j+5]
        file=p/f'loader_{k}.json'
        rec=load(file)
        if 'stream121' in rec['prices']:continue
        assert rec['delta']==sha((x^y).tobytes())
        e,m=stream121.leader(x^y,seed=121,speed=1,nseeds=1)
        trial=p/f'try_{k}.kmb'
        trial.write_bytes(serialize(e.ops,5))
        v=check(trial,x,y,True)['ccx']
        if v<rec['ccx']:
            trial.replace(p/f'angle_k_{k}.kmb')
            rec.update(selected='stream121',ccx=v)
        else:trial.unlink()
        rec['prices']['stream121']=v
        rec.update(peak=max(rec['peak'],peak()))
        save(file,rec)
        print(key,rec,flush=True)

