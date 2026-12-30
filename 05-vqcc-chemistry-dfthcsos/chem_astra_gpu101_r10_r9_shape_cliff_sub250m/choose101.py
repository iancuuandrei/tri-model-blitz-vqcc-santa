# SPDX-License-Identifier: Apache-2.0
from receipt92 import *
checkenv()
rank=int(sys.argv[1])
root=HERE/'runs'
def read(p):return json.loads((root/p/'cpu.json').read_text())
ref='depth10/k137' if rank==10 else 'depth9/k212'
folders=sorted(f.parent for f in root.glob('probe'+str(rank)+'_*/cpu.json'))
errs={};bytree={}
for folder in folders:
    d=read(folder.name)
    s=d['source']
    z=json.loads((root/s/'run.json').read_text())
    assert d['source_state']==digest(root/s/'state.json')==z['state_sha256']
    r=d['rows'][-1]
    assert r['wave']==64 and r['rewrite']['transitions']==14 and r['rewrite']['rewrite_passes']==64
    errs[s]=r['e2_mHa']
    bytree.setdefault(z['parent'],{})[z['tree']]=r['e2_mHa']
assert all(k in bytree[ref] for k in (['native','refined','archived'] if rank==10 else ['native','refined']))
win=min(errs,key=errs.get)
ec=read(ref)['e_c_mHa']
opened=rank==10 or ((ec<=12.65 or errs[win]<21.8) and errs[win]<=22.5)
r=dict(rank=rank,errors=errs,by_endpoint=bytree,winner=win,best_mHa=errs[win],initial_gate_ec_mHa=ec,launch=opened,criterion='minimum unshifted CPU error_2 over matched 64-wave probes')
savejson(HERE/f'selection{rank}.json',r)
print(r)
