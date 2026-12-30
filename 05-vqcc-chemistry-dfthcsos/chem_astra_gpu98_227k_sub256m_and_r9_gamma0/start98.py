# SPDX-License-Identifier: Apache-2.0
"""Astra 98. Hash-verified local-only imports of the two cold branches."""
from pathlib import Path
import hashlib, json, shutil, sys
from working_set import limit_rss,peak_rss
limit_rss(1038)
from receipt92 import checkenv, load, digest, states, HERE, savejson, PINS
from evaluate95 import evaluate,Raw
checkenv()
root=HERE.parent
d96=root/'chem_astra_gpu96_2xcont_shl1280_disjoint_sub255m'
d90=root/'chem_astra_gpu90_r10_r9_leafcure'
starts=[('start137',d96,'runs/depth/k137','f3a9915bb4bba99db8f98992def6aa5ec87070e1eee95856c5befe65c47b65d4','runs/depth/k137/cpu.json','f6628204147383f001176ae8a7800fef7a252df093cd1fbd8fd088ea9ac0d32e',137,11.055469768246628,11,37),('start9',d90,'runs/C/continuous/phase5','b6432a28192acc6ca55cfead6e4721aee7215753533f3d70287157f51a0bdc77','runs/C/continuous/report.json','2a8caa668b3e360e22825af484a09496ea4719a4aa18117f57b51ba08eab2d69',62,14.762633064491192,9,48)]
(HERE/'runs').mkdir(exist_ok=True)
for name,base,src,h,report,rh,steps,err,R,C in starts:
    path=base/src
    assert digest(path/'state.json')==h and digest(base/report)==rh
    meta=json.loads((base/report).read_text())
    assert meta.get('state_sha256',meta.get('sha256'))==h
    assert abs(meta.get('gap_corrected',meta)['e_c_mHa']-err)<1e-8
    assert set(json.loads((path/'state.json').read_text()))=={'u','w','edges','tie'}
    z=states.read(path)
    assert z['w'].shape==(R,127,C)
    dest=HERE/'runs'/name
    if not dest.exists():
        assert states.save(dest,**z)==h
    assert digest(dest/'state.json')==h
    states.read(dest)
    shutil.copyfile(base/report,dest/'parent.json')
    savejson(dest/'run.json',dict(folder=name,source=str(path.relative_to(root)),report_sha256=rh,steps=steps*1000,state_sha256=h,shape=list(z['w'].shape),seed=42,beta='source',expected_mHa=err))
    print(name,h,flush=True)
inputs=load()[0]
print('reference',PINS,flush=True)
raw=Raw();raw.dual()
for name,*_ in starts:
    folder=HERE/'runs'/name
    evaluate(folder,raw,inputs)
    cpu=json.loads((folder/'cpu.json').read_text())
    assert abs(cpu['e_c_mHa']-cpu['expected_mHa'])<1e-7
print('verified',peak_rss())
