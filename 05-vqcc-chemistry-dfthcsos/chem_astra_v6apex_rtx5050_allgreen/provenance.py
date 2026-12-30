# SPDX-License-Identifier: Apache-2.0
from physics import HERE,savejson,digest
from readback import PINS
from resources import COST_PIN,VERIFY_PIN
import zipfile,ast
v=HERE.parent/'chem_astra_v5apex_rtx5050_allgreen'
p=v/'source.zip'
assert digest(p)=='91e6ec8790dd7ba5c6d8ba68b650afceba228c4810ee2e708657c88feaf0d5b7'
with zipfile.ZipFile(p) as z:
    assert not any(n.lower().endswith(('.npz','.npy','.dll','.pt','.pkl','.ckpt')) for n in z.namelist())
n=HERE.parent/'chem_neon61_allgreen_753092_sub255m'/'RESULTS.md'
savejson(HERE/'DEPENDENCIES.json',dict(official=dict(PINS,cost_model=COST_PIN,verifier=VERIFY_PIN),
    reference_text_and_code={str(k.relative_to(HERE.parent)):digest(k) for k in (p,v/'RESULTS.md',n)},
    inherited_source_notices='notices/V5_DEPENDENCIES.json',
    training_inputs=['FeMoCo76o113e.fcidump','FeMoCo76o113e.fixed_shifts.npz'],external_trained_arrays=[]))
for path in HERE.glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8-sig'))
print('Source syntax and archive provenance PASS')
