# SPDX-License-Identifier: Apache-2.0
"""A real m16 transition also needs B13 to carry the protected residues."""
from snap import *
from raw156 import raw_check
from t_hyperplane import contract_general
from dfthcsos.verify import passes_accuracy
files=[]
for n in ('37','35'):
    trial(n,'C',2,16,8)
    path=Path(f'chem/C_{n}_2_16_8.npz');files.append(path)
    q=np.load(path)['angle_words'];d=q[:,65:70]^q[:,70:75]
    rank=len(contract_general(d[128:],low_bits=4)[1])
    assert rank==16
    print('observed core rank',rank,'including prefix',len(contract_general(d,low_bits=4)[1]),cap(),flush=True)
raw_check.run(files)
for p in files:
    d=json.loads(p.with_suffix('.raw.json').read_text())
    assert d['chemistry_pass']==bool(passes_accuracy(d['metrics']))
    assert abs(d['metrics']['error_2']-json.loads(p.with_suffix('.json').read_text())['post']['error_2'])<1e-10

