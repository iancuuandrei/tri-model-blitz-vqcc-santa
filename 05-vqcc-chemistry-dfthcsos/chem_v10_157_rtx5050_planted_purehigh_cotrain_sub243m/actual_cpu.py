# SPDX-License-Identifier: Apache-2.0
from probe import compare
import numpy as np
from pathlib import Path
for label,batches in [('cpu_P7_m16_35',[8,9]),('cpu_P9_mix_35',[7,9]),('cpu_P11_sota_35',[12,14])]:
    q=np.load('checks/'+label+'.npz')['angle_words'].reshape(-1,15,5)
    for k in batches:
        name=f'actual_{label}_b{k}'
        if not Path('probe/'+name+'.json').exists():compare(q[:,k-1],q[:,k],name)
