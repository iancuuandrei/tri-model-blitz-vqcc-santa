# SPDX-License-Identifier: Apache-2.0
"""Measured transitions of finished chemistry tables. This is diagnostic only."""
from probe import compare
import numpy as np,sys
from pathlib import Path
for label,batch in [('P7_m16_35',8),('P7_m16_35',9),('P9_mix_35',7),('P9_mix_35',9),('P11_sota_35',12),('P11_sota_35',14),('shared7_37',8)]:
    path=Path('checks')/(label+'.npz')
    name=f'actual_{label}_b{batch}'
    if path.exists() and not (Path('probe')/(name+'.json')).exists():
        q=np.load(path)['angle_words'].reshape(-1,15,5)
        compare(q[:,batch-1],q[:,batch],name)
