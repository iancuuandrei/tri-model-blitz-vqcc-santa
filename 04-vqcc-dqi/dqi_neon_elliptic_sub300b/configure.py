# SPDX-License-Identifier: Apache-2.0
"""Install the local experimental source hooks. No external circuit is read."""
from pathlib import Path
from prepare import replace, write
p=Path('fusion/run.py')
write(p,replace(p.read_text(),'--norm-pay --first-tail','--norm-pay --free-norm-pay --first-tail'))
p=Path('fusion/code/component.py')
write(p,replace(p.read_text(),'fusion_core.install(V7, CE, inst, a.out)',"""fusion_core.install(V7, CE, inst, a.out)
import gap_kernels
gap_kernels.install(V7, CE, inst, a.out)"""))
