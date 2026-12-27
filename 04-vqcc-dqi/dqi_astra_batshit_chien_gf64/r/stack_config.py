# SPDX-License-Identifier: Apache-2.0
"""Bound stack adjustments to a new, source-only m4 workspace."""
from prepare import replace,write
from pathlib import Path
folder=Path('stack')
p=folder/'run.py'
write(p,replace(p.read_text(),'--norm-pay --first-tail','--norm-pay --free-norm-pay --first-tail'))
p=folder/'code/component.py'
s=replace(p.read_text(),'import fusion_core','import stack_core as fusion_core\nsys.modules["fusion_core"]=fusion_core')
s=replace(s,'fusion_core.install(V7, CE, inst, a.out)','''fusion_core.install(V7, CE, inst, a.out)
import gap_kernels, phase6
gap_kernels.install(V7, CE, inst, a.out)
phase6.install(V7)''')
s=replace(s,'fusion_core.report(a.out)','''fusion_core.counts["phase79"]=phase6.calls
fusion_core.report(a.out)
assert phase6.calls==17, phase6.calls''')
write(p,s)

