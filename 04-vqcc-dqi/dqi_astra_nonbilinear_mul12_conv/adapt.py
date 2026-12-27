# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from prepare import replace,write
p=Path('stack/code/component.py')
s=p.read_text()
needle='wave3.install(V7, CE, inst, a.out)'
write(p,replace(s,needle,needle+'\nimport meter_ops\nmeter_ops.isolate(V7,trace,km,a)'))
