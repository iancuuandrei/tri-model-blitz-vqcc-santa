# SPDX-License-Identifier: Apache-2.0
# Local adaptation of #77 high-bank scheduler to the 1,346-address case.
import re
from pathlib import Path
s=Path('leaders.py').read_text()
i=s.index('def solve_m8_paired_planes(')
s=s[:i]+re.sub(r'\b(184|185|1472|1473)\b',lambda m:{'184':'169','185':'170','1472':'1352','1473':'1353'}[m[0]],s[i:])
Path('short_leaders.py').write_text('# Modified 2026 V7-APEX for 169 full banks plus one additional address.\n'+s)
p=Path('apex.py')
p.write_text(p.read_text().replace('os.environ[key] = "1"','os.environ[key] = "2"'))
p=Path('restore.py')
p.write_text('# Modified 2026 V7-APEX: use the strict requested cap in both frames.\n'+p.read_text().replace('cut=.019985','cut=.020').replace("return rec['passes_chemistry'] and","return rec['gate'] and"))
