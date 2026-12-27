# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('rare.py')
s=p.read_text()
p.write_text(s[:s.index('from front')]+'from core import *\nfrom logic import *\nfrom prefix import compact\n'+s[s.index('def cols'):s.index('def vars_for')]+s[s.index('def synth'):s.index('@lru_cache')]+s[s.index('def cost'):s.index('if __name__')],newline='\n')
p=Path('scale.py');s=p.read_text()
s=s[:s.index('CODE =')]+"""from functools import lru_cache

@lru_cache(None)
def specs(name):
    from modelscale import rare_signals
    from lift import config
    return rare_signals(config(name))

"""+s[s.index('def project'):s.index('if __name__')]
p.write_text(s.replace('c.cx(j, P[0])','c.cx(i, P[0])').replace('word + v[:3]','word + v[:len(v)-4]'),newline='\n')
p=Path('heads.py');s=p.read_text().replace('for j in [22,23,24,21]:','for j in ([22,23,24,21] if m==6 else [22,23,24]):')
p.write_text(s,newline='\n')
