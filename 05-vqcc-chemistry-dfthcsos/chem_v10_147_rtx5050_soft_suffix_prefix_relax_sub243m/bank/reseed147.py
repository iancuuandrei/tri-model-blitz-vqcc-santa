# SPDX-License-Identifier: Apache-2.0
"""Replay measured native conjunction indices. Validate all control and word equations again."""
import re
from pathlib import Path
import sys
which=sys.argv[1]
src=Path('delayed147.py' if which=='d' else 'lock147.py').read_text()
build=Path('long147.py' if which=='d' else 'zero147.py').read_text()
new='cached'+which+'147'
src=src.replace('            got = _steer_192(H_steer, live, rem_lock, rng, step_bud, 1)',"""            import re,os
            key=os.environ['TRACE147']
            trace=(Path(__file__).parent.parent/'logs'/(key+'.log')).read_text()
            observed={int(a):int(b.replace(',','')) for a,b in re.findall(r'lock HIT d=(\\d+) .*?steps=([\\d,]+)',trace)}
            if d_cur in observed:step_bud=-observed[d_cur]
            got = _steer_192(H_steer, live, rem_lock, rng, step_bud, 1)
            if step_bud<0:assert got and got[3]==-step_bud""")
src=src.replace('assert len(d._span(protect+free_steer))<len(live)','assert len(d._span(protect+free_steer))<len(live)')
Path(new+'.py').write_text(src)
build=build.replace('from delayed147','from '+new).replace('from lock147','from '+new).replace('allow_stalls=False','allow_stalls=True').replace('    print(k,args,flush=True)',"""    os.environ['TRACE147']='"""+which+"""'+str(alt)
    print(k,args,flush=True)""")
Path('use'+which+'147.py').write_text(build)
