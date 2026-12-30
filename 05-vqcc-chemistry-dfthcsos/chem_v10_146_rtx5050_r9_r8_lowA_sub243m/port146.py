# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
src=next(Path.cwd().parent.glob('chem_v10_144_rtx5050_*'))
def adapt(f,changes):
 s=(src/f).read_text()
 for old,new in changes:
    assert old in s,old
    s=s.replace(old,new)
 (Path('bank')/f).write_text('# Adapted by #146 for non-singleton partial banks and stricter limits. SPDX-License-Identifier: Apache-2.0\n'+s)
adapt('shape144.py',[("in (0,1)", "in (0,1,3,12)")])
adapt('readback.py',[("HERE.parents[1]", "HERE.parents[2]")])
adapt('working_set.py',[("min(mib,1034)","min(mib,975 if __import__('os').getenv('SEARCH144') else 202)")])
adapt('project96.py',[('    H=bank.null(GP);', '''    if len(inp)%16:
        pad=(-len(inp))%16
        ans=omega_delta(np.pad(inp,((0,pad),(0,0),(0,0))),np.pad(h,((0,pad),(0,0),(0,0))),shortlist,options)[:len(inp)]
        bank.materialize(bank.pack5(ans),GP,12)
        return ans
    H=bank.null(GP);'''),('range(0,N-1,16)','range(0,N,16)')])
adapt('coset144.py',[(' H=bank.null(GP);',''' if len(inp)%16:
    pad=(-len(inp))%16
    ans=omega(np.pad(inp,((0,pad),(0,0),(0,0))),np.pad(h,((0,pad),(0,0),(0,0))),shortlist,options)[:len(inp)]
    bank.materialize(bank.pack5(ans),GP,12)
    return ans
 H=bank.null(GP);''')])
adapt('portfolio144.py',[(' a=designs()',""" a=designs()
 a.update(B1fit=specs([4,6,8,10],20,[12,14],seed=696),
          F3=specs([],20,[10,12,14],seed=966),
          F4=specs([8,10],20,[12,14],seed=966),
          F5=specs([6,8,10],20,[12,14],seed=966))""")])
g=Path('guard135.py').read_text()
g=g[:g.index('    from common import log')]+'''    sample("startup")
    threading.Thread(target=watch,daemon=True).start()
'''
Path('bank/interlock.py').write_text(g)
s=(src/'engine144.py').read_text()
s=s[:s.index(' global t,handle')]+''' global t
 import interlock
 interlock.start135()
 import torch as t
'''+s[s.index(" stats('startup')"):]
s=s.replace('1940<<20','1540<<20').replace('a<=2800','a<=2200')
Path('bank/engine144.py').write_text('# Modified for #146. SPDX-License-Identifier: Apache-2.0\n'+s)
