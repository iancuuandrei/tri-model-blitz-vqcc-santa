# SPDX-License-Identifier: Apache-2.0
"""Freeze the already-specialized V2 Python source. Remove host paths and one-time edits."""
from pathlib import Path
import re
def save(p,s):p.write_text(s,encoding="utf-8",newline="\n")
def sub(p,a,b):
 p=Path(p);s=p.read_text();assert s.count(a)==1,(p,a);save(p,s.replace(a,b))
for p in (Path("stack/code/component.py"), Path("stack/code/confluent_ext.py")):
 s=p.read_text()
 s=re.sub(r"'/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b/stack/([^']+)'",r"str(__import__('pathlib').Path(__file__).resolve().parents[1] / '\1')",s)
 if p.name=='component.py':
  s='\n'.join(l for l in s.splitlines() if not l.startswith(('old_ext.write_text','import symmetric_debts;','terminal_guard.patch(')))+'\n'
  s=s.replace('b = trace.Meter(km.CircuitBuilder(), a.out);', '''import return_pass
return_pass.install(V7, CE, inst, NPC)
from charge_trace import Audit
b = Audit(km.CircuitBuilder(), a.out);''')
 save(p,s)
sub('source_cache.py',"Path(__file__).resolve().parents[3]/'00-alphaevolve-arena/research/sota_repos/manwithacat-voodoo/vendor/syed-asad-ali-v12/dqi_source.zip'","Path(__file__).resolve().parent/'vendor/dqi_source.zip'")
sub('instrumentation.py',"base.parents[2]/'00-alphaevolve-arena/research/sota_repos/google-vqcc-compilers/src/cirq_gf2_tower.py'","base/'vendor/scripts/cirq_gf2_tower.py'")
p=Path('post.py')
s=p.read_text()
s=s[:s.index('REPOS=')]+"tools=ROOT/'vendor/scripts'\nsys.path.insert(0,str(tools))\n"+s[s.index('import qhdl_kmb'):]
save(p,s)
