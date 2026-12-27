# SPDX-License-Identifier: Apache-2.0
"""Regenerate the earlier source release and compare the preserved arithmetic blocks."""
from pathlib import Path
import subprocess,sys,json,hashlib
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
code="""
from core import Tape
from front import front_start,div1
import json,hashlib
c=Tape(36)
F,d,v=front_start(c)
D=div1(c,d,v)
def h(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
print(json.dumps(dict(forward=h(c.ops),reverse=h(c.rev(c.ops)),registers=h([F,D,v,c.free]),stages=c.summary())))
"""
def run(folder,args):
    p=subprocess.run([sys.executable,'-I','-B','-c',"import sys,runpy;sys.path.insert(0,'.');sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",*args],cwd=folder,capture_output=True,text=True)
    if p.returncode:print(p.stdout,p.stderr)
    p.check_returncode()
    return p.stdout
def terms(folder):
    g=subprocess.check_output([sys.executable,'-I','-B','-c',"import sys;sys.path.insert(0,'.')\n"+code],text=True,cwd=folder)
    return json.loads(g)
base=R/'base34'
for args in (['rebuild.py','manifest'],['build.py'],['ledger.py','output'],['rebuild.py']):
    run(base,args)
orig=terms(base);ours=terms(R/'src')
assert ours==orig
a=json.loads((base/'output/stages.json').read_text())
b=json.loads((R/'src/output/stages.json').read_text())
assert a['kmb_sha256']=='7512e3a00f6389b539ffc6880bc86c02e4065d3bd34dd3df1f5d3b8bf7fc3133'
assert a['expected_toffolis']==1521 and b['expected_toffolis']==1510
rows=[]
for x,y in zip(a['stages'],b['stages']):
    assert x['stage']==y['stage']
    rows.append(dict(stage=x['stage'],before=x['expected'],after=y['expected'],saving=x['expected']-y['expected']))
r=dict(base34_kmb=a['kmb_sha256'],new_kmb=b['kmb_sha256'],unchanged_prefix=orig,
       source34_recreated=True,base34_expected=a['expected_score'],new_expected=b['expected_score'],
       raw_products_saved=a['expected_toffolis']-b['expected_toffolis'],
       phase_equivalents_saved=a['rotation_equivalents']-b['rotation_equivalents'],
       score_delta=a['expected_score']-b['expected_score'],changes=rows)
(R/'logs/prefix_comparison.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))

