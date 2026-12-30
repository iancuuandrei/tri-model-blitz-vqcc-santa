# SPDX-License-Identifier: Apache-2.0
"""Isolate the Apache #149 dense-to-H1 workflow and bind paths to this workspace."""
from pathlib import Path
import ast,shutil,hashlib,json
root=Path.cwd()
src=next(root.parent.glob('chem_v10_149_*'))
dest=root/'bank'
seen=set()
pins={}
def copy(name):
    if name in seen:return
    seen.add(name)
    p=src/name
    if not p.is_file():return
    if p.suffix=='.py':
        text=p.read_text(encoding='utf-8-sig')
        assert 'Apache-2.0' in text,name
        for n in ast.walk(ast.parse(text)):
            if isinstance(n,ast.Import): 
                for a in n.names:copy(a.name+'.py')
            elif isinstance(n,ast.ImportFrom):copy(n.module+'.py')
        if name=='readback.py':
            text='# Modified by #157 to resolve the official package from the subdirectory.\n'+text.replace('HERE.parents[1]','HERE.parents[2]')
        (dest/name).write_text(text,encoding='utf8')
    else:shutil.copyfile(p,dest/name)
    pins[name]=hashlib.sha256(p.read_bytes()).hexdigest()
for m in ('arms149.py','fcicache90.py','LICENSE','NOTICE','NOTICE83','NOTICE89','NOTICE92','NOTICE93','NOTICE101','NOTICE106','NOTICE148','dual144.npz','bank98.dll','bank_solver82_v2.dll','price98.dll','quad96.dll','local92.dll','coset93.dll','greedy144.dll','chain.dll','speed83.dll','swaps92.dll','tags96.dll','tags144.dll','pair96.dll','trellis96.dll','soft144.dll'):
    copy(m)
(dest/'source.json').write_text(json.dumps(pins,indent=2))

