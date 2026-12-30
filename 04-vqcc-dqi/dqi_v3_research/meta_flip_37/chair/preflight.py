# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys, subprocess, os, json
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import verify_and_benchmark as v
from collections import Counter
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
s=v.scan()
print(json.dumps(s,indent=2),flush=True)
assert sum(s['verified_bank'].values())==77 and s['rank']==v.base
wrong=root/'tmp'/'wrong.dat'
lines=next(v.seeds.glob('wr12_seed*.txt')).read_text().splitlines()
for name,rows in [('corruption',[lines[0],lines[1].rsplit(' ',1)[0]+' '+ ('1' if lines[1].split()[-1]!='1' else '2'),*lines[2:]]), ('count',lines[:-1]),('mask',[lines[0],'4096 1 1',*lines[2:]]),('zero',[lines[0],'1 0 1',*lines[2:]])]:
    wrong.write_text('\n'.join(rows)+'\n')
    try:v.check(wrong,'wr12')
    except ValueError: print('rejected',name)
    else: raise AssertionError(name)
subprocess.run([root/'src'/'meta_flip_forge.exe','--self-test'],check=True)
(root/'results'/'bank_check.json').write_text(json.dumps(s,indent=2)+'\n')
