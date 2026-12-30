# SPDX-License-Identifier: Apache-2.0
"""Change the executable atomically only between rounds; a running process is unaffected."""
from pathlib import Path
import psutil, json, hashlib, subprocess, sys, re, datetime, os
root=Path(__file__).resolve().parents[1]
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
v=sys.argv[1]
assert v.isidentifier()
prev=read(root/'active.json')
assert sha(root/prev['binary'])==prev['sha256']
assert prev['binary']!=v+'.exe'
doc=read(root/'results'/(v+'_build.json'))
exe=root/doc['binary']
assert exe.name==v+'.exe' and exe.parent==root and sha(exe)==doc['sha256'] and sha(root/(v+'.cpp'))==doc['cpp_sha256']
check=subprocess.run([exe,'--self-test'],capture_output=True,check=True,text=True,cwd=root)
assert check.stdout==doc['self_test'] and not check.stderr
assert 'bad=0' in check.stdout and 'ALL REGRESSION' in check.stdout
sys.path.insert(0,str(root))
import verify_and_benchmark as verify
s=verify.scan()
cfg={'binary':exe.name,'sha256':sha(exe)}
entry={'time':datetime.datetime.now().astimezone().isoformat(),'from':prev,'to':cfg,'ledger':s}
print(json.dumps(entry))
tmp=root/'active.next'
with tmp.open('x')as f:json.dump(cfg,f)
assert prev==read(root/'active.json')
tmp.replace(root/'active.json')
with (root/'logs'/'releases.jsonl').open('a')as f:f.write(json.dumps(entry)+'\n')
