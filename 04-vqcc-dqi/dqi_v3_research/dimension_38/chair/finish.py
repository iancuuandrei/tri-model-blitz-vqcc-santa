# SPDX-License-Identifier: Apache-2.0
"""Repair the interrupted derivation without accepting incomplete output."""
from qualify import *
p=psutil.Process()
if psutil.cpu_count()>6:p.cpu_affinity([4])
assert len(p.cpu_affinity())==1
name='pickB_38601'
seal=json.loads((res/'rescue_build.json').read_bytes())
exe=tmp/'qualify.exe'
assert verify_deps()==seal['front'] and sha(exe)==seal['exe']
for k,v in seal['source'].items():assert sha(chair/k)==v
assert not any(f.name().lower()=='qualify.exe' and Path(f.exe())==exe for f in psutil.process_iter(['name']) if str(f.info['name']).lower()=='qualify.exe')
partial=res/'interrupted_pick38601'
assert not partial.exists()
partial.mkdir()
for suffix in ('.tsv','.wins'):
    f=res/('cert_'+name+suffix)
    assert f.stat().st_size=={'.tsv':0,'.wins':4115}[suffix]
    (partial/f.name).write_bytes(f.read_bytes())
    assert sha(partial/f.name)==sha(f)
cost=run(exe,name,'retry_',60000000,timeout=1200)
rows=(res/('retry_'+name+'.tsv')).read_text().splitlines()[1:]
oks={line.split()[0] for line in rows if int(line.split()[3])>=0}
f=res/('retry_'+name+'.wins')
assert len(rows)==96 and {x.split()[0]for x in f.read_text().splitlines()}==oks
oldw=(partial/('cert_'+name+'.wins')).read_bytes()
assert f.read_bytes().startswith(oldw)
for suffix in ('.tsv','.wins'):
    f=res/('cert_'+name+suffix)
    assert sha(f)==sha(partial/f.name)
    f.write_bytes((res/('retry_'+name+suffix)).read_bytes())
save(res/'retry.json',dict(only=name,cost=cost,verified_earlier_bytes=len(oldw),work=60000000,rows=len(rows),witnesses=len(oks)))
print(cost)
