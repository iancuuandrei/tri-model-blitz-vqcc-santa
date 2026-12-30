# SPDX-License-Identifier: Apache-2.0
"""Single CUDA-hidden process. Read only snapshots sealed in the GPU ledger."""
from evaluate95 import *
checkenv()
root=HERE/'runs'/sys.argv[1]
total=int(sys.argv[2])
raw=Raw();raw.dual()
inputs=load()[0]
n=0;t=time.monotonic()
while n<total:
    f=root/'events.jsonl'
    if f.exists():
        events=[json.loads(line) for line in f.read_text().splitlines() if line.endswith('}')]
        for r in (v for v in events if v['tag']=='checkpoint'):
            p=root/r['folder']
            if (p/'cpu.json').exists():continue
            assert digest(p/'state.json')==r['state_sha256']
            evaluate(p,raw,inputs);t=time.monotonic()
        n=sum((root/r['folder']/'cpu.json').exists() for r in events if r['tag']=='checkpoint')
    if n<total:
        if time.monotonic()-t>1000:raise TimeoutError(root)
        time.sleep(3)
print('matched',n,cpu_info())
