# SPDX-License-Identifier: Apache-2.0
"""Build a small reproducible evidence ledger from the source-cap trials and the upstream cover."""
import json,re,hashlib
from pathlib import Path
from generator import ROOT,sha
A=ROOT/'analysis'
squeeze=next((ROOT/'upstream').rglob('dq18c_w.aff/svc/squeeze_1.log'))
T=[]
for n in [34,35,36,37,38,39]:
    for mode in ['cap','partial','hybrid']:
        path=A/('partial38b.log' if mode=='hybrid' else f'{mode}{n}.log')
        if not path.exists() or (mode=='hybrid' and n!=38):continue
        txt=path.read_text(encoding='utf-8')
        args=[str(n)]
        if mode!='cap':args+=['H1=39','END=39']
        record=dict(cap=n,source_args=args,env={'FC18_C1':'1'} if mode=='hybrid' else {},
                    log_sha256=sha(path),last_stage=next((k for k in reversed(txt.splitlines()) if k.startswith('tag ')),None),
                    last_line=txt.strip().splitlines()[-1])
        m=re.search(r'toff ([0-9.]+) width (\d+)',txt)
        if m:record.update(expected=float(m[1]),raw_labels=int(m[2]))
        T.append(record)
log=squeeze.read_text()
out=dict(trials=T,script='source_probe.py',cover=dict(sha256=sha(squeeze),
        lines=[l for l in log.splitlines() if l.startswith(('declared ','candidate ','of them ','chosen ','uncovered ','NO CHILD:'))]))
(A/'width_attempts.json').write_text(json.dumps(out,indent=2)+'\n')
print(len(T),'trials')
