# SPDX-License-Identifier: Apache-2.0
"""Attribute cost and pressure at actual source stage boundaries before the affine passes."""
from rotation_lp import *
import qhdl_schedule as schedule
from collections import Counter
import csv,hashlib
import register_allocator as RA
A=ROOT/'analysis'
sha=hashlib.sha256((A/'narrow.kmb').read_bytes()).hexdigest()
ws=A/'qhdl'/sha[:12]
raw,h,xq=B.parse_kmx(A/'cap39.kmx')
new,_,_=B.parse_kmx(A/'narrow.kmx')
stages=json.loads((A/'stages.json').read_text())
# Moving four retirements from the start of END does not cross a
# Toffoli. X-pair cancellation does not change any charged op index in
# the compressed sequence of Toffoli-class gates.
def charges(ops): return [i for i,o in enumerate(ops) if o.code in B.TOFFOLI_LIKE]
r,n=charges(raw),charges(new)
assert [(raw[i].code,raw[i].cond) for i in r]==[(new[i].code,new[i].cond) for i in n]
# Recover exact post-cancellation cuts using the source's X-pair pass.
# Stage gets the four early retirements of q18..q21 in its predecessor.
unmatched={}; drop=set()
for k,o in enumerate(raw):
    if o.code==B.C_X and o.cond<0:
        q=o.q[0]
        if q in unmatched:drop.update([unmatched.pop(q),k])
        else:unmatched[q]=k
    else:
        for q in o.q:unmatched.pop(q,None)
assert len(raw)-len(drop)==len(new)
def mapped(i):return i-sum(k<i for k in drop)+(4 if i==stages[7][1] else 0)
t=schedule.Table.from_workspace(ws)
report=json.loads((ws/'exec/exec_seed1.json').read_text())
w={int(k):v/report['rows'] for k,v in report['sampled'].items()}
zero={int(k):v/report['rows'] for k,v in report.get('zero',{}).items()}
with (ws/'intervals.tsv').open() as f:
    spans=[RA.RegisterSpan(d['address'],1,int(d['start']),int(d['end'])+1) for d in csv.DictReader(f,delimiter='\t')]
allocated=RA.allocate_registers(spans,strategy='birth_asc')
RA.verify_allocation(allocated)
ledger=dict(input=sha,tag_source='source_probe.py -> mirror_blocks',pricing='qhdl_exec seed 1 executed Toffoli-like gates',
            samples=report['rows'],static_register_lower_bound=RA.max_live_qubits(spans),
            google_allocated=allocated.peak_qubits,stages=[])
print('weights',list(report),'allocated',allocated.peak_qubits,flush=True)
for nm,i,j in stages:
    a,b=mapped(i),mapped(j)
    assert sum(i<=k<j for k in r)==sum(a<=k<b for k in n),(nm,a,b)
    costs=schedule.attribute_range(t,a,b,w,zero)
    counts=Counter(map(int,t.prof[a:b]))
    peak=max(counts)
    row=dict(stage=nm,raw=[i,j],ops=[a,b],peak=peak,counts=dict(sorted(counts.items())),charge=costs)
    print(nm,a,b,peak,counts[39],costs['total'],flush=True)
    ledger['stages'].append(row)
(A/'stage_ledger.json').write_text(json.dumps(ledger,indent=2,default=int)+'\n')
