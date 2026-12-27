# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Translate the raw generator's complete stack trace into reconciled gate ledgers."""
import json,csv,sys
from pathlib import Path
from collections import Counter
import hashlib
def run(root,output):
    stack=root/'stack'
    load=lambda path:json.loads(path.read_text())
    selected=load(stack/'lowering.json')['selected']
    ledger=load((root/selected).with_suffix('.resources.json'))
    raw=load(stack/'full.resources.json')
    paths=load(stack/'calls.json')
    assert load(stack/'lowering.json')['sha256']==ledger['sha256']
    with (root/selected).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==ledger['sha256']
    output.mkdir(exist_ok=True,parents=True)
    by_stage=Counter()
    for row in paths:by_stage[row['stage']]+=row['static_T']
    with (output/'charge_paths.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['stage','charged_static','attribution','source_path'])
        for row in paths:writer.writerow([row['stage'],row['static_T'],'raw generator',row['path']])
        for a,b in zip(raw['stages'],ledger['stages'],strict=True):
            s=a['stage']
            assert s==b['stage'] and by_stage[s]==a['static_T'],(s,by_stage[s],a['static_T'])
            if s=='terminal_return':
                lower=load(stack/'lowering.json')
                r=lower['retain']['toffolis_saved']
                m=lower['merged']
                rank=lower['rankmerge'].get('toffolis_removed',0)
                rest=a['static_T']-b['static_T']-r-m-rank
                assert rest>=0
                for title,k in [('retained duplicate products',r),('merged ANDs',m),('shared controls',rank),('measurement changes',rest)]:
                    if k:writer.writerow([s,-k,'postpass',title])
            elif s in ('extract','extract_return'):
                lower=load(stack/'lowering.json')
                r=lower.get('cached',{}).get(s,0)
                assert a['static_T']-b['static_T']==r
                if r:writer.writerow([s,-r,'postpass','cache11.py verified product reuse'])
            elif s in ('terminal','converter'):
                delta={'terminal':42,'converter':273}[s]
                assert a['static_T']-b['static_T']==delta
                writer.writerow([s,-delta,'postpass','jet_macros.py + apply_jet.py'])
            else:assert a['static_T']==b['static_T']
    with (output/'charge_paths.csv').open(encoding='utf-8') as f:
        records=list(csv.DictReader(f)); total=sum(int(r['charged_static']) for r in records)
        assert total==ledger['static_T']
    stages={r['stage']:r for r in ledger['stages']}
    assert ledger['Q']==ledger['emitter_peak']==889
    with (output/'stage_pairs.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['stage','forward_static','reverse_static','reverse_conditional','static_difference'])
        for s in ('extract','terminal','synthesis','converter'):
            a,b=stages[s],stages[s+'_return']
            w.writerow([s,a['static_T'],b['static_T'],b['conditional_T'],b['static_T']-a['static_T']])
    print(ledger['sha256'],total,'checked against',len(paths),'paths')
if __name__=='__main__':run(Path(__file__).resolve().parent,Path(sys.argv[1]))
