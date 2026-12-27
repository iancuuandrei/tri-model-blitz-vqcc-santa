# SPDX-License-Identifier: Apache-2.0
"""Compare directional costs with an independently reconstructed prior ledger."""
from pathlib import Path
import json
from itertools import chain
ROOT=Path(__file__).resolve().parent
GROUPS={'NORM':['NORM'],'ROOT':['ROOT'],'CENTRE':['CENTRE'],
    'DIV1':['DIV1','DIV1_LOW'],'DIV2':['DIV2','DIV2_LOW'],
    'HO':['FIVE','LIFT','RECOVER'],'MAIN':['BM_HEAD','BM','BM_TAIL'],
    'END + scale':['FOLD_K','END']}
# Aggregate comparison figures in the supplied METHOD and FORENSICS notes.
# These have no effect on circuit compilation.
OLD=[(51,43.5),(35,35),(9,9),(150,183),(122,133.5),(60,83.75),(194,249.25),(173,18.5)]
PUBLIC=[(46,37.78125),(35,35),(9,9),(150,182.5),(121,120),(56,64),(185,212.375),(126,0)]

def read(file):
    d=json.loads(file.read_text())
    stages={row['stage']:row for row in d['stages']}
    assert sorted(chain.from_iterable(GROUPS.values()))==sorted(stages)
    return [tuple(sum(stages[tag][dirn] for tag in g) for dirn in ('forward','reverse')) for g in GROUPS.values()]
def main():
    dst=ROOT/'output'
    price=json.loads((dst/'stages.json').read_text())
    new=read(dst/'stages.json')
    cols=[]
    def extend(data):
        return data+[tuple(map(sum,zip(*data)))]
    for key,base,current,ref in zip(list(GROUPS)+['Total'],extend(OLD),extend(new),extend(PUBLIC)):
        row=dict(stage=key)
        for label,(a,b) in [('reference',base),('current',current),('V30',ref)]:
            row[label]=dict(forward=a,reverse=b,sum=a+b)
        for label in ('reference','V30'):
            row['delta_'+label]={k:row['current'][k]-row[label][k] for k in ('forward','reverse','sum')}
        cols.append(row)
        print('|',key,'|',*[f'{a:g} / {b:.6f}'.rstrip('0').rstrip('.')+' |' for a,b in (base,current,ref)],sum(current), '|',sum(current)-sum(base),'|',sum(current)-sum(ref),'|')
    assert cols[-1]['current']['sum']==price['expected_toffolis']
    gaps={str(x):(price['expected_score']-x)/36 for x in [62965.17,58597.44,57800]}
    result=dict(stages=cols,required_savings_at_fixed_phase_cost=gaps,
        convention="V30 has inferred cuts. END is reported as an inclusive total and shown under forward.")
    (dst/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(gaps)
if __name__=='__main__':main()
