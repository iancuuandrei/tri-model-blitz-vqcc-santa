# SPDX-License-Identifier: Apache-2.0
from archive36 import *
sys.path.insert(0,str(LAB/'source76'))
import diagnose63 as d,chart63 as c
from isolation63 import checked
d.order=tuple(read(OLD/'RESULTS.json')['extract_order'])
def cases():
    for k in (2,4):yield from [z['sample'] for z in read(ROOT/'tmp'/f'diagnose-008850d0c956-engine-{k}.json')]
def classify(row,places):
    try:
        r=d.trace(row,places)
        if 'failed' not in r:r=checked(row,places)
    except Exception as e:
        return {'failed':str(e)}
    return {k:v for k,v in r.items()if k in ('failed','rt','place','regular','zero_denominator','zero_at_level','flags','bad','isolated_second','lost_heads')}
if __name__=='__main__':
    for r in cases():print(r['batch'],r['lane'],classify(r,c.places()))
    print('order',d.order,c.places())
