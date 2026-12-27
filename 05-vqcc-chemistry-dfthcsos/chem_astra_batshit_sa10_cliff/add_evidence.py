# SPDX-License-Identifier: Apache-2.0
"""Attach the full comparison of screened proposed shapes to the methods."""
from pathlib import Path
import json,csv
def augment():
    p=Path('METHOD.md');s=p.read_text(encoding='utf-8')
    data=json.loads(Path('RESULTS.json').read_text())
    rows={(tuple(r['shape']),r['bits']):r for r in data['experiments']['quantized'] if 'cuda_abs_delta' in r}
    with open('highlight.csv',newline='') as stream:
        costs={(int(r['R']),int(r['B']),int(r['C'])):r for r in csv.DictReader(stream) if int(r['J'])==5 and int(r['brot'])==7}
    text="""## Quantized results for the proposed shapes

All entries in the three error columns are measured two-body errors in mHa using the official angle-word function after joint fitting. The projection column is a lower bound with those particular seven-bit directions held fixed. The two preparation columns use seven bits and five words per batch.

| R × B × C | 6 bits | 7 bits | 8 bits | 7-bit projection floor | T_heur | Q_total |
|---|---:|---:|---:|---:|---:|---:|
"""
    for key in [(10,94,38),(12,79,32),(15,63,26),(16,59,24),(30,31,13)]:
        c=costs[key]
        text+='| '+' × '.join(map(str,key))+' | '+' | '.join('%.3f'%(1000*rows[key,b]['metrics']['error_2']) for b in (6,7,8))+' | %.3f | '%(1000*rows[key,7]['word_bound']['lower'])+c['T_heur']+' | '+c['Q_total']+' |\n'
    text+="""
All 15 errors in the table exceed the 20 mHa limit. The smallest measured value among these joint fits is still more than six times the threshold. Only accepted numerical inputs reached chemistry compilation. The compiler tests in the development directory used separately labeled synthetic arrays.

"""
    s=s.replace('## How the selected fit crossed the gate',text+'## How the selected fit crossed the gate')
    s=s.replace('This run does not establish a second bit-identical training replay on a fresh machine.','The isolated replay used the same host. Cross-machine portability remains untested.')
    p.write_text(s,encoding='utf-8')
if __name__=='__main__':augment()

