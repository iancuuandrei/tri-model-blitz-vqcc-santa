# SPDX-License-Identifier: Apache-2.0
import json,pathlib,os,subprocess
from pathlib import Path
for label in ['resume','cpu15','host35','full15','full35','scan37','promote','floor1verify','floor4verify','archive','all1','all2']:
    path=Path(f'logs/{label}.txt')
    error=path.with_suffix('.err')
    if not path.exists():continue
    s=path.read_text().splitlines()
    if s:
        row=s[-1]
        if row.startswith('{"time":'):
            entry=json.loads(row);row=str({k:v for k,v in entry.items() if k in ['kind','j','elapsed','fit','e2','error','phase','stage','e_c_mHa']})
        print(label,row[:119])
    if error.exists() and 'Traceback' in error.read_text():print('ERROR',error.read_text()[-360:])
print(Path('logs/device.csv').read_text().splitlines()[-1])
print('best',json.loads(Path('receipts/best.json').read_text())['score'])
print('raw',len(list(Path('receipts').glob('*.raw.json'))))

