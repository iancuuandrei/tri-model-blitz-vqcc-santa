# SPDX-License-Identifier: Apache-2.0
"""Replay classical gate guards independently using the three common salts."""
from account import account,root
import json
from validate import SALTS
path='stack/local/first.kmb'
for i,salt in enumerate(SALTS[:3]):
    out=root/'receipts/counts'
    receipt=root/f'receipts/candidate/engine-{i}.json'
    result=account(path,out,receipt,salt)
    (out/f'charged-{i}.json').write_text(json.dumps(result,indent=2))
    print(i,result['total'])
