# SPDX-License-Identifier: Apache-2.0
"""Repeat recovery only for the arms started before fixed-word coefficient anchoring."""
from queue96 import *
pairs=[('A0',16),('B1mixs',18),('A1soft',16),('B1',18),('A1mixr',15),('A1',19),('B2',14),('B3',12),('A2',13),('A3',13)]
tasks=[]
for arm,steps in pairs:
    base=D/'arms'/arm
    if (D/'arms'/(arm+'w')/'report.json').exists():continue
    tasks.append(('arms_'+arm+'w',['rebase96.py',arm,steps]))
with (D/'commands96.jsonl').open('a') as f:print(json.dumps(dict(jobs=[t[1] for t in tasks],workers=3)),file=f)
queue(tasks,3)

