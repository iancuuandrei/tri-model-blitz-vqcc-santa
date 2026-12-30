# SPDX-License-Identifier: Apache-2.0
"""Bounded local CPU queue with durable, isolated receipts."""
import os,sys,time,json,subprocess
from working_set import limit_rss
limit_rss(1038)
from pathlib import Path
from queue96 import queue,D
def run():
    output=sys.argv[1]
    count=int(sys.argv[2])
    assert 1<=count<=6
    items=[s.split('/') for s in sys.argv[3:]]
    jobs=[]
    for arm,design,rounds,tries,steps,opts in items:
        source='anchor96' if arm.startswith('P') else 'endgame'
        if not (D/'arms'/arm/'report.json').exists():
            jobs.append(('arm_'+arm,['trial98.py',source,arm,design,rounds,tries,steps,opts]))
    with (D/(output+'.plan.json')).open('x') as f:json.dump(dict(workers=count,jobs=jobs),f,indent=2)
    queue(jobs,count)
if __name__=='__main__':run()
