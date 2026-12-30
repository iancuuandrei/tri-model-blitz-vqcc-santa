# SPDX-License-Identifier: Apache-2.0
"""Summarize resources after the necessary PSD rank test, never infer feasibility from price."""
import csv,gzip,json
from collections import Counter
import math
with gzip.open('grid.csv.gz','rt') as s:rows=list(csv.DictReader(s))
out={}
for b in (6,7,8):
    group=[z for z in rows if int(z['brot'])==b and z['rank_impossible']=='0']
    group5=[z for z in group if int(z['J'])==5]
    def summarize(g):
        arg=max(g,key=lambda z:int(z['max_C_215_lb']))
        return dict(n=len(g),min_Q=min(int(z['Q_total']) for z in g),max_Q=max(int(z['Q_total']) for z in g),
                    impossible_215_even_with_free_loader=sum(int(z['max_C_215_lb'])<0 for z in g),
                    impossible_243996_even_with_free_loader=sum(int(z['max_C_243996_lb'])<0 for z in g),
                    optimistic_215_control_cost_possible=sum(int(z['max_C_215_lb'])>=3467 for z in g),
                    best_budget_shape={k:int(arg[k]) for k in ('R','B','C','brot','J','Q_total','T_heur','max_C_215_lb','max_C_243996_lb')})
    out[b]=dict(allJ=summarize(group),J5=summarize(group5))
assert len(rows)==98832 and sum(i['rank_impossible']=='1' for i in rows)==24708
with open('grid-report.json','w') as stream:json.dump(out,stream,indent=2)
print(json.dumps(out,indent=2))
