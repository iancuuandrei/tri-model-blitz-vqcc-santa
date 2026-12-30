"""Verify consistency of the research receipts, independently of numerical search."""
from pathlib import Path
import math, json, statistics, hashlib
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/(name+'.json')).read_bytes())
N=3133452
n=read('int5');test=read('check5');pairs=read('pairs5');div=read('divider5_q35_3133452')
assert n['full']['rows']==test['count']==pairs['matched']==pairs['inverse_ok']==div['rows']==N
assert test['margin']==n['full']['margin']==259568636 and test['worst_x']==n['full']['worst_x']==13453
assert n['k9_alias']==test['high_alias']==2585 and test['scale_conflict_counts']==[0,0,0]
assert div['peak']==35 and div['forward']==109 and div['reverse']==114
assert div['dirty']==div['sign_failures']==div['data_mismatches']==test['failures']==n['full']['failures']==0
phase=33/4*(.56*math.log2(2**64*33/(math.pi*test['margin']))+5.3)+.25
p=read('price5')
assert abs(p['prices']['phase_from_margin']-phase)<1e-8
assert abs(p['budget_lt']+sum(p['prices'].values())-58000/35)<1e-8
assert p['prices']['DIV2_block']==div['forward']+div['reverse']
e=read('degree_price5');f=read('direct_bound');g=read('paired_bound')
assert len(g['rows'])==len(pairs['pairs'])==10
assert g['minimum']==sum(max(row[tag]['rank'],row[tag]['degree'])for tag in ('forward','reverse')for row in g['rows'])
assert e['independent_forward']==sum(r['forward'][0]for r in e['rows'])
assert e['independent_reverse']==sum(r['reverse'][0]for r in e['rows'])
a=sum(max(row['forward']['degree_bound'],row['forward']['rank_bound'])for row in f['rows'])
b=sum(max(row['reverse']['degree_bound'],row['reverse']['rank_bound'])for row in f['rows'])
assert a==296 and b==278 and e['independent_forward']==376 and e['independent_reverse']==372
assert f['costs']==dict(direct_both=a+b,threshold_forward_only=376+b,threshold_reverse_only=a+372,separate_both=748)
r=here.parent/'chair'
summary=json.loads((r/'fusion_results.json').read_bytes())
sha=hashlib.sha256((r/'fusion36/output/invsqrt.kmb').read_bytes()).hexdigest()
scores=[]
for salt in ('default','A','B'):
    rec=json.loads((r/f'fusion36/official_{salt}.json').read_bytes())
    assert rec['circuit_sha256']==sha and rec['verified_shots']==N*64 and rec['status']=='PASS'
    scores.append(rec['score'])
assert statistics.mean(scores)==summary['means']['fusion']
print('control official local mean',statistics.mean(scores))
print('numerical and local stages',N,'full cases','phase charge',phase,'conditional front budget',p['budget_lt'])
print('20 steps lower bounds',f['costs'],'10 pairs lower bound',g['minimum'])

