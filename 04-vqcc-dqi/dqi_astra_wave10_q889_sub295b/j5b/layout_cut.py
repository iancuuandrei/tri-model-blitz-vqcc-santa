# SPDX-License-Identifier: Apache-2.0
"""Fixed Boolean witness only. Rank of future controls, partial outputs and the retained GF8 child over all 64 inputs. No lower bound on alternate factorizations."""
import test_arithmetic as ta
from inverse19 import *
from half_search import rref,lin
t,f,raw,nc,rm,post,known,gs,k=geometry()
assert len(gs)==10
K=km.GF2Field(3)
a0=[];Y=[]
for x in range(64):
 a,b=x&7,x>>3
 h=K.mul(a,a)^K.mul(a,b)^K.mul(k,K.mul(b,b))
 y=K.invert(h) if h else 0
 r=sum((parity(l&a)&parity(m&b))<<i for i,(l,m) in enumerate(raw))
 a0.append(x|((apply_linear(rm,r)&15)<<6)|(y<<10))
 Y.append(K.mul(a^b,y)|(K.mul(b,y)<<3))
leaves=[sum((u>>j&1)<<i for i,u in enumerate(a0)) for j in range(13)]
G=[(lin(leaves,l),lin(leaves,r)) for l,r,w in gs]
Y=[sum((u>>j&1)<<i for i,u in enumerate(Y)) for j in range(6)]
Y=[lin(Y,e) for e in rows_from_columns(json.load(open('gf64_layout.json'))['output_columns'])]
def need(S):
 rest=[i for i in range(10) if S>>i&1==0]
 rem=[t for j in rest for t in G[j]]
 outputs=[e^lin([G[j][0]&G[j][1] for j in rest],sum(((gs[j][2]>>i)&1)<<ii for ii,j in enumerate(rest))) for i,e in enumerate(Y)]
 return len(rref(rem+outputs+leaves[10:])),len(rref(rem)),len(rref(rem+outputs))
cost={0:(need(0)[0],[])}
for S in range(1,1024):
 cost[S]=min((max(need(S)[0],cost[S^(1<<i)][0]),cost[S^(1<<i)][1]+[i]) for i in range(10) if S>>i&1)
best,order=cost[1023]
ranks=[need(0)]; S=0
for j in order:
    S^=1<<j
    ranks.append(need(S))
assert best==15 and ranks[0][2]==15
print('19-AND layout, GF8 child kept, minimum worst cut rank',best,'for 12 available wires. First cut before final ten gates',ranks[0])
Path('receipts/inverse_layout.json').write_text(json.dumps(dict(subsets=len(cost),best_peak_linear_rank=best,order=order,ranks=ranks),indent=2))
