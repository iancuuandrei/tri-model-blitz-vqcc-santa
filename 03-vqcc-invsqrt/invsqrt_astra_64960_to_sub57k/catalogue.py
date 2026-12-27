from program import *
from build import make
from oracle import config
c,d=make(config('root'))
for name in ['w23','w22','w24','q18','q19','q20']:
 p=program(name)
 for width in range(4):
    print(name,width, [(x[0] if x else '-') for x in [CP.schedule_acc(p,len(p['inputs']),width),CP.schedule(p,len(p['inputs']),width)]])
print('all blocks')
for (i,nm,n),(j,_,_) in zip(c.tags,c.tags[1:]+[(next(j+1 for j in range(len(c.ops)) if c.ops[j][0]=='ZP'),'END',0)]):
 if nm not in ['BM_HEAD','BM','LIFT','FIVE','END']: continue
 f=c.ops[i:j]
 print(nm,i,j,c.toffolis_exp(f))
 total=0
 for k,o in enumerate(f):
    if o[0]=='BBEG':
        j1=next(n for n,op in enumerate(f[k:]) if op==('BEND',o[1]))
        inv=c.blocks[o[1]]
        print('  ',k,o,c.toffolis_exp(f[k:k+j1]),c.toffolis_exp(inv))
        total+=j1
    if nm=='BM' and k>310:break
print('free',c.free,'arbs', [g[1] for g in c.ops if g[0]=='ZP'])
from scale import specs
from logic import factors
p,q,r=specs('root')
for z in [*p,q,*r]:
 print('scale cost',len(factors(z[1])[1]))

