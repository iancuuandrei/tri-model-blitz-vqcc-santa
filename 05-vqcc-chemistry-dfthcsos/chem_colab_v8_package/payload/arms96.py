# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""A run is a partition of the 15 batches into free leaders and disjoint islands."""
def specs(regular,m=22,omega=(),local=False,seed=696):
    width=([m]*len(regular) if type(m)==int else m)
    assert len(regular)==len(width)
    batches={**dict(zip(regular,width)),**dict.fromkeys(omega,'omega')}
    if local:batches[14]='local'
    assert len(batches)==len(regular)+len(omega)+int(local)
    assert all(1<=k<=14 for k in batches)
    chains=[]
    for k in sorted(batches):
        typ=batches[k]
        if k-1 in batches:
            assert typ==batches[k-1] and type(typ)==int and typ>=20 and k-2 not in batches
            chains[-1]['stop']+=1
        else:chains.append(dict(start=k-1,stop=k+1,mode=typ))
    assumed={22:237,20:227,18:217,16:203,'local':132,'omega':183}
    estimate=281+(14-len(batches))*270+sum(assumed[v] for v in batches.values())
    return dict(batches=batches,chains=chains,seed=seed,projected_ccx=estimate,fb=0)
E=[4,6,8,10,12,14]
F=[4,5,7,8,10,11,13,14]
A2=[1,2]+F
ARMS={
'A0':specs(E,20),
'A1':specs(F,20),
'A1soft':specs(F,22,seed=8923),
'A1mix':specs(F,[22]*2+[20]*6,seed=966),
'A2':specs(A2,22,seed=897),
'A2mix':specs(A2,[22]*4+[20]*6,seed=968),
'A2nine':specs([2]+F,[22]*5+[20]*4,seed=963),
'A3':specs([2]+E,18,seed=699),
'A3six':specs(E,18,seed=696),
'A3wide':specs([2]+E,16,seed=969),
'B1':specs([4,6,8,10],20,[12,14]),
'B1plus':specs([4,5,7,8,10],22,[12,14],seed=964),
'B1six':specs([3,4,6,7,9,10],22,[12,14],seed=969),
'B2':specs([4,5,7,8],22,[10,12,14],seed=966),
'B2four':specs([3,4,6],22,[8,10,12,14],seed=964),
'B3':specs([4,5,7,8],22,[10,12],True,966),
'B3four':specs([3,4,6],20,[8,10,12],True,964),
'B3two':specs([4,5,7,8,10],22,[12],True,964),
'B3single':specs([3,4,6,7,9,10,12],22,[],True,969),
'B3short':specs([4,6,8,10,12],20,[],True,966),
}
for name in ['A0','A1','A1mix','A1soft','A3six','B1','B1plus','B3short','B3single']:
    ARMS[name+'r']=dict(ARMS[name],waterfill=True)
ARMS['B1mix']=specs([4,6,8,10],[22,22,20,20],[12,14],seed=969)
ARMS['A3mix']=specs([2]+E,[22,20,20,20,18,18,18],seed=969)
ARMS['B3mix']=specs([4,6,8,10,12],[22,22,20,20,20],[],True,969)
for name in ['A0','A1','A1mix','A1soft','B1mix','B3mix','A3mix','A3six','B1','B1plus','B3short']:
    ARMS[name+'s']=dict(ARMS[name],screen=True,waterfill=True)
ARMS['B2grade']=dict(specs([3,4,6,8],[20,20,18,18],[10,12,14],seed=966),screen=True,waterfill=True)
ARMS['B2extra']=dict(specs([2,4,5,7,8],[22,20,20,20,20],[10,12,14],seed=969),screen=True,waterfill=True)
ARMS['B2tight']=dict(specs([3,4,6],[22,22,20],[8,10,12,14],seed=967),screen=True,waterfill=True)
if __name__=='__main__':
    for k,v in ARMS.items():print(k,v['projected_ccx'])


for seed in (966,2026):
    for label,regular,m,omega,local in [
        ('B2close22',[4,5,7,8],22,[10,12,14],False),
        ('B2close20',[4,5,7,8],20,[10,12,14],False),
        ('fourL12',[2,4,6],20,[8,10,12,14],False),
        ('fourL12m18',[2,4,6],18,[8,10,12,14],False),
        ('B14d80',[4,5,7,8],20,[10,12],True),
        ('B14d80m18',[4,6,8],18,[10,12],True)]:
        ARMS[label+'s'+str(seed)]=specs(regular,m,omega,local,seed) if label=='B2close22' else dict(specs(regular,m,omega,local,seed),screen=True,waterfill=True)
