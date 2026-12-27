import numpy as np, sys
sys.path.insert(0,'../chem_astra_fullxor_sub3200')
d=np.load('../chem_astra_fullxor_sub3200/guarded.npz')
W=d['angle_words'].copy(); E=d['tree_edges']
A=1219
# dead mask (same rule as baseline synth.deadmask)
live=np.zeros((A,76),bool); live[:,0]=1
dead=np.zeros_like(W,bool)
for i,(a,b) in enumerate(E):
    dead[:,i]=~live[:,a]
    live[:,b]=live[:,a]&(W[:,i]%64!=0)
    live[:,a]&=W[:,i]%64!=32
print('dead words',dead.sum())
b65=((W>>6)^(W>>5))&1
for i in range(75):
    m=~dead[:,i]
    v=b65[m,i]; spec=np.isin(W[m,i]%64,[0,32])
    print(i, 'live',m.sum(),'b6^b5 ones',int(v.sum()),'among nonspecial',int(v[~spec].sum()),'/',int((~spec).sum()), end=' | ')
    if i%3==2: print()
print()
lsb=W&1
for k in range(1,15):
    for j in range(5):
        x=(lsb[:,5*k+j]^lsb[:,5*k+j-5])
        dm=dead[:,5*k+j]|dead[:,5*k+j-5]
        print(k,j,'lsbdelta ones',int(x.sum()),'live-only ones',int(x[~dm].sum()),'dead',int(dm.sum()), end=' || ')
    print()
