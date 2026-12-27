import numpy as np, sys
d=np.load('../chem_astra_fullxor_sub3200/guarded.npz')
W=d['angle_words']; E=d['tree_edges']
best=np.load('../chem_astra_fullxor_sub3200/best/submission.npz')
Wb=best['angle_words']
print('edges', E.tolist())
print('changed in best vs guarded', (W!=Wb).sum())
A=W.shape[0]
# value histograms per word position
for k in range(0,75,5):
    print(k, [ (np.bincount(W[:,j]>>6,minlength=2).tolist(), int((W[:,j]==0).sum())) for j in range(k,k+5)])
