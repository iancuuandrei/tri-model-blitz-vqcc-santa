from readback import *
raw,fix=load()
s=dm.symmetric_from_lower(fix["Hsym_lower"],76).astype(float)
beta=float(fix["H1_I"].item())-np.trace(s)/2
print('raw',peak_rss())
w=np.ones((11,127,42))*.0001
q=np.zeros((1473,75),dtype='u1')
edges=np.array([(0,i) for i in range(1,76)])
out=dm.evaluate_dfthc_angle_words(q,w,np.zeros((11,42)),s,beta,raw,brot=7,tree_edges=edges,energy_upper=ref.UPPER_ENERGY)
print('artificial memory test',peak_rss(),out)
