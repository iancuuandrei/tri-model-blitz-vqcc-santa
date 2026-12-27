import sys, numpy as np
sys.path.insert(0,'tools')
from common import B, load, vals
import depend as D
ops, header, xq, nq = load(sys.argv[1])
cut=int(sys.argv[2]); tg=int(sys.argv[3])
sim=B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome='zero'); sim.run(cut)
V=np.array([vals(sim,w) for w in range(nq)])
print('q%d at %d: ones %d / %d'%(tg,cut,V[tg].sum(),V.shape[1]))
live=[w for w in range(nq) if V[w].any() and not V[w].all() and w!=tg]
ok,nb=D.determined(V,tg,live); print('function of', len(live), 'live others:', ok, nb)
