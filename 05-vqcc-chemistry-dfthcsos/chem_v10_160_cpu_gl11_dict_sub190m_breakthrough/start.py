# SPDX-License-Identifier: Apache-2.0
from common150 import *
F=w.parent/'chem_v10_147_rtx5050_soft_suffix_prefix_relax_sub243m'
def cap():
 assert g.assert_cap()<=215000000
 assert not 'torch' in sys.modules
 return g.peak_rss_bytes()
cap()
if __name__=='__main__':
 from chem150 import target,basis
 M=np.load(F/'M.npy',mmap_mode='r')
 T=target(basis(dict(np.load(old/'chem/base_12_111_35.npz')))[2])
 print('target',g.sha256_file(F/'M.npy'),M.shape,max(abs(M[i:i+100]-T[i:i+100]).max() for i in range(0,len(T),100)),cap(),flush=True)
 del M
 ev,V=np.linalg.eigh(T)
 del T
 print('spectrum',ev[0],ev[-1],[(k,1e3*np.linalg.norm(ev[:-k])) for k in (256,400,440,512,768,1024)],cap(),flush=True)
 np.save('chem/ev.npy',ev);np.save('chem/V.npy',V[:,::-1].T.copy())
 for n in ('12_111_35','11_127_37','11_127_35'):
  z=np.load(old/('chem/relax_'+n+'.npz'));print(n,z.files,z['ec'],cap())
