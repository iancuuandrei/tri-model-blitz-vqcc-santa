# SPDX-License-Identifier: Apache-2.0
import guard166 as g
g.setup_apache_paths()
from v10_hybrid_compile_v166 import *
Z=g.SOTA_DIR/'chem_v10_167_certify_166_255m22_allgreen'/'release'/'best.zip'
sources=[Z]+[g.SOTA_DIR/'chem_v10_a100_overnight'/'passing_bases'/(nm+'_base.npz') for nm in ['12_111_35','15_95_29','9_127_48']]
def pair(w,k):
    return (np.zeros_like(w[:,:5]) if k==0 else w[:,5*k-5:5*k], w[:,5*k:5*k+5])
if __name__=='__main__':
    for src in sources:
        if src!=Z: print(np.load(src).files)
        w,fac,shape=load_candidate_input(src)
        print(src.name,w.shape, shape)
        for k in range(15 if src==Z else 3):
            info=inspect_batch_v166(*pair(w,k))
            print(k,*[info[x] for x in ('m','L','m8','carrier_family','n_planted_high','n_invariant_zeros')])

