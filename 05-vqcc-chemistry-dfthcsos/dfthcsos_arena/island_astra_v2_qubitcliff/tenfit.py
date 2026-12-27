# SPDX-License-Identifier: Apache-2.0
"""Jointly refit the ten-bit physical grid under a shared copy cap."""
from refit import *
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
TEN=Path('../island_astra_real_femoco/runs/long10.npz')
SAMPLE=Path('../../data/official/sample_submission/dfthcsos/submission.npz')
def original():
    with np.load(TEN) as d, np.load(SAMPLE) as f:
        assert np.array_equal(f['W'],d['w'])
        z=d['words']
        e=d['tree']
        w=d['w'].astype(float)
        o=f['H2_I'].astype(float)-w.sum(1)
    u=unit(reconstruct_u_vectors(z/512.,e)).reshape(65,60,76)
    return z,e,u,w,o
def main():
    import sys
    z,e,u,w,o=original()
    with np.load(CACHE/'femoco_ref_cache.npz') as data:
        h=data['H2_mat']
    Path('fits').mkdir(exist_ok=True)
    for arg in sys.argv[1:]:
        c,n=map(int,arg.split('x'))
        minimize_blocks(u,w,o,h,c,n,f'ten{c}')
if __name__=='__main__':main()
