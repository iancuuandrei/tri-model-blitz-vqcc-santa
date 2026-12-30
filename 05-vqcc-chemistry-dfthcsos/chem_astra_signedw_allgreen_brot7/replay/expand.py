# SPDX-License-Identifier: Apache-2.0
"""All blocks come from the same raw packed target. No external arrays."""
from raw import *
from seed import initialize
if __name__=='__main__':
    m=np.load('reference.npz')['v']
    U,W,Z=initialize(m,9,180,56)
    np.savez('expanded.npz',V=U,W=W,Z=Z)
