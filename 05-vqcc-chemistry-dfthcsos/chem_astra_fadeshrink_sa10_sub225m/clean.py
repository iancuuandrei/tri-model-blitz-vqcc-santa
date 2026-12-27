# SPDX-License-Identifier: Apache-2.0
"""Load only data computed from the two fixed official inputs."""
from raw import *
def bit_tree():
    return np.array([(j,j+2**k) for k in range(7) for t in range(2**k)
                   if (j:=int(format(t,'0%db'%k)[::-1],2))+2**k<76],dtype=np.int64)
def context(full=False):
    f=np.load('reference.npz',allow_pickle=False)
    fixed=ref.load_fixed_shifts()
    S=math.symmetric_from_lower(fixed['Hsym_lower'],76).astype(float)
    beta=float(fixed['H1_I'])-.5*np.trace(S)
    t=ref.load_reference(ref.check_fcidump()) if full else None
    return dict(M=f['v'],h1_base=f['a'],C0=float(f['g0']),S=S,beta_1=beta,
                H1_I_fixed=fixed['H1_I'],Hsym_lower_fixed=fixed['Hsym_lower'],
                sample_tree=bit_tree(),ref=t)
