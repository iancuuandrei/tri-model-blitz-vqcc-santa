# SPDX-License-Identifier: Apache-2.0
import numpy as np,glob
for f in ['../chem_v9_105*/checkpoints/24_63_24.npz','../chem_v9_109*/tuned/28_47_22.npz','../chem_v9_109*/seeds_sub200/26_63_20.npz','../chem_v9_106*/exports/15_95_29_margin.npz','../chem_v9_107*/swap.npz']:
 z=np.load(glob.glob(f)[0])
 print(f,[(k,z[k].shape,z[k].dtype.str) for k in z])
print(np.__version__)

