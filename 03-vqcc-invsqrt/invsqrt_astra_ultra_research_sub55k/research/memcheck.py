# SPDX-License-Identifier: Apache-2.0
"""Size a plain official reference call, with the supplied allocator, before CLI execution."""
from pathlib import Path
import sys,resource
sys.path.insert(0,str(Path(sys.argv[1]).parent))
import verify_submission_invsqrt as v
import numpy as np
spec=v.ProblemSpecInvSqrt.for_n_p(10)
n=int(sys.argv[2])
print('baseline',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
z,t=v.reference_values(spec,np.arange(1,n+1,dtype=np.uint64))
print('x',n,'target',z[-1],'tol',t[-1],'maxrssKiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
