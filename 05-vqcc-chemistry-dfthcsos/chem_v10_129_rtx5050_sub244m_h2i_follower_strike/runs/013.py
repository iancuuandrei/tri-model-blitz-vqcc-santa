# SPDX-License-Identifier: Apache-2.0
import gc,torch as t
from common import log
t.cuda.synchronize()
clear=getattr(t._C,'_cuda_clearCublasWorkspaces',None)
if clear:clear()
gc.collect()
t.cuda.empty_cache()
log('drain',cleared_cublas=bool(clear))

