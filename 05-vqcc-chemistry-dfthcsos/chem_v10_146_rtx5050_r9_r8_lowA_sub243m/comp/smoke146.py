# SPDX-License-Identifier: Apache-2.0
from compile146 import *
for n in (1219,1075,1020):
    w=np.random.default_rng(n).integers(-32,32,(n,75),dtype=np.int16)
    w=(w%128).astype('u1')
    folder=ROOT/'smoke'/str(n)
    folder.mkdir(exist_ok=True,parents=True)
    np.savez(folder/'submission.npz',synthetic_test_only=w)
    try:compile_one(folder,w,1)
    except Exception:traceback.print_exc()
    print('smoke done',n,peak_rss_bytes())
