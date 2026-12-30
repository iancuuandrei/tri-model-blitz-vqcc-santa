# SPDX-License-Identifier: Apache-2.0
from banks import *
def campaign():
    p=Problem()
    for K in (74,64,48):
        for mode in MODES:
            for r in (15,24):
                sources=['fresh']
                if list(S116.glob(f'deep_{SHAPES[r]}_K{K}_{mode}_*.npz')):sources.insert(0,'deep')
                for source in sources:
                    if (ROOT/f'checkpoints/{r}_K{K}_{mode}_{source}_v2.json').exists():continue
                    rec=attempt(p,r,K,mode,source,4 if K==74 else 3,110)
                    flush()
                    if (ROOT/'halt').exists():return
if __name__=='__main__':
    start()
    try:campaign()
    finally:finish()


