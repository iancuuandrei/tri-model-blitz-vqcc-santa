# SPDX-License-Identifier: Apache-2.0
"""A check of the rejected six-point implementation in the parent research directory."""
from physical import *
from blocks import original6
import logic
x=np.random.default_rng(12845).integers(0,1<<24,(35,50064),dtype=np.int32)
x[:,:4]=[0,4095,4096,16777215]
r=check_hoist(original6(),x,5,600161,False)
r['peak_rss_decimal_MB']=logic.peak_mb()
(W/'six_check.json').write_text(json.dumps(r,indent=2))
