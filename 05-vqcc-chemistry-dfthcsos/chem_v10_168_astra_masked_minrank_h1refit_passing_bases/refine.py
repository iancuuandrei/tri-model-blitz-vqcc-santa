# SPDX-License-Identifier: Apache-2.0
from freeh import *
for n in sys.argv[1:]:
 tag=next('BU_'+n+'_'+str(p)+'_16' for p in (25,30,35,38) if Path(f'BU_{n}_{p}_16.npz').exists())
 refine(tag)

