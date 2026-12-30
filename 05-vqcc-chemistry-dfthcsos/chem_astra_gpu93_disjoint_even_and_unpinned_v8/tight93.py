# SPDX-License-Identifier: Apache-2.0
from polish93 import *
for src in ['hybrids/multi37/single/refit/trade/edit','hybrids/multi42/pair/refit','hybrids/multi37/single/refit']:
    r=polish(src,'tight',1.12e-6,165,.01890,1.35,False)
    if not r['passes'] and 'single' in src and r['official']['error_2']<.02015:
        polish(src+'/tight','second',1.1e-6,165,.01915,.88,True)
