# Adapted by #146 for non-singleton partial banks and stricter limits. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
from arms96 import specs
from hybrids98 import designs
def allarms():
 a=designs()
 a.update(B1fit=specs([4,6,8,10],20,[12,14],seed=696),
          F3=specs([],20,[10,12,14],seed=966),
          F4=specs([8,10],20,[12,14],seed=966),
          F5=specs([6,8,10],20,[12,14],seed=966))
 a.update(H6_5xL12=specs([2,3],20,[6,8,10,12,14],seed=966),H1_m18=specs([4,5,7,8],18,[10,12,14],seed=966),
 H7_6xL12=specs([1,2],20,[4,6,8,10,12,14],seed=966),H8_7xL12=specs([],20,[2,4,6,8,10,12,14],seed=966),
 H10_5xL12_local=specs([1,2],20,[4,6,8,10,12],True,966),H11_6xL12_local=specs([],20,[2,4,6,8,10,12],True,966),
 H12_9f_mix=specs([1,2,4,5,7,8],20,[10,12,14],seed=966),H13_mega=specs([1,2],18,[4,6,8,10,12],True,966),
 B1fit_12=specs([4,6,8,10],20,[12,14],seed=696))
 for x in ('H1','H4full','H7_6xL12'):a[x+'_12']=a[x]
 return a
runs={'11_127_35':'H1 H4full H2B3 H3 H6_5xL12 H1_m18'.split(),'11_127_37':'H4full H6_5xL12 H7_6xL12 H8_7xL12 H10_5xL12_local H11_6xL12_local H12_9f_mix H13_mega'.split(),'12_111_35':'B1fit_12 H1_12 H4full_12 H7_6xL12_12'.split()}
