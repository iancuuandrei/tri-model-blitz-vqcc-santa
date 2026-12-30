# SPDX-License-Identifier: Apache-2.0
from arms96 import specs
def designs():
    a=[4,5,7,8];b=[10,12,14];c=[3,4,6];d=[8]+b
    return dict(L3=specs([],20,b,seed=966),B2=specs(a,22,b,seed=966),N1=specs(a,20,b,seed=966),
        H4=specs(c,[22,22,20],d,seed=964),H4full=specs(c,20,d,seed=964),H4safe=specs(c,22,d,seed=964),
        M1=specs(a,[22,22,20,20],b,seed=966),B1=specs([4,6,8],22,b,seed=966),L4=specs([],20,d,seed=964),
        L2=specs([],20,[12,14],seed=966),L1=specs([],20,[14],seed=966),B0=specs([6,8],22,b,seed=966))
