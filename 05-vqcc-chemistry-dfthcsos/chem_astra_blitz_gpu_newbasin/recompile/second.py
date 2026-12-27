# SPDX-License-Identifier: Apache-2.0
from regular import *
if __name__=='__main__':
    fitreg('br2','br',[(2600,1.8e-6,.0001,.004),(3200,6.e-7,.00003,.001)],shift=.00187)
    fitreg('ar','a2',[(2200,3.e-6,.00025,.004),(3000,6.e-7,.00006,.002),(5000,9.e-8,.00002,.001)],shift=.00187)
