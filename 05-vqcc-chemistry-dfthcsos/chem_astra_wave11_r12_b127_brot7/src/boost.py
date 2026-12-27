# SPDX-License-Identifier: Apache-2.0
"""Continue #43-style localization at the selected shape."""
from codefit import init,local,clear
if __name__=='__main__':
    init()
    local('r13-33loc2','p13extra',[(4400,1.3e-6,1.2e-9,3e-7),(5400,4e-7,1.5e-10,2e-8)])
    clear()
