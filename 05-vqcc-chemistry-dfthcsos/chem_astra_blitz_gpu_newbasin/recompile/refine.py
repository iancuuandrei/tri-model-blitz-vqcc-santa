# SPDX-License-Identifier: Apache-2.0
from qat import *
if __name__=='__main__':
    seq=np.r_[np.linspace(.006,.12,20),np.linspace(.135,.30,12),np.linspace(.325,.6,12),np.linspace(.65,1,8)]
    run('q8fine','br2',8,135,1.3e-7,frac=seq)
    run('q7fine','br2',7,130,1.3e-7,frac=seq)
