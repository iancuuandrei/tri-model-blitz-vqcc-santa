# SPDX-License-Identifier: Apache-2.0
from regularize import *
if __name__=="__main__":
 print(t.__version__,t.cuda.get_device_name(),flush=True)
 regstage('sparse3b','sparse3c',1.45e-6,5200,4.e-6)
 for bits in (10,9,11):
    trial('sparse3c','l3c_'+str(bits),bits,False,155,900,8.e-8)
 regstage('sparse3c','sparse3d',3.2e-6,5000,2.e-6)
 for bits in (10,9):
    trial('sparse3d','l3d_'+str(bits),bits,False,140,740,9.e-8)
