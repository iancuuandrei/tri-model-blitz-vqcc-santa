# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(835000000),4)
from recover import *
import shutil
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    best=run('deep15','gpu15',.115)
    shutil.copyfile(ROOT/'checks'/best['file'],ROOT.parent/'exports/gpu15.npz')
    log('locked15fit',record=best)

