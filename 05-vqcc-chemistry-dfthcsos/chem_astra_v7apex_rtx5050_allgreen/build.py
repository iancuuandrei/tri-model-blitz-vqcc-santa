# SPDX-License-Identifier: Apache-2.0
# V7: compile four kernels under a 420 MB per-process job limit.
import sitecustomize as bounds
ct=bounds.ct
ct.c_size_t.from_buffer(bounds.info,112).value=420000000
assert bounds.K.SetInformationJobObject(bounds.h,9,bounds.info,144)
from common import *
import subprocess
def run():
    rec={}
    for name in ['trellis','chain','planes','hybrid77']:
        args=['g++','-std=c++20','-march=native','-O2','-shared','-static','-o',name+'.dll',name+'.cpp']
        subprocess.run(args,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        buf=ct.create_string_buffer(144)
        assert bounds.K.QueryInformationJobObject(bounds.h,9,buf,144,None)
        rec[name]=dict(source=sha(name+'.cpp'),dll=sha(name+'.dll'),args=args,peak_commit_job=ct.c_size_t.from_buffer(buf,128).value)
    save('results/build.json',dict(peak=check(),compilers=rec))
if __name__=='__main__':run()
