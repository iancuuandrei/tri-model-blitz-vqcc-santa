# SPDX-License-Identifier: Apache-2.0
"""Native DLLs. Limit compiler descendants as a Windows job as well."""
import sitecustomize as bounds
import subprocess as sp
ct=bounds.ct
ct.c_size_t.from_buffer(bounds.info,112).value=420000000
if not bounds.K.SetInformationJobObject(bounds.h,9,bounds.info,144):raise ct.WinError(ct.get_last_error())
for name in ('trellis','involution61','chain'):
    sp.run(['g++','-std=c++17','-O2','-march=native','-shared','-pthread','-static','-o',name+'.dll',name+'.cpp'],check=True)

