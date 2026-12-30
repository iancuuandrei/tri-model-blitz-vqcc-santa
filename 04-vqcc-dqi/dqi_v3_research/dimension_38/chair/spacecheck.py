# SPDX-License-Identifier: Apache-2.0
from helpers import *
exe=tmp/'spacecheck.exe'
run(*flags,chair/'spacecheck.cpp',tmp/'plane.o',tmp/'legacy.o','-o',exe)
with (res/'spacecheck.txt').open('w')as f:
    sp.run([exe],check=True,cwd=root,stdout=f,timeout=140)
print((res/'spacecheck.txt').read_text())
