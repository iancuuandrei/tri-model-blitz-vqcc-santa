# SPDX-License-Identifier: Apache-2.0
from helpers import *
p=compile_obj(chair/'plane.cpp','plane')
exe=tmp/'pcheck.exe'
run(*flags,chair/'pcheck.cpp',p,tmp/'legacy.o','-o',exe)
with (res/'pcheck.txt').open('w')as f:
    sp.run([exe,'38100'],check=True,cwd=root,stdout=f,timeout=140)
print((res/'pcheck.txt').read_text())
