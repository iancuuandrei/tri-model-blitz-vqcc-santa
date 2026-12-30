# SPDX-License-Identifier: Apache-2.0
from qualify import *
verify_deps()
exe=tmp/'cross.exe'
run(*flags,*objects(),chair/'cross.cpp','-o',exe,timeout=240)
s=run(exe,capture=True,timeout=220)
print(s)
(res/'cross.txt').write_text(s)
