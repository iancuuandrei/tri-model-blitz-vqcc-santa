# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import psutil,os,subprocess,sys
root=Path(__file__).resolve().parents[1]
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(root/'tmp')
flags=['g++','-std=c++20','-march=native','-O3','-Wall','-Wextra','-Werror','-Wl,--no-insert-timestamp']
sp=lambda *a:subprocess.run([*a],cwd=root,check=True)
sp(*flags,'-DGEOM_TEST','chair/geometry.cpp','-o','tmp/geometry_test.exe')
sp(str(root/'tmp/geometry_test.exe'))
sp(*flags,'-c','chair/geometry.cpp','-o','tmp/geometry.o')
