# SPDX-License-Identifier: Apache-2.0
"""Build native solvers in this directory using MinGW GCC."""
from pathlib import Path
import os,subprocess,sys
def compile_native(names):
    assert os.name=='nt'
    os.environ.update(TEMP=str(Path.cwd()),TMP=str(Path.cwd()))
    jobs={'relation_47':'relation_47','cuts':'inherited/cuts','subalgebra':'subalgebra','libpad':'pad','libnarrow':'narrow','libfinish':'finish'}
    for dest in names:
        cmd=['g++','-std=c++20','-O3','-march=native','-static','-static-libgcc','-static-libstdc++']
        dll=dest in jobs
        src=jobs.get(dest,dest)+'.cc'
        if dll:cmd.extend(['-shared','-Wl,--export-all-symbols'])
        print('Compiling',src,flush=True)
        subprocess.run(cmd+[src,'-o',dest+('.dll' if dll else '.exe')],check=True)
if __name__=='__main__':compile_native(sys.argv[1:] or ['relation','cuts','subalgebra','libpad','libnarrow','libfinish'])

