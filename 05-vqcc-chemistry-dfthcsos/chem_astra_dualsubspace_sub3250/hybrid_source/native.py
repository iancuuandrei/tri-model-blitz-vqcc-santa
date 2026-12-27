# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess,os,concurrent.futures as cf,sys
def compile_one(name):
    target={'rank_completion':'complete.dll','discover_47_spaces':'discover.dll','solve_47_walsh':'walsh.dll','cuts':'cuts.so','subalgebra':'subalgebra.so','relation':'relation.exe','wide38':'wide38.exe','dual38':'dual38.exe','pad':'libpad.so','finish':'libfinish.so','narrow':'libnarrow.so'}.get(name,name+'.dll')
    cmd=['g++','-std=c++20','-O3','-march=native','-static','-Wl,--stack,33554432']
    if not target.endswith('.exe'):cmd+=['-shared','-Wl,--export-all-symbols']
    print('compiling',name,flush=True)
    subprocess.run([*cmd,name+'.cc','-o',target],check=True)
if __name__=='__main__':
    os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd())
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(compile_one,sys.argv[1:] or sorted(f.stem for f in Path('.').glob('*.cc'))))
