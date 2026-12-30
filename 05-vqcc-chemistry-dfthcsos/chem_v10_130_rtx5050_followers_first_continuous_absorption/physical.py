# SPDX-License-Identifier: Apache-2.0
"""Bounded local native compilation workers. Invoked after GPU export."""
from pathlib import Path
import ctypes as ct,os,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
if not ct.WinDLL('kernel32').SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(1048576),ct.c_size_t(240000000),4):raise ct.WinError()
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
def run(*opts):
    subprocess.run([sys.executable,'-B','-u',*opts],check=True)
def unit(arg):
    name,k=arg
    run('compile130.py','unit',name,str(k))
def main(name):
    (ROOT/'compiled'/name).mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(unit,[(name,k) for k in range(15) if not (ROOT/'compiled'/name/f'loader_{k}.json').exists()]))
    run('compile130.py',name)
    run('native_mutations.py',name)
if __name__=='__main__':
    for name in sys.argv[1:]:main(name)

