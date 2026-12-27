# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os,subprocess,sys
os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd())
for src in sys.argv[1:] or ['planes','wide','cuts']:
    extra=['-shared','-Wl,--export-all-symbols'] if src!='planes' else []
    flags=['-std=c++20','-march=native'] if src!='one' else ['-std=c++17','-ffast-math']
    dst=src+('.dll' if extra else '.exe')
    subprocess.run(['g++','-O3',*flags,'-static',*extra,str(Path(__file__).with_name(src+'.cc')),'-o',dst],check=True)
    print('built',dst,flush=True)
