# SPDX-License-Identifier: Apache-2.0
"""python -B replay.py runs one child at a time. No official verifier or salts."""
from limited import *
import subprocess as sp
def run(*a,stdout=None,stderr=None):
    print('run',*a,flush=True)
    sp.run(a,check=True,cwd=HERE,stdout=stdout,stderr=stderr)
def py(name,*args):
    run(sys.executable,'-B',name+'.py',*map(str,args))
def cc(target,file=None,*defs):
    run('g++','-std=c++17','-O3','-march=native',*defs,(file or target)+'.cpp','-o',target+'.exe','-lpsapi')
def runlog(name):
    with open(name+'.log','wb') as stream:run(str(HERE/(name+'.exe')),stdout=stream)
def clean():
    names=['forest'+str(n)+'.dat' for n in (6,10,11)]
    names+=['hits'+str(n)+'.txt' for n in (6,10,11)]
    names+=['perm'+str(n)+'.txt' for n in (6,10,11)]
    names+=['median.exe','repair.exe','forest6.exe','forest11.exe','forest10.exe','sweep.exe','bank.dat']
    for name in names:
        p=(HERE/name).resolve()
        assert p.parent==HERE
        p.unlink(missing_ok=True)
if __name__=='__main__':
    frozen()
    if sys.argv[1:]==['--clean']:
        clean()
    else:
        assert not sys.argv[1:]
        cc('median')
        for n,d in ((6,7),(10,13),(11,14)):
            with open(f'perm{n}.txt','wb') as out,open(f'perm{n}.log','wb') as log:
                run(str(HERE/'median.exe'),str(n),stdout=out,stderr=log)
            py('catalog',n,d)
            cc('forest'+str(n),'forest','-DLANE='+str(n))
            runlog('forest'+str(n))
            if n==6:py('checksix')
        py('bank')
        for name in ('repair','sweep'):
            cc(name);runlog(name)
        for name in ('witness','rank','release'):py(name)
        for name in ('core28','joint'):py(name,'--native')
        py('results')
        clean()
