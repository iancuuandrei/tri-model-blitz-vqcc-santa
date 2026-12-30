# SPDX-License-Identifier: Apache-2.0
from archive36 import *
import subprocess,os
def run():
    target=ROOT/'tmp';os.environ['TEMP']=os.environ['TMP']=os.environ['TMPDIR']=str(target)
    cpp=ROOT/'chair/cascade36.cpp'
    exe=target/('cascade_'+sha(cpp)[:15]+'.exe')
    args=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-static-libgcc','-static-libstdc++',
          '-Wl,--no-insert-timestamp',str(cpp),'-o',str(exe)]
    subprocess.run(args,cwd=target,check=True)
    names='ratio orbit planes full_pairs distinct prefix_span_hits actual_hits'.split()
    with subprocess.Popen([str(exe)],cwd=target,text=True,stdout=subprocess.PIPE) as p:
        stats=[];levels=[];witnesses=[]
        for line in p.stdout:
            if line.startswith('witness'):
                witnesses.append(line.strip().split()[1:]);continue
            if line.startswith('step'):
                words='step input_spaces now_useful fresh_spaces largest_null'.split()
                levels.append(dict(zip(words,map(int,line.split()[1:]),strict=True)))
                print('VERIFIED',levels[-1],flush=True)
                continue
            a=dict(zip(names,map(int,line.split()),strict=True))
            stats.append(a)
            print('VERIFIED',a,flush=True)
        assert not p.wait()
    assert sum(r['orbit'] for r in stats)==60
    assert stats==read(ROOT/'receipts/cyclic.json')['VERIFIED']['search']
    print('VERIFIED witnesses',len(witnesses),witnesses[:1],flush=True)
    return dict(witnesses=witnesses,levels=levels,search=stats,source_sha=sha(cpp),distinct=sum(r['distinct'] for r in stats),
                actual=sum(r['actual_hits'] for r in stats))
if __name__=='__main__':
    data=run()
    save('cascade',data,scope='Two full order-three orbits of binary products, each orbit on the preceding span, and all possible remaining orbits in a five-orbit inverse. No claim for unrestricted circuits or HMR.')
