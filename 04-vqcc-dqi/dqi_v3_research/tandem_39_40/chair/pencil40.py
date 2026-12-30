# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess as sp,time,psutil,json
from collections import Counter
import os,sys
root=Path(__file__).resolve().parents[1]
res=root/'results';tmp=root/'tmp'
def main():
    exe=tmp/'pencil40.exe'
    p=psutil.Process()
    assert len(p.cpu_affinity())==1
    t=time.monotonic()
    sp.run(['g++','-std=c++20','-O3','-march=native','-Wall','-Wextra','-Wl,--no-insert-timestamp','pencil40.cpp','-o',exe],check=True)
    out=res/'pencil_out.txt';wins=res/'win40.txt'
    assert not out.exists() and not wins.exists()
    sp.run([exe,tmp/'pencils.dat',out,wins],check=True,timeout=420)
    rows=[list(map(int,l.split()))for l in out.read_text().splitlines()]
    assert len(rows)==len(set(tuple(e[:2])for e in rows))==120
    counter=[sum(r)for r in zip(*[x[2:]for x in rows])]
    print('counts',counter,'wall',time.monotonic()-t)
    (res/'pencil_counts.json').write_text(json.dumps(dict(zip(['pairs0','pairs1','pass0','pass1','partial0','partial1','commuting','rank4','good'],counter)),indent=2)+'\n')
if __name__=='__main__':main()
