# SPDX-License-Identifier: Apache-2.0
"""All extension edges, including distinct product choices for the same span."""
from retire36 import *
import subprocess,os
def run():
    target=ROOT/'tmp';os.environ['TEMP']=os.environ['TMP']=os.environ['TMPDIR']=str(target)
    cpp=ROOT/'chair/edges36.cpp'
    exe=target/('edges_'+sha(cpp)[:15]+'.exe')
    args=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-static-libgcc','-static-libstdc++',
          '-Wl,--no-insert-timestamp',str(cpp),'-o',str(exe)]
    subprocess.run(args,cwd=target,check=True)
    stats=[];levels=[];rows=[]
    with subprocess.Popen([str(exe)],cwd=target,text=True,stdout=subprocess.PIPE) as p:
        for line in p.stdout:
            a=line.split()
            if a[0]=='edge':
                assert len(a)==15-int(a[1]);rows.append(a[1:])
            elif a[0]=='step':levels.append(list(map(int,a[1:])))
            else:stats.append(list(map(int,a)))
            if a[0]!='edge':print('VERIFIED',line.strip(),flush=True)
        assert not p.wait()
    assert sum(x[2] for x in levels)==len(rows)
    print('VERIFIED',Counter((s[0],s[1]) for s in rows))
    return dict(search=stats,levels=levels,source_sha=sha(cpp),edges=rows)
if __name__=='__main__':
    data=run()
    save('edges',data,scope='Candidates before choosing measurements, all truth-table lifts within the stated directed order-three extension family.')
