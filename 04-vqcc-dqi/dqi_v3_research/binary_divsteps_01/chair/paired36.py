# SPDX-License-Identifier: Apache-2.0
"""Check Galois-stable orbit sets for two ordinary outputs in one product."""
from orbit13 import *
def verify(r,t):
    cert=[]
    for target in (1,2):
        pairs=[(1<<i,1<<j)for i in range(12)for j in range(12)if (2**i+r*2**j-target-r)%13==0]
        assert len(pairs)==11
        rows=[[mul(exp(exp(2,a),i),exp(exp(2,b),j))for a,b in t]+[int(i==target and j==1)]for i,j in pairs]
        idx=0;good={}
        for k in range(4):
            q=next((l for l in range(idx,11)if rows[l][k]),None)
            if q is None:continue
            rows[idx],rows[q]=rows[q],rows[idx]
            inv=exp(rows[idx][k],4094)
            rows[idx]=[mul(inv,x)for x in rows[idx]]
            for j in range(11):
                if j==idx:continue
                rows[j]=[x^mul(rows[j][k],y)for x,y in zip(rows[j],rows[idx])]
            good[k]=idx;idx+=1
        assert all(not x[-1] for x in rows[idx:])
        omega=exp(2,315)
        ops=[]
        for k,(a,b) in enumerate(t):
            c=rows[good[k]][-1] if k in good else 0
            for z in range(13):
                u=mul(exp(2,a),exp(omega,z));v=mul(exp(2,b),exp(omega,r*z%13))
                x=mul(c,exp(omega,(-(target+r)*z)%13))
                ops.append([sum(tr(mul(y,1<<j))<<j for j in range(12)) for y in (u,v)]+[x])
        for i in range(12):
            for j in range(12):assert value(ops,i,j)==mul(exp(1<<i,target),1<<j)
        cert.append(ops)
    return [[a,b,c,e]for (a,b,c),(_,_,e) in zip(*cert)]
def test():
    fast='--fast'in sys.argv
    target=ROOT/'tmp'
    os.environ['TEMP']=os.environ['TMP']=os.environ['TMPDIR']=str(target)
    cpp=ROOT/'chair/paired36.cpp'
    exe=target/('pair13_'+sha(cpp)[:15]+'.exe')
    args=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-static-libgcc','-static-libstdc++',
          '-Wl,--no-insert-timestamp',str(cpp),'-o',str(exe)]
    subprocess.run(args,cwd=target,check=True)
    stats=[];hits=[]
    with subprocess.Popen([str(exe)]+(['small']if fast else []),cwd=target,stdout=subprocess.PIPE,text=True)as proc:
        for line in proc.stdout:
            print('VERIFIED',line.strip(),flush=True)
            label,*v=line.split();cols=list(map(int,v))
            if label=='ROW':
                stats.append(dict(zip('r quartets first_quartets paired_quartets raw_index seconds probes intersections first_pairs paired_pairs'.split(),cols,strict=True)))
            else:
                assert label=='HIT'
                hits.append(verify(cols[0],list(zip(cols[2::2],cols[3::2]))))
        assert not proc.wait()
    assert len(stats)==(1 if fast else 10)
    return dict(rows=stats,witnesses=hits,cpp_sha=sha(cpp),py_sha=sha(Path(__file__)))
if __name__=='__main__':
    data=test()
    save('paired36',data,scope='Four multiplicative C13 orbits. A single 8th-power quartet or two 64th-power pairs, with simultaneous subfield normalizations. Does not cover arbitrary products or arbitrary four-orbit sets.')
