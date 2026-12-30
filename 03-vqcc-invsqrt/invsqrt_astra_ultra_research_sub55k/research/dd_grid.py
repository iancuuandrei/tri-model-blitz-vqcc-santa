# SPDX-License-Identifier: Apache-2.0
"""Per-code lower/upper feasibility for new high-order addends."""
from dd_base import *
import subprocess,collections
T=np.arange(-2048,2048,dtype=I)
I4=np.int32
def grid64(label,ht,delta,mode=1,bs=27,tail=7,fifth=0,start=1,first=64):
    tmp=BASE/'scratch';cmd=tmp/'calibrate.exe';f=tmp/(label+'_in.bin');g=tmp/(label+'_grid.bin')
    src='dd64.bin' if mode else 'words69.bin'
    info=tmp/(label+'_grid.json')
    values=np.concatenate((np.pad(np.array(delta,I),(0,33-len(delta))).view(np.uint8),np.array(ht,I4).view(np.uint8)))
    command=[cmd,mode,bs,tail,fifth,start,first,f,tmp/src,g]
    key=list(map(str,command))+[digest(values.tobytes()),sha(BASE/'research/calibrate.cc')]
    if not g.exists() or not info.exists() or json.loads(info.read_text())['key']!=key:
        values.tofile(f)
        ret=subprocess.run(list(map(str,command)),capture_output=True,encoding='utf-8',cwd=BASE)
        assert not ret.returncode,(ret.returncode,ret.stderr)
        print(label,ret.stdout.strip(),flush=True)
        info.write_text(json.dumps(dict(key=key,digest=sha(g),log=ret.stdout)))
    assert sha(g)==json.loads(info.read_text())['digest']
    return np.fromfile(g,dtype=np.dtype([('m','<i8'),('x','<i4'),('f','<i4')])).reshape(4096,25)
def table(D=14,c=6,s=-6,b=1,a=1,tail5=0):
    name=f'G{D}_{c}_{s}_{b}_{a}_{tail5}'
    plus=json.loads((BASE/'receipts/dd64_nomark.json').read_text())
    row=next(r for r in plus['trials'] if r['tag']==name)
    h=golden(D,c,s,b)
    grid=grid64(name,h,row['fit']['mods'],fifth=tail5,start=a)
    assert grid[:,12]['m'].min()==row['fit']['min_margin'] or row['fit']['min_x']<64
    return h,grid,row
def state(h,grid,raw):
    return grid[np.arange(len(h)),(raw-h).clip(-12,12)+12]
def six():
    desc={}
    for clk,st,fifth in [(6,1,0),(6,0,1),(5,0,1)]:
        h,d,r=table(c=clk,a=st,tail5=fifth)
        v=d['m'][:,::2];a=d['f'][:,::2]
        desc[r['tag']]={}
        for margin in (0,25_000_000,50_000_000):
            feasible=v>=margin
            hist=dict(collections.Counter(map(int,feasible.sum(axis=1))))
            active=(d['x'][:,12]>0)
            q=(h[:,None]>>1)+np.arange(-6,7)
            mo=[]
            for m in range(3):
                ok=((q-m)%3==0)
                bad=np.flatnonzero(~(feasible&ok).any(axis=1))
                mo.append(dict(offset=m,bad=len(bad),mass=int(np.where(ok,a,1<<30).min(axis=1).sum()),first=T[bad][:8].tolist()))
            print(r['tag'],margin,'active',active.sum(),'hist',hist,'mod3 bad',[(x['bad'],x['mass']) for x in mo])
            desc[r['tag']][margin]=dict(active=int(active.sum()),hist=hist,mod3=mo)
    write('dd64_windows',dict(rows=N-63,methods=desc))
if __name__=='__main__':six()
