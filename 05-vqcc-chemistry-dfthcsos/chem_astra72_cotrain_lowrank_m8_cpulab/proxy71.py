# SPDX-License-Identifier: Apache-2.0
"""Replay the frozen #71 selector-independent M=10 schedule and charge a reversible selector."""
from lab import *
sys.path.insert(0,str(HERE/'ref71'))
import synth as s
import time
# Bound the temporary cover enumeration. Earlier, larger-codimension covers
# are retried with a different seed instead of allocating exponential pools.
_native_cover=s.lib.cover
def bounded_cover(m,L,d,codim,*args):
    if 2*codim<m-6:return -1
    return _native_cover(m,L,d,codim,*args)
s.lib.cover=bounded_cover
def selector():
    # b=s>>4, x=(s>>1)&7. On b=92..114 only, replace (b>>2,b%4) by (alt,0).
    # All temporary ANDs can use HMR+CZ. Only the single flag wire survives into the scheduler.
    h,l=s.addr(1840,9)
    for a in range(1840):
        b=a>>4
        r=[b>>i&1 for i in range(7)]
        d=r[4]&r[3];e=d&r[2]
        f=r[6]&(r[5]^e) # 3 CCX with d,e
        assert f==int(b>=92)
        r[5]^=f^(f&d);r[6]^=f # 1. erase d,e with HMR before the first swap
        r[3]^=f&r[2];r[2]^=f # 1
        # Rotate 7 bits right by two places in the MSB-first notation, six CSWAPs.
        for j in [2,4,6,1,3,5]:
            if f:r[0],r[j]=r[j],r[0]
        enc=sum(x<<j for j,x in enumerate(r))
        assert ((enc>>2)*8+((a>>1)&7), (a&1)+2*((enc&3)+4*f))==(h[a],l[a])
        for j in [5,3,1,6,4,2]:
            if f:r[0],r[j]=r[j],r[0]
        r[2]^=f;r[3]^=f&r[2]
        d=r[4]&r[3];e=d&r[2]
        r[6]^=f;r[5]^=f^(f&d)
        # Now HMR the flag with CZ correction using b6 and b5 XOR e, followed by e,d.
        assert f==r[6]&(r[5]^e) and b==sum(x<<j for j,x in enumerate(r))
    return 11+10
def replay(g,a):
    h,l=g.shape
    cols=list(a["base"]); base={128:(1<<h)-1}
    base.update({j:s.vec(np.arange(h)>>i&1) for i,j in enumerate(cols[1:])})
    wires=dict(base);nodes=list(wires.values())
    got=np.zeros_like(g)
    def val(mask):return s.xor(wires[i] for i in s.bits(mask))
    def bank(v):return np.array([v>>i&1 for i in range(h)],np.uint64)
    def low(v):return np.array([v>>i&1 for i in range(l)],np.uint64)
    for op in a['events']:
        if op[0]=='A':
            _,w,x,y,b=op
            assert w not in wires and b==val(x)&val(y)
            wires[w]=b;nodes.append(b)
        elif op[0]=='M':
            _,w,terms=op
            v=wires.pop(w)
            assert v==s.xor(wires[i]&wires[j] for i,j in terms)
        elif op[0]=='C':
            _,u,v=op;wires[v]^=wires[u]
        elif op[0]=='P':
            _,fan,y,z,b,c=op
            term=(bank(val(b))[:,None]^low(y<<1))&(bank(val(c))[:,None]^low(z<<1))
            got^=term*fan
        else:raise ValueError(op[0])
    assert wires==base
    assert len(nodes)==len(a['highfans'])
    for node,fan in zip(nodes,a['highfans']):got^=bank(node)[:,None]*fan
    for i,lo in enumerate(a['lores']):got^=low(lo)<<i
    assert np.array_equal(got,g)
def run(path,which):
    q=load(path)['angle_words'];charge=selector()
    assert np.all(q>>6==(q>>5)&1)
    outpath=Path(path).with_suffix('.schedule71.json')
    old=json.loads(outpath.read_text()) if outpath.exists() else {}
    assert not old or old['archive']==sha(path)
    rows=old.get('rows',{})
    for k in which:
        if str(k) in rows:continue
        start=time.perf_counter();g=s.grid(q,k,9);cols,fans=s.select(g)
        for rep in range(12):
            seed=177+k+rep*100
            try:
                pair=s.choose_planes(g,seed,1)
                res=s.schedule(g,pair,[],k,71+k+100*rep)
                replay(g,res)
                break
            except (ValueError,AssertionError) as err:
                print(path,k,"retry",rep,str(err),flush=True)
                if rep==11:raise
        info=res["info"];ccx=info["writes"]+info["high"]+info["low"]
        row=dict(k=k,mixed_rank=len(s.span(cols)),output_rank=len(fans),retry=rep,**info,core=ccx,selector_both_ways=charge,CCX=ccx+charge,
                 seconds=time.perf_counter()-start)
        print(path,k,row,flush=True)
        rows[str(k)]=row
        receipt=json.loads(Path(path).with_suffix('.official.json').read_text())
        rec=dict(archive=sha(path),system=stats(),rows=rows,source={f.name:sha(f) for f in Path("ref71").glob('*') if f.suffix in ('.cpp','.py')})
        if len(rows)==15:
            n=sum(r['CCX'] for r in rows.values());rec.update(CCX=n,core=n-15*charge,score_M=receipt["metrics"]["lambda_eff"]*390*(5885+2*n)/1.e6)
            print("TOTAL",rec["CCX"],rec["score_M"],flush=True)
        dump(outpath,rec)
if __name__=="__main__":
    for path in sys.argv[1:]:run(path,list(range(15)))