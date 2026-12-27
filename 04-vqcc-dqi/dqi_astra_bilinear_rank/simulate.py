"""Replay official binary KMBs in Kickmix using dense batches of input pairs."""
import json
import hashlib
from pathlib import Path
import time
import numpy as np
import kickmix as km
import fields
from emit import OUT, project


def planes(z,n):
    return ((z[None,:]>>np.arange(n,dtype=np.uint32)[:,None])&1).astype(np.bool_)


def run():
    manifest=json.loads((OUT/'manifest.json').read_text())
    rng=np.random.default_rng(128707)
    vals=np.array(list(fields.powers(2,4095)),dtype=np.uint32)
    assert np.unique(vals).size==4095
    log=np.zeros(4096,dtype=np.uint32)
    log[vals]=np.arange(4095,dtype=np.uint32)
    exp=np.tile(vals,2)
    def mul(a,b):
        return np.where((a==0)|(b==0),np.uint32(0),exp[log[a]+log[b]])
    P=np.array([project(i) for i in range(4096)],dtype=np.uint32)
    square=mul(np.arange(4096),np.arange(4096))
    rel=np.array([i^fields.power(i,64) for i in range(4096)],dtype=np.uint32)
    report={}
    for name,item in manifest['circuits'].items():
        start=time.monotonic()
        path=OUT/(name+'.kmb')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']['kmb']
        c=km.Circuit.from_file(path,format='kmb')
        assert c.operation_statistics().num_toffoli_like==item['ccx']
        kind=item['operation']
        regs=[km.q(i) for i in range(item['qubits'])]
        exhaustive=kind in ('mul12','square','projected','trace64')
        count=(1<<24) if exhaustive else (1<<13 if kind=='mul24' else 1<<17)
        batch=min(1<<17,count)
        sim=km.Simulator(batch_size=batch)
        def rnd(bits):
            return rng.integers(1<<bits,size=batch,dtype=np.uint32)
        for start_at in range(0,count,batch):
            if exhaustive:
                pair=np.arange(start_at,start_at+batch,dtype=np.uint32)
                a=pair>>12
                b=pair&4095
                op=mul(P[a],P[b]) if kind=='projected' else mul(a,b)
                if kind=='trace64':
                    op=rel[op]
                before=[(a,12),(b,12)]
                after=[(op,12)]
                if kind=='square':
                    after.append((square[a],12))
            elif kind=='mul24':
                a,b=rnd(24),rnd(24)
                a[:4]=[0,1,4096,0xffffff]
                b[:4]=[0xffffff,0x123456,4096,0xffffff]
                op=np.fromiter((fields.mul(int(x),int(y)) for x,y in zip(a,b)),dtype=np.uint32)
                before=[(a,24),(b,24)]
                after=[(op,24)]
            elif kind in ('dot','dot_projected'):
                a,b,r,d=[rnd(12) for _ in range(4)]
                before=[(a,12),(r,12),(b,12),(d,12)]
                if kind=='dot_projected':
                    a,b,r,d=P[a],P[b],P[r],P[d]
                after=[(mul(a,b)^mul(r,d),12)]
            else:
                raise ValueError(kind)
            inputs=np.concatenate([planes(x,n) for x,n in before])
            dest=np.concatenate([planes(x,n) for x,n in after])
            offset=rng.integers(2,size=dest.shape,dtype=np.uint8).astype(np.bool_)
            sent=np.concatenate([inputs,offset])
            sim.write_across_shots(regs,sent)
            sim.do(c)
            got=sim.read_across_shots(regs)
            assert np.array_equal(got[:len(inputs)],inputs),(name,'input changed',start_at)
            assert np.array_equal(got[len(inputs):],dest^offset),(name,'target mismatch',start_at)
        report[name]={'sha256':item['sha256']['kmb'],'inputs':count,'exhaustive_input_pairs':exhaustive,
            'random_initial_accumulators':True,'inputs_preserved':True,'mismatches':0,
            'elapsed_seconds':round(time.monotonic()-start,3)}
        print(name,report[name],flush=True)
        Path('results/kickmix.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    run()
