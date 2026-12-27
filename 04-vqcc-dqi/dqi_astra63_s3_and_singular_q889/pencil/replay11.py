# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Replay historic batches on the original engine sampler. This is diagnostic only."""
import hashlib,json,sys,os
from pathlib import Path
import numpy as np
from kickmix_engine.dqi import DQITask,words_to_bools
from kickmix_engine import seed_words
def cases():
    for digest,suffix,i,j in [
    ('164f700eac81b46da8ef1086d3b179b616059a2e7f166a0b2dc814e94e2c19bf','dqi-B',91,198),
    ('164f700eac81b46da8ef1086d3b179b616059a2e7f166a0b2dc814e94e2c19bf','dqi-B',172,81),
    ('c5e3d34797b6ed2f71ceb88cf1942567388492e0f3b3941eb101f912d96117c2','kf-C',187,160),
    ('c5e3d34797b6ed2f71ceb88cf1942567388492e0f3b3941eb101f912d96117c2','kf-D',306,73),
    ('5c920ae3b62dc631e2981895960d2acf3ee579e50377dee050ede68a5733ae33','kf-B',4,109),
    ('5c920ae3b62dc631e2981895960d2acf3ee579e50377dee050ede68a5733ae33','kf-B',249,211)]:
        yield digest,'wave10-'+suffix,i,j
    # The first listed case was also observed in #47. Avoid a duplicate batch.
    for r in json.loads(Path(__file__).with_name('cases63.json').read_text()):
        if r['batch']!=249:yield r['origin'],r['salt'],r['batch'],r['lane']
    # Fresh failures from the two earlier #63 candidates. Their other two
    # failed lanes are in historical batches 4 and 101, already included.
    yield '0c1ad577822385239367ba510a8def2ca7d4b3a13a6030db5fb450bc7ce67166','',208,135
    yield '89dbda7945def49e4a61fb1e9d94a0146ea225e41f813925e0f0b792a1caa630','council5-55-C',109,103
    yield '8a73fd50eac14e31451a6883c6d584a5297ef222a3ff1fa78deb2cdeb7c4de07','',110,163
    yield 'a683c14406b91d9f1ffb5fd4466f98aa0d637903ed699d96dcab94da9948aac2','council5-55-D',94,19
def run(path,folder,probe=False):
    d=DQITask(path).prepare()
    rec=[]
    samples=bytearray()
    for digest,salt,index,j in cases():
        tasks=d.tasks(seed=d.v._initial_seed(digest,salt))
        t=tasks[index]
        wp=d.v.optimal_dqi_weights(4095,35,12,2016)**2
        weight=int(np.random.default_rng(t[1]).choice(36,size=256,p=wp)[j])
        if index==249 and j==211:assert weight==31
        z=d.engine_sample([t],threads=1,values=True)
        s=z['syndromes'][0,j].astype('<u2').tobytes()
        e=z['mbuc'][0,j].astype('<u2').tobytes()
        p=int(words_to_bools(z['phase']).reshape(-1)[j])
        mism=d.self_check(tasks,[index],threads=1)
        assert not mism
        samples.extend(bytes([j,p])+seed_words(t[2]).astype('<u4').tobytes()+s+e)
        result=d.run_stacked([t],z['qin'],z['bin'],threads=1,dump=True)
        v=words_to_bools(result['val_err']).reshape(-1)
        badp=words_to_bools(result['phase']).reshape(-1)^words_to_bools(z['phase']).reshape(-1)
        diff=result['dump_q'][0].copy()
        diff[np.asarray(d.syn_ids)]^=z['qin'][0]
        allbad=words_to_bools(diff)
        wrong=np.flatnonzero(allbad[:,j]).tolist()
        meta=dict(origin=digest,weight=weight,salt=salt,batch=index,lane=j,syndrome_sha256=hashlib.sha256(s).hexdigest(),
                  masks_sha256=hashlib.sha256(e).hexdigest(),phase=p,self_check=mism,wrong_bits=wrong,
                  failed_value_lanes=np.flatnonzero(v).tolist(),failed_phase_lanes=np.flatnonzero(badp&~v).tolist())
        rec.append(meta)
        print(d.circuit_hash[:8],digest[:8],salt,index,j,len(wrong),meta['failed_value_lanes'],meta['failed_phase_lanes'],flush=True)
    name=folder/('replay-'+d.circuit_hash[:16]+'.json')
    name.write_text(json.dumps(dict(target=d.circuit_hash,shots=256*len(rec),cases=rec),indent=2))
    assert len(rec)==14
    for r in json.loads(Path(__file__).with_name('cases63.json').read_text()):
        m,=[e for e in rec if (e['origin'],e['batch'],e['lane'])==(r['origin'],r['batch'],r['lane'])]
        assert all(m[key]==val for key,val in r.items()), (r,m)
    print("Exact control identities",5,"full batches",len(rec),
          "value",sum(len(e["failed_value_lanes"]) for e in rec),
          "phase",sum(len(e["failed_phase_lanes"]) for e in rec),flush=True)
    if probe:
        assert len(samples)==len(rec)*(34+8330)
        Path('tmp/tapes.bin').write_bytes(samples)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),'--probe' in sys.argv)
