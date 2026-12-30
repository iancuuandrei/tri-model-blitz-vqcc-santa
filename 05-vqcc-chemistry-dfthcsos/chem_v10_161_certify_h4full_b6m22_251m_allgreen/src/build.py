# SPDX-License-Identifier: Apache-2.0
# Modified for Astra #161. See NOTICE.
"""Astra 161 deterministic clean build from factored GF(2) schedules."""
from pathlib import Path
import sys,hashlib,zipfile,argparse,json
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
from runtime100 import restrict,peak
from pack import serial,bundle
def bits(m):
    while m:
        yield (m&-m).bit_length()-1
        m&=m-1
def linear(m,t):
    assert not m>>t&1
    return [('X',t) if i==128 else ('CX',i,t) for i in bits(m)]
def compile_plan(path):
    for line in path.read_text().splitlines():
        tag,*args=json.loads(line)
        if tag=='product':
            a,b,t=args[:3]
            u,v,w=[int(x,16) for x in args[3:]]
            assert (u>>a)&1 and (v>>b)&1 and (w>>t)&1
            assert not (v>>a)&1 and not (u|v)&w
            pre=[('CX',t,i) for i in bits(w^(1<<t))]
            pre+=linear(u^(1<<a),a)+linear(v^(1<<b),b)
            yield from pre
            yield ('CCX',a,b,t)
            yield from reversed(pre)
        elif tag=='add':
            x,w=args
            for t in bits(int(w,16)):yield from linear(1<<x,t)
        else:
            assert tag=='erase'
            q,b,poly=args
            yield ('HMR',q,b)
            for term in poly:yield (('NEG','Z','CZ')[len(term)],*term,b)
def h(x):return hashlib.sha256(x).hexdigest()
def build(out,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    restrict(log.parent)
    import limit,kmb77,numpy as np
    limit.check()
    out.mkdir(parents=True,exist_ok=True)
    assert not list(out.iterdir())
    pin=json.loads((src/'pins.json').read_text())
    p=src/'inputs/lower.npz'
    assert h(p.read_bytes())==(src/'INPUT.sha256').read_text().split()[0]
    with np.load(p,allow_pickle=False) as data: words=data['angle_words']
    assert words.shape==(1473,75) and words.dtype==np.uint8
    members={'submission.npz':p.read_bytes()}
    dig=hashlib.sha256()
    rows=[]
    for k,item in enumerate(pin['loaders']):
        plan=src/f'inputs/b{k}.jsonl'
        assert item['k']==k and h(plan.read_bytes())==item['schedule']
        raw=kmb77.encode_kmb(list(compile_plan(plan)))
        assert h(raw)==item['sha256']
        dig.update(raw)
        name=f'angle_k_{k}.kmb'
        members[name]=raw
        y=words[:,k*5:k*5+5]
        x=words[:,k*5-5:k*5] if k else np.zeros_like(y)
        r=kmb77.verify_kmb_bidirectional(raw,1473,11,7,5,x,y,False)
        rows.append(dict(r,k=k,file=name,transitions=2946))
        print(k,r['ccx'],h(raw),flush=True)
    with zipfile.ZipFile(p) as z:
        for key in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges'):dig.update(z.read(key+'.npy'))
        members['tree_edges.npy']=z.read('tree_edges.npy')
    for s in ('LICENSE','NOTICE'):members[s]=(src/s).read_bytes()
    assert len(members)==19 and dig.hexdigest()==pin['submission_sha256']
    assert [r['ccx'] for r in rows]==[278, 270, 270, 225, 225, 270, 238, 270, 203, 270, 176, 270, 176, 270, 176]
    m=dict(R=11,B=127,C=35,ccx_per_pass=sum(r['ccx'] for r in rows),max_qubits=max(r['nq'] for r in rows),
           ops_per_pass=sum(r['ops'] for r in rows),hmr_per_pass=sum(r['hmr'] for r in rows),
           sha256={s:h(v) for s,v in members.items()},source_table_sha256=h(p.read_bytes()),
           submission_sha256=dig.hexdigest(),angle_word_sha256=h(words.tobytes()),max_U_difference=0)
    assert m['ccx_per_pass']==3587
    for s,v in members.items():(out/s).write_bytes(v)
    raw=bundle(members.items())
    (out/'best.zip').write_bytes(raw)
    log.write_bytes(serial(dict(status='PASS',manifest=m,best_zip_sha256=h(raw),loaders=rows,resources=peak())))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('--out','--log'):parser.add_argument(key,type=Path,required=True)
    build(**vars(parser.parse_args()))
