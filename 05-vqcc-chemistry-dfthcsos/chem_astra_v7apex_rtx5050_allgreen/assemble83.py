# SPDX-License-Identifier: Apache-2.0
"""Pick the best measured chemistry-valid pass per shape. Preserve canonical and physical copies."""
from common import *
from emit import measure
from orientation import plant,pure
from certify import evaluate,verify_release
from trace80 import verify_trace
import gzip,zipfile

def collect():
    entries=[]
    for receipt in HERE.glob('runs/*/**/dfthc_math.json'):
        rec=json.loads(receipt.read_text())
        if not rec['gate']:continue
        p=receipt.parent/'candidate.npz'
        assert rec['archive_sha256']==sha(p)
        emitted=json.loads(p.with_suffix('.emitted_ccx.json').read_text())
        assert emitted['archive_sha256']==sha(p) and len(emitted['loaders'])==15
        entries.append((emitted['model_score'],p,tuple(rec['shape'])))
    return sorted(entries)

def prove(path):
    path=Path(path)
    z=dict(np.load(path,allow_pickle=False));q=z['angle_words']
    post,u=plant(q,z['tree_edges'])
    assert pure(post)==[0]*5
    info=json.loads(path.with_suffix('.emitted_ccx.json').read_text())
    assert info['archive_sha256']==sha(path) and len(info['loaders'])==15
    cc=0
    for i,item in enumerate(info['loaders']):
        assert item['k']==i and item['nq']<=128
        f=Path(item['trace'])
        assert sha(f)==item['trace_sha256']
        content=json.loads(gzip.decompress(f.read_bytes()))
        y=post[:,5*i:5*i+5]
        x=post[:,5*i-5:5*i] if i else np.zeros_like(y)
        proof=verify_trace(content['ops'],x,y)
        assert all(item[k]==v==content['stats'][k] for k,v in proof.items())
        cc+=proof['ccx']
    assert cc==info['ccx_pass'] and abs(info['lambda_eff']*info['Q']*(2*cc+info['T_nl'])-info['model_score'])<1.e-6
    return info

SUFFIXES=['.npz','.official.json','.widths.json','.constraints.json','.emitted_ccx.json','.pre.npz']
def make(p,shape):
    name='_'.join(map(str,shape))
    dst=HERE/('submission_'+name+'_best_v7.npz')
    pre=dst.with_suffix('.pre.npz')
    z=dict(np.load(p,allow_pickle=False))
    canonical=z['angle_words']
    assert np.all(canonical>>6==((canonical>>5)&1))
    post,u=plant(canonical,z['tree_edges'])
    assert pure(post)==[0]*5
    z.update(angle_words=post,U=u[76:].reshape(*shape[:2],76),brot=np.int64(7))
    tmp=dst.with_suffix('.building.npz')
    np.savez(tmp,**z)
    rec=json.loads(p.with_suffix('.official.json').read_text())
    assert rec['gate'] and rec['archive_sha256']==sha(p)
    after=evaluate(tmp)
    assert after['gate'] and after['official']==rec['post_sign']
    assert after['mixed_at_M16']==[0]*5
    tmp.replace(dst)
    shutil.copyfile(p,pre)
    after.update(archive=dst.name,pre_rewrite=rec['official'],pre_archive_sha256=sha(pre),
                 source=p.relative_to(HERE).as_posix(),pre_process=rec['process'],
                 sign_differences=rec['sign_differences'],frame='physical')
    shutil.copyfile(p.with_suffix('.constraints.json'),dst.with_suffix('.constraints.json'))
    verify_release(dst,rec=after)
    info=measure(dst)
    assert prove(dst)==info
    return info['model_score'],dst

def run():
    winners={}
    for score,p,shape in collect():
        if shape not in winners:winners[shape]=make(p,shape)
    assert winners
    score,best=min(winners.values())
    dst=HERE/'submission_best_v7.npz'
    for ext in SUFFIXES:
        shutil.copyfile(best.with_suffix(ext),dst.with_suffix(ext))
    rec=json.loads(dst.with_suffix('.official.json').read_text())
    rec.update(archive=dst.name)
    save(dst.with_suffix('.official.json'),rec)
    info=prove(dst)
    with zipfile.ZipFile('proof_best.zip','w',compression=zipfile.ZIP_STORED) as out:
        for ext in SUFFIXES:out.write(dst.with_suffix(ext),dst.with_suffix(ext).name)
        for t in info['loaders']:out.write(t['trace'],t['trace'])
    save('results/winners.json',dict(best=best.name,score=score,shape_winners=[p.name for _,p in winners.values()]))
    print(best,score,sha(dst),flush=True);check()
if __name__=='__main__':run()
