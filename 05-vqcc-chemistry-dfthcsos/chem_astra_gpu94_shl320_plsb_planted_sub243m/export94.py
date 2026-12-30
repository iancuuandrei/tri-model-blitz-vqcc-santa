# SPDX-License-Identifier: Apache-2.0
"""Pick the lowest modeled legal table, then check the archived physical words again."""
from leader94 import *
from leaders import _span
import subprocess,shutil
from receipt92 import checkenv,cpu_info
from locks94 import Lock
from pathlib import Path
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def audit_trace(row,q):
    f=D/row['trace'];assert sha(f)==row['sha256']
    ops=json.loads(gzip.decompress(f.read_bytes()))
    x,y=col.ends(q,row['k'])
    z=sym85.verify_trace(ops,x,y)
    zz=sym87.replay(ops,[sym87.packed(t) for t in x],[sym87.packed(t) for t in y])
    assert z['ccx']==zz['ccx']==row['ccx'] and z['checked']==zz['checked']==2946
    assert z['nq']==zz['qubits']==row['nq']<=128 and z['hmr']==zz['hmr']
    assert z['killed']==z['mutations']==6 and zz['z_pow']==0 and not any(zz['errors'].values())
    return dict(row,errors=zz['errors'],max_wire_bit_id=zz['max_wire_bit_id'])
def b14(q):
    x,y=col.ends(q,14);delta=col.mixes(col.dbits(x^y),16)
    m=len(col.colbasis(delta)[0])
    low=delta[:1472].reshape(92,16,30).transpose(1,0,2).reshape(16,-1)
    rank=len(_span([col.pack(t) for t in low]))
    return dict(m=m,low_rank=rank,maximum_low_for_85=12,maximum_low_for_tested_26=8,compatible_85=(m<=16 and rank<=12),
        compatible_26=(rank<=8))
def select():
    checkenv()
    base=read('control/proof/proof.json')
    rows=base['rows'][:]
    for folder in ['zero','short','late','anchors']:
        f=D/'control'/folder/'row.json'
        if f.exists() and read(f)['ccx']<rows[0]['ccx']:rows[0]=read(f)
    pool=[]
    def add(f,rec,proof,label):
        assert sha(f)==rec['sha256']
        if not rec['passes']:return
        ccx=sum(t['ccx'] for t in proof)
        with np.load(f) as z:
            assert len(z['angle_words'])==1473
            if label=='89':assert hashlib.sha256(z['angle_words'].tobytes()).hexdigest()==WORDPIN
        res=rec['resources'];assert res['T_nl']==6439 and res['Q']==405
        score=rec['official']['lambda_eff']*res['Q']*(res['T_nl']+2*ccx)
        pool.append((score,Path(f),proof,rec,label))
    add(BASE,read('cold.json')['reference'],rows,'89')
    for f in (D/'control').glob('*/*.cpu.json'):
        rec=read(f);add(D/rec['path'],rec,rows,'89')
    for f in (D/'runs').glob('*/*.cpu.json'):
        rec=read(f)
        if rec['passes']:
            path=D/rec['path'];row=read(path.parent/'proof/proof.json')
            assert row['word_sha256']==hashlib.sha256(np.load(path)['angle_words'].tobytes()).hexdigest()
            add(path,rec,row['rows'],path.parent.name)
    score,src,proof,rec,label=min(pool,key=lambda p:p[0]);f=D/'best_submission.npz'
    if f.exists():assert sha(f)==sha(src)
    else:shutil.copyfile(src,f)
    assert sha(f)==rec['sha256']
    return score,src,proof,rec,label
def main():
    score,src,proof,rec,label=select()
    best=D/'best_submission.npz'
    if not best.with_suffix('.cpu.json').exists():
        subprocess.run([sys.executable,'-u','-B','receipt92.py',best.name],check=True)
    if not (D/'independent_best.json').exists():
        subprocess.run([sys.executable,'-u','-B','raw93.py',best.name+'=independent_best'],check=True)
    raw=read('independent_best.json')
    assert raw['sha256']==sha(best)==sha(src) and raw['official']==rec['official'] and raw['passes'] and raw['reference_reparsed']
    assert not raw['process']['torch_imported'] and raw['process']['CUDA_VISIBLE_DEVICES']=='-1'
    assert raw['process']['pid']!=read(best.with_suffix('.cpu.json'))['process']['pid']
    q=np.load(best)['angle_words']
    assert [row['k'] for row in proof]==list(range(15))
    checked=[audit_trace(row,q) for row in proof]
    stats=dict(rows=checked,word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),table_sha256=sha(best),source=rec['path'],
               word_lineage=label,b14_screen=b14(q),phase_all_outcomes=True,hmr_residual=0,z_pow=0,
               max_nq=max(z['nq'] for z in checked),max_wire_bit_id=max(z['max_wire_bit_id'] for z in checked),
               projected_score=score,process=cpu_info())
    for key in ('ccx','checked','killed','mutations','hmr','gates'):stats[key]=sum(z[key] for z in checked)
    assert stats['killed']==stats['mutations']==90 and stats['checked']==44190
    stats.update(walk=6439+2*stats['ccx'],Q=405,T_nl=6439)
    dump('proof_best.json',stats)
    print('best',rec['path'],score,stats['ccx'],stats['b14_screen'],stats['table_sha256'],flush=True)
if __name__=='__main__':main()





