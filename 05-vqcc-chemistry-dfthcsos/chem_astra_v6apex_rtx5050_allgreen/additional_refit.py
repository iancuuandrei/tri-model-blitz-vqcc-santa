# SPDX-License-Identifier: Apache-2.0
"""Promote a second one-body solution of the two-pair GPU continuation.

Run after the primary readback. The input must already have a strict CPU
receipt. The copied output receives another independent readback.
"""
import csv,json,os,shutil,subprocess,sys
from pathlib import Path
from readback import HERE,digest,np,PINS
from scoreboard import analyze
from v5_guided import FixedBook

def main():
    src=HERE/'runs/R11B/repairfollow2/candidates/weight2/candidate.npz'
    base=HERE/'submission_11_127_37_repairfollow2.npz'
    dest=HERE/'submission_11_127_37_refit.npz'
    archive=HERE/'readback.json'
    ledger=HERE/'candidates.csv'
    root=json.loads(archive.read_text())
    rel=src.relative_to(HERE).as_posix()
    first=next(r for r in root['receipts'] if r['archive']==rel)
    assert first['gate'] and first['canonical'] and digest(src)==first['archive_sha256']
    assert not any(r['archive']==dest.name for r in root['receipts'])
    assert not list(HERE.glob(dest.stem+'.*'))
    with np.load(src,allow_pickle=False) as z,np.load(base,allow_pickle=False) as ref:
        assert np.array_equal(z['tree_edges'],ref['tree_edges'])
        assert np.array_equal(z['angle_words'][76:],ref['angle_words'][76:])
        changes=int((z['angle_words'][:76]!=ref['angle_words'][:76]).sum())
        assert changes>0
        FixedBook(base).check(z['angle_words'],0)
    schedule=json.loads(src.with_suffix('.schedule.json').read_text())
    assert schedule['complete'] and schedule['sha256']==digest(src)
    with src.open('rb') as f,dest.open('xb') as out:
        shutil.copyfileobj(f,out)
    result=json.loads(subprocess.check_output([sys.executable,'-B',str(HERE/'readback.py'),str(dest)],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''},text=True))
    assert result['process']['pid']!=os.getpid() and not result['process']['torch_imported']
    assert result['input_sha256']==PINS and digest(dest)==result['archive_sha256']==digest(src)
    assert result['gate'] and result['official']==first['official']
    meta=json.loads(base.with_suffix('.constraints.json').read_text())
    meta['sha256']=digest(dest)
    for suffix,data in [('.json',dict(result,source=rel)),('.constraints.json',meta),
                        ('.official.json',result),('.schedule.json',schedule)]:
        with dest.with_suffix(suffix).open('x') as out:
            json.dump(data,out,indent=2);out.write('\n')
    price=analyze(dest,result,schedule)
    assert price['surviving_followers']==[12,14]
    with ledger.open(newline='') as f: rows=list(csv.DictReader(f))
    assert len(rows)==root['count'] and all(row['file']!=dest.name for row in rows)
    origin=next(row for row in rows if row['file']==rel)
    assert origin['strict']=='True' and origin['sha256']==digest(dest)
    root['receipts'].append(result)
    root['count']+=1
    root['public']+=1
    root['strict']+=1
    root['auditor_pids']=sorted({r['process']['pid'] for r in root['receipts']})
    root['peak_host_bytes']=max(root['peak_host_bytes'],result['process']['peak_host_bytes'])
    assert len(root['receipts'])==root['count']==len(list(HERE.rglob('*.npz')))
    with ledger.open('a',newline='') as f:
        csv.DictWriter(f,fieldnames=origin.keys()).writerow(dict(origin,file=dest.name,public=True))
    archive.write_text(json.dumps(root)+'\n')
    print(dest.name,changes,price['ccx_3plus8'],price['score_3plus8'],result['official'],flush=True)
if __name__=='__main__':main()
