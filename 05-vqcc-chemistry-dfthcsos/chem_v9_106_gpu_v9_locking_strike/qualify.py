# SPDX-License-Identifier: Apache-2.0
"""Promote byte-identical winning tables and audit physical checks."""
import shutil
import replay
from common import *
def catalogue():
    files={}
    for path in sorted((ROOT/'checks').glob('*.json')):
        z=json.loads(path.read_text())
        for row in z['trials']:
            file=ROOT/'checks'/row['file']
            assert file.is_file() and sha(file)==row['sha256']
            m=row['metrics']
            files[file.name]=dict(**row,raw_needed=max(m['e1_mHa'],m['e2_mHa'])<=20.0)
    return files
def main():
    choices=sys.argv[1:]
    records=catalogue()
    keep={}
    for arg in choices:
        name,src=arg.split('=')
        record=records[src]
        a=ROOT/'checks'/src
        b=ROOT/'exports'/f'{name}.npz'
        assert record['pass_gate'] and sha(a)==record['sha256']
        if b.exists():assert sha(a)==sha(b)
        else:shutil.copyfile(a,b)
        assert sha(b)==record['sha256']
        keep[b.name]=src
    assert set(keep)=={z.name for z in (ROOT/'exports').glob('*.npz')}
    # All saved tables inside the official 20 mHa limits, even when
    # a campaign gate rejected them. Also include each failed shape's
    # best joint diagnostic and selected campaign near-misses.
    to_replay={k for k,v in records.items() if v['raw_needed'] or v['pass_gate']}
    for group in ('a1','b1','b2joint','t3','t16','c3','n1'):
        f=ROOT/'checks'/f'{group}.json'
        if f.exists():to_replay.add(json.loads(f.read_text())['best']['file'])
    for k in records:
        if k.startswith('bnorm'):to_replay.add(k)
    to_replay=sorted(to_replay-set(keep.values()))
    log('catalogue',trials=len(records),exports=keep,internal=len(to_replay))
    save('selection.json',dict(exports=keep,screen=records,additional=to_replay))
    sys.argv=['replay.py']+to_replay
    replay.main()
    rows=json.loads(Path('raw_replay.json').read_text())['checks']
    assert len(rows)==len(keep)+len(to_replay)
    for row in rows:
        path=Path(row['file'])
        orig=records[keep.get(path.name,path.name)]
        assert row['sha256']==orig['sha256']
        assert row['strict_pass']==orig['pass_gate'],(path,row,orig)
        for k,value in row['metrics'].items():
            assert abs(value-orig['metrics'][k])<1e-6,(path,k,value,orig)
    log('matched',count=len(rows),rss=peak())
if __name__=='__main__':main()
