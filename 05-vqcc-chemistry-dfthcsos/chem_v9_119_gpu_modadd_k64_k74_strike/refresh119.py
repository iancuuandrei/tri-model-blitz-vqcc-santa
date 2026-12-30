# SPDX-License-Identifier: Apache-2.0
"""Fresh raw parse for any newly selected endpoint. Keep verified,
unchanged rows pinned to their original CPU process and bytes."""
from replay119 import *
def refresh():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    limit(700)
    original=json.loads(Path('replay_continuous.json').read_text())
    assert len(original['checks'])==36 and original['pins']==inputs()
    cached={v['sha256']:v for v in original['checks']}
    rows=[];raw=None
    for rec in selected():
        file=Path('checkpoints')/(rec['tag']+'.npz')
        digest=sha(file)
        if digest in cached:
            row=cached[digest]
            row.setdefault('raw_pid',original['pid'])
            assert row['tag']==rec['tag']
        else:
            if raw is None:raw=ref.load_reference(ref.check_fcidump())
            row=replay(file,raw,rec)
            row['raw_pid']=os.getpid()
        rows.append(row)
    if raw is not None:
        save('previous_'+str(original['pid'])+'.json',original)
        save('replay_continuous.json',dict(pins=inputs(),checks=rows,peak_bytes=max(peak(),original['peak_bytes']),pid=os.getpid(),script_sha256=sha(__file__),mode='continuous'))
    print('independent endpoints',len(rows),'peak',peak())
if __name__=='__main__':refresh()

