from pathlib import Path
p=Path('report_data.py')
s=p.read_text()
s=s.replace("    return out\n\ndef write():",'''    profile=path.with_suffix('.ordinary.json')
    left=None;hybrid=None
    if profile.exists():
        r=read(profile)
        assert r['sha256']==v['sha256'] and r['gauge']==v['gauge']
        assert r['followers_not_counted']==active
        assert [x['k'] for x in r['batches']]==[i for i in range(15) if i not in active]
        assert all(x['peak_width']<=128 and x['truth_replayed'] and x['phase_witnesses_replayed'] and
                   x['ccx']==x['W']+x['lo']+x['hi'] for x in r['batches'])
        left=sum(x['ccx'] for x in r['batches'])
        assert left==r['total']
        if prices['bounded']:
            hybrid=left+sum(prices['bounded'][i] for i in active)
    out['replayed_ordinary_ccx']=left
    out['combined_38_ccx']=hybrid
    out['combined_38_projection']=score(v,hybrid) if hybrid else None
    for price in (172,175,180,185,195,205):
        out[f'ordinary_plus_{price}']=score(v,left+nf*price) if left is not None else None
    for target in (250,243.73):
        out[f'ordinary_mean_cap_{target}']=(out[f'budget_{target}']-left)/nf if nf and left is not None else None
    return out

def write():''')
p.write_text(s)
