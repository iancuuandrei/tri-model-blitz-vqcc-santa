# SPDX-License-Identifier: Apache-2.0
"""Read only existing archives. Reopen, verify and bind every reachable-state trace."""
from export94 import *
def verify(f,rows,expected=True):
    q=np.load(f)['angle_words'];cost=0
    assert len(rows)==15 and [v['k'] for v in rows]==list(range(15))
    for row in rows:
        rec=audit_trace(row,q);cost+=rec['ccx']
        assert not any(rec['errors'].values())
    print('full replay',Path(f).name,cost,peak_rss(),flush=True)
    return cost
def checkrec(f,raw=False):
    a=read(f);p=D/a['path']
    assert sha(p)==a['sha256']
    v=a['official'];proc=a['process']
    from receipt92 import exact_pass
    assert 'dfthc_math.evaluate_dfthc_angle_words' in a['checker'] and a['passes']==exact_pass(v)
    assert proc['peak_host_bytes']<1.2*2**30 and not proc['torch_imported'] and proc['CUDA_VISIBLE_DEVICES']=='-1'
    if raw:assert a['reference_reparsed'] and a['metrics_equal_exactly'] and v==read(p.with_suffix('.cpu.json'))['official']
    return a
def receipt_inventory():
    entries=[]
    for base in (D/'runs',D/'control'):
        for f in sorted(base.rglob('*.cpu.json')):
            entries.append(checkrec(f))
        for f in sorted(base.rglob('*.raw.json')):checkrec(f,True)
    for f in (D/'diagnostics/weights').glob('*.cpu.json'):checkrec(f)
    checkrec('best_submission.cpu.json')
    r=checkrec('independent_best.json',True)
    assert r['sha256']==sha('best_submission.npz') and r['passes']
    return entries
def main():
    checkenv()
    p=read('proof_best.json')
    assert p['table_sha256']==sha('best_submission.npz')
    assert verify('best_submission.npz',p['rows'])==p['ccx']
    assert p['word_sha256']==hashlib.sha256(np.load('best_submission.npz')['angle_words'].tobytes()).hexdigest()
    a=read('independent_best.json')
    assert p['projected_score']==a['official']['lambda_eff']*405*(6439+2*p['ccx'])
    entries=receipt_inventory()
    for path in sorted((D/'runs').glob('*/report.json')):
        folder=path.parent
        m=read(path);lock=Lock(m['widths'],m['plant'],m['seed'])
        assert m['waves']==320 and m['accepted']==37720 and m['grid_sha256']==sha(folder/'grid.npz')
        assert m['sampled_peak_MiB']<=2048 and m['allocator_peak_MiB']<=1460 and m['peak_host_bytes']<=1.2*2**30
        assert np.load(folder/'wave320.npz')['mask'].all()
        if 'common' in m:
            c=m['common']
            assert c['forced']==0 and c['exact'] and c['sha256']==sha(D/'runs'/c['source_run']/f"wave{c['wave']}.npz")
        z=read(folder/'controls.json')
        for v in z['rounds']:
            a=folder/(v['name']+'.npz');assert v['archive']==sha(a)
            q=np.load(a)['angle_words'];lock.check(q)
            for k,c in enumerate(v['controls']):
                x,y=col.ends(q,c['k'])
                result=ctrl(x,y,c['checks'],m['plant'])
                assert all(c[key]==value for key,value in result.items())
                assert c['m']==len(f.coeffs(x,y)[1])==30-c['r']
        for z0 in z['representatives']:audit_trace(z0,q)
        if (folder/'proof/proof.json').exists():
            doc=read(folder/'proof/proof.json')
            assert verify(folder/'table.npz',doc['rows'])==doc['ccx']
            assert doc['word_sha256']==hashlib.sha256(q.tobytes()).hexdigest()
        print(folder.name,'passed integrity checks',flush=True)
    for row in read('stage1.json')['rows']:
        x,y,c=fixture(row['m'],row['planted'])
        audit_trace(row,np.hstack((x,y)))
    for row in read('zero_synthetic.json')['rows']:
        _,y,c=fixture(row['m'],True)
        audit_trace(row,y)  # B0 reads its output from columns 0..4.
    import syntheticfull94
    synthetic,_=syntheticfull94.fixture()
    pp=read('synthetic/complete16/proof.json')
    assert pp['word_sha256']==hashlib.sha256(synthetic.tobytes()).hexdigest()
    for r in pp['rows']:audit_trace(r,synthetic)
    assert sum(t['ccx'] for t in pp['rows'])==pp['ccx']==2823
    for row in read('bank_proofs.json')['rows']:
        r=row['controls']['r'];s=next(t for t in read('bank_optima.json')['rows'] if t['r']==r and t['head']==row['head'])
        rng=np.random.default_rng(9456+r)
        H=np.array([col.unpack(m,30) for _,m in s['checks']])
        syn=((np.array(s['bank_ids'])[:,None]>>np.arange(r))&1).astype('u1')
        blocks=[]
        for _ in range(2):
            v=rng.integers(0,2,(1473,30),dtype='u1')
            v[:,[j for j,_ in s['checks']]]^=(v@H.T&1)^syn[np.arange(len(v))>>4]
            q=v.reshape(-1,5,6)@(1<<np.arange(6,dtype='u1'))
            blocks.append(q^((q&32)<<1)^planted_shift(1473)[:,:5])
        audit_trace(row,np.hstack(blocks))
    print('complete',len(entries),'stage receipts',cpu_info(),flush=True)
if __name__=='__main__':main()


