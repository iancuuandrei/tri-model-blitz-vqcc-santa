# SPDX-License-Identifier: Apache-2.0
"""Replay stored gates. Validate seeds, code identities, raw receipts and resource counts."""
from controls93 import *
from receipt92 import exact_pass
from codes92 import pack,bank,gauge,n26
import sym87, sym85, columns93 as col
import gzip,csv,hashlib
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rel(p):return Path(p).relative_to(HERE).as_posix()
def negs(ops,x,y,record):
    # Independent simulator processes the two directions simultaneously.
    z=sym87.replay(ops,pack(x).tolist(),pack(y).tolist())
    assert z['ccx']==record['ccx'] and z['qubits']==record['nq']<=128
    assert z['checked']==2946 and z['z_pow']==0 and not any(z['errors'].values())
    assert z['hmr']==record['hmr']
    # Re-run all six mutation tests in the single-direction simulator.
    new=sym85.verify_trace(ops,x,y)
    assert new['killed']==new['mutations']==6 and new['ccx']==z['ccx']
    return z,new['killed']
def trace(folder,q,items,full=False):
    results=[]
    for row in items:
        k=row['k'];f=folder/row['proof']
        assert digest(f)==row['trace_sha256']
        doc=json.loads(gzip.decompress(f.read_bytes()))
        assert doc['k']==k
        ops=doc['ops']
        assert not any(t[0].startswith('Z_POW') for t in ops)
        x,y=col.ends(q,k)
        if row.get('mode')=='hmr':
            check=n26.fixture(pack(x),pack(y))
            ok,idx=n26.replay(ops,check)
            assert ok=='ok' and idx is not None
            assert n26.replay(ops[:idx]+ops[idx+1:],check)[0]=='word'
            for op,expect in [(['X',10],'selection'),(['X',46],'dirty'),(['Z',0],'phase'),(['Z_POW',0],'rotation'),(['X',128],'wire')]:
                assert n26.replay(ops+[op],check)[0]==expect
            normalized=[(['CZ']+v[1:]) if v[0]=='CZ_IF' else v for v in ops]
            assert not any(v[0]=='CCZ_IF' for v in normalized)
            z=sym87.replay(normalized,pack(x).tolist(),pack(y).tolist())
            assert z['ccx']==row['ccx']==132 and z['qubits']==row['nq']==99
            assert not any(z['errors'].values()) and z['checked']==2946
            count=6
        else:z,count=negs(ops,x,y,row)
        results.append(dict(k=k,sha256=digest(f),rejected_mutations=count,**z))
    if full:assert [v['k'] for v in results]==list(range(15))
    return dict(loaders=results,checked=sum(v['checked'] for v in results),max_width=max(v['qubits'] for v in results),
        CCX=sum(v['ccx'] for v in results),hmr=sum(v['hmr'] for v in results),phase_residuals=0,z_pow=0,
        mutations_rejected=sum(v['rejected_mutations'] for v in results))
def gpu():
    out=[]
    raw=read(HERE/'raw_controls.json')
    for f in sorted((HERE/'runs').glob('*/report.json')):
        r=read(f);name=f.parent.name
        ev=[json.loads(line) for line in (f.parent/'events.jsonl').read_text().splitlines()]
        assert ev[0]['tag']=='start' and ev[-1]['tag']=='clear' and ev[0]['cache']==raw['council_cache_sha256']
        assert ev[0]['tf32']==False and '5050' in ev[0]['gpu']
        prep=HERE/'prep'/name
        m=read(prep/'meta.json')
        assert digest(prep/'seed.npz')==m['seed_sha256']
        assert digest(f.parent/'grid.npz')==r['grid_sha256']
        with np.load(f.parent/'grid.npz') as z:q,e=z['q'],z['e']
        with np.load(prep/'seed.npz') as z:
            p=z['perm'];a=z['q']
            assert np.array_equal(e,z['e']) and np.array_equal(np.sort(p[:76]),np.arange(76))
            assert np.array_equal(np.sort(p),np.arange(1473)) and np.all((p[76:]-76)//127==np.arange(1397)//127)
        locks=m.get('locks',[13,14])
        for k in locks:
            assert np.array_equal(np.bitwise_xor(*col.ends(q,k)),np.bitwise_xor(*col.ends(a,k)))
        if not name.startswith('A_'):
            original=NAMES[m['c']==42]
            assert digest(PILOT/'prep'/original/'seed.npz')==m['seed_sha256']
            assert r['keep']==0 and r['accepted']==(746 if '_equal' in name else 2902)
            if name.endswith('65'):assert r['unpinned_entries']==1397*65 and r['roots_hardened']==1397*5
        assert r['peak_host_bytes']<1.2*2**30 and r['sampled_peak_MiB']<=2048 and r['allocator_peak_MiB']<=1460
        out.append(dict(run=name,seed_sha256=m['seed_sha256'],grid_sha256=r['grid_sha256'],pid=ev[0]['pid'],
             keep=r['keep'],prefix_columns=r.get('free_columns',75-10*m['depth'] if name.startswith('A_') else 60),
             accepted=r['accepted'],evals=r['evals'],peak_host_bytes=r['peak_host_bytes'],sampled_MiB=r['sampled_peak_MiB'],
             peak_reserved_MiB=r['allocator_peak_MiB'],wall_s=r['wall_s']))
    assert len(out)==17,len(out)
    with (HERE/'gpu_jobs.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=out[0]);w.writeheader();w.writerows(out)
    assert (HERE/'gpu_final.csv').read_text().splitlines()[-1].split(',')[2].strip()=='0 MiB'
    return dict(serial_jobs=len(out),max_host_bytes=max(v['peak_host_bytes'] for v in out),
        max_sample_MiB=max(v['sampled_MiB'] for v in out),max_allocator_MiB=max(v['peak_reserved_MiB'] for v in out),
        final_MiB=0,max_cpu_reader_bytes=0)
def check(path,deep=True):
    obj=read(path); folder=path.parent
    npz=folder/'table.npz'
    assert digest(npz)==obj['sha256'] and (HERE/obj['path']).resolve()==npz
    assert obj['input_sha256']==PINS and exact_pass(obj['official'])==obj['passes']
    proc=obj['process'];assert proc['CUDA_VISIBLE_DEVICES']=='-1' and not proc['torch_imported'] and proc['peak_host_bytes']<1.2*2**30
    assert obj['addresses']==1473 and obj['brot']==7 and obj['max_U_difference']<1.e-13
    q=np.load(npz)['angle_words']
    rec=folder/'recovery.json'
    if (folder/'hybrid.json').exists():
        m=read(folder/'hybrid.json')
        assert m['table_sha256']==obj['sha256']
        locks=m['base']['locks']+[t['k'] for t in m['labels']]
        original=HERE/m['source']
        if original.is_dir():original=original/'table.npz'
        assert digest(original)==m['source_sha256'],original
        for label in m['labels']:
            d=np.bitwise_xor(*col.ends(q,label['k']))
            assert sym85.rank(sym85.payload(d))==label['m']
            p=bank.output_basis(label['m'],label['seed'])
            bank.materialize(bank.pack5(d),p,15)
        base=m['base']
    else:
        base=read(HERE/'prep'/folder.parent.name/'meta.json')
        locks=base.get('locks',[13,14])
    if base['kind']=='omega':
        for k in base.get('locks',[13,14]):
            d=np.bitwise_xor(*col.ends(q,k))
            bank.materialize(bank.pack5(d),np.array(base['code']['P'],'u1'),12)
    out=dict(sha256=obj['sha256'],locked=locks,cpu_peak=proc['peak_host_bytes'])
    if rec.exists():
        r=read(rec)
        assert obj['sha256']==r['table_sha256']
        assert sorted(locks)==sorted(t['k'] for t in r['proof'])
        if deep:out['partial']=trace(folder,q,r['proof'])
    if obj['passes']:
        raw=read(folder/'table.raw.json')
        assert digest(path)==raw['original_receipt_sha256'] and raw['metrics_equal_exactly'] and raw['reference_reparsed']
        assert raw['sha256']==obj['sha256'] and raw['passes'] and raw['official']==obj['official']
        assert raw['process']['pid']!=obj['process']['pid'] and raw['process']['CUDA_VISIBLE_DEVICES']=='-1' and not raw['process']['torch_imported']
        assert np.array_equal((q>>6)^((q>>5)&1),gauge(len(q))[:,np.arange(75)%5])
        out['raw']=rel(folder/'table.raw.json')
        if (folder/'full/proof.json').exists():
            doc=read(folder/'full/proof.json')
            assert doc['all_rows'] and doc['archive_sha256']==obj['sha256']
            assert all(doc['rows'][v['k']]['trace_sha256']==v['trace_sha256'] for v in r['proof'])
            out['full']=trace(folder/'full',q,doc['rows'],True)
            assert out['full']['CCX']==doc['ccx'] and out['full']['max_width']==doc['max_width']
            assert out['full']['checked']==44190 and out['full']['mutations_rejected']==90
        else:assert not deep,rel(path)
    return out
def main():
    checkenv()
    resources=gpu()
    docs={}
    fast='--partial' in sys.argv
    for root in ('runs','hybrids'):
        for path in sorted((HERE/root).rglob('table.cpu.json')):
            rec=check(path,not fast)
            docs[rel(path)]=rec
            resources['max_cpu_reader_bytes']=max(resources['max_cpu_reader_bytes'],rec['cpu_peak'])
            print(rel(path),rec.get('full',{}).get('CCX','-'),flush=True)
    rep=dict(resources=resources,tables=len(docs),raw_confirmed=sum('raw' in v for v in docs.values()),
        full_passes=sum('full' in v for v in docs.values()),documents=docs,process=cpu_info())
    savejson(HERE/('audit_partial.json' if fast else 'audit.json'),rep)
    print(rep['tables'],rep['full_passes'],rep['raw_confirmed'],rep['process'],flush=True)
if __name__=='__main__':main()
