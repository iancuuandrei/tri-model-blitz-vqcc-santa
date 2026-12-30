# SPDX-License-Identifier: Apache-2.0
"""Independent static replay from serialized gates, word arrays, and pinned source references."""
from working_set import limit_rss,peak_rss
limit_rss(1040)
from receipt92 import *
from codes92 import pack,n26,bank
import sym87,hashlib,gzip
def physical_replay(ops,x,y):
    # Every active measurement bit is independent. Check the coefficient of each
    # individual phase indeterminate, both directions, for the full valid domain.
    translated=[['CZ',*op[1:]] if op[0]=='CZ_IF' else op for op in ops]
    return sym87.replay(translated,pack(x).tolist(),pack(y).tolist())
def trace(folder,q,rec):
    counts=0;directed=0;hmr=0;peak=0;hashes=[]
    for row in rec:
        p=folder/row['proof']
        assert digest(p)==row['trace_sha256']
        doc=json.loads(gzip.decompress(p.read_bytes()))
        k=row['k']
        assert doc['k']==k
        x=q[:,5*k-5:5*k] if k else np.zeros_like(q[:,:5])
        y=q[:,5*k:5*k+5]
        v=physical_replay(doc['ops'],x,y)
        assert v['ccx']==row['ccx'] and v['qubits']==row['nq']<=128
        counts+=v['ccx'];directed+=v['checked'];hmr+=v['hmr'];peak=max(peak,v['qubits'])
        hashes.append(row['trace_sha256'])
    return dict(ccx=counts,checked=directed,hmr=hmr,width=peak,hashes=hashes)
def confirm(path):
    rr=json.loads(path.read_text())
    folder=path.parent
    rec=json.loads((folder/'table.cpu.json').read_text())
    assert rec['sha256']==rr['table_sha256']==digest(folder/'table.npz')
    assert rec['input_sha256']==PINS and rec['passes']==exact_pass(rec['official'])
    assert rec['process']['CUDA_VISIBLE_DEVICES']=='-1' and not rec['process']['torch_imported']
    assert rec['process']['peak_host_bytes']<1.1*1024**3
    name=folder.parent.name
    prep=HERE/'prep'/name
    m=json.loads((prep/'meta.json').read_text())
    assert m['seed_sha256']==digest(prep/'seed.npz')
    assert m['mixed_bank_patch_ccx']==0
    z=np.load(prep/'seed.npz')
    with np.load(folder/'table.npz') as table:
        q=table['angle_words'];w=table['W'];e=table['tree_edges']
        assert np.array_equal(e,z['e']) and list(w.shape)==m['shape']
        assert q.shape==(len(z['u'])+76,75) and np.max(q)<128
        assert np.max(abs(decode(q[76:],e)-table['U'].reshape(-1,76)))<1.e-13
    entry=trace(folder,q,rr['proof'])
    assert [r['k'] for r in rr['proof']]==list(range(15-m['depth'],15))
    g=np.arange(76,len(q))
    assert np.array_equal((z['perm'][76:]-76)//w.shape[1],(g-76)//w.shape[1])
    assert np.array_equal(np.sort(z['perm'][:76]),np.arange(76))
    if m['kind']=='local':
        masks=m['code']['masks']
        assert sum(row[0] for row in masks)==m['d']
        for row in masks:
            assert n26.rk(row[1:1+row[0]]+[65535])==row[0]+1
        entry['last_bank_rank']=sum(n26.rk([col&((1<<((len(q)-1)%16+1))-1) for col in row[1:1+row[0]]]) for row in masks)
    else:
        p=np.asarray(m['code']['P'],'u1')
        head=70-5*m['depth']
        chain=q[:,head:].reshape(len(q),m['depth']+1,5)
        for k in range(m['depth']):bank.materialize(bank.pack5(chain[:,k]^chain[:,k+1]),p,12)
        if m['kind']=='plant':
            synd=bank.syndrome(chain,p)
            assert np.all(synd==synd[::16,0][np.arange(len(q))//16,None])
            assert not bank.null(p).reshape(-1,5,6)[:,:,3:].any()
    if 'paired_with' in m:
        mate=HERE/'prep'/m['paired_with']/'seed.npz'
        assert digest(mate)==m['shared_input']
        with np.load(mate) as base:
            for k in ('u','w','o','e','perm','baseq','guide','go','H'):
                assert np.array_equal(z[k],base[k])
        assert hashlib.sha256(((q[:,-5:]^q[:,-10:-5])&63).tobytes()).hexdigest()==m['frozen_d14_sha256']
        entry['matched_frozen_B14']=True
    entry['path']=rec['path']
    if (folder/'full/proof.json').exists():
        full=json.loads((folder/'full/proof.json').read_text())
        assert full['archive_sha256']==rec['sha256'] and [r['k'] for r in full['rows']]==list(range(15))
        entry['full']=trace(folder/'full',q,full['rows'])
        assert entry['full']['ccx']==full['ccx']
    return entry
def main():
    checkenv()
    drift=[]
    for path,sha in json.loads((HERE/'source_pins.json').read_text()).items():
        now=digest(HERE.parent/path)
        if now==sha:continue
        assert path=='chem_v4_council/council_02/c2_splitL_plsb_neon/v8_plsb_splitL_patch.py'
        start='def build_cross_lsb_rref'
        local=(HERE/'lsb92.py').read_text(encoding='utf-8-sig')
        remote=(HERE.parent/path).read_text(encoding='utf-8-sig')
        chunk=local[local.index(start):].strip()
        assert chunk==remote[remote.index(start):remote.index('def low_checks_matrix')].strip()
        part=hashlib.sha256(chunk.encode()).hexdigest()
        assert part=='b8da33fd52814f98a3c02305bbabb2e1f1560d20d2b833c2e5c66893f6337c3a'
        drift.append(dict(source=path,source_at_extraction=sha,current=now,used_function_equal=True,function_sha256=part))
    allrows=[]
    for path in sorted(HERE.glob('runs/*/*/recovery.json')):
        r=confirm(path)
        allrows.append(r)
        print(r['path'],r['ccx'],flush=True)
    ext=json.loads((HERE/'control85/cpu.json').read_text())
    assert digest(HERE/ext['path'])==ext['sha256']
    replay=trace(HERE/'control85',np.load(HERE/ext['path'])['angle_words'],ext['proof'])
    for p in (HERE/'prep').iterdir():
        assert (HERE/'runs'/p.name/'primary/table.cpu.json').exists(),p.name
    savejson(HERE/'audit.json',dict(records=allrows,source_drift=drift,external_control=replay,process=cpu_info(),
        tables=len(allrows),directed_locked=sum(r['checked'] for r in allrows),
        directed_full=sum(r['full']['checked'] for r in allrows if 'full' in r),errors=0))
if __name__=='__main__':main()
