"""Collect numerical, algebraic and compilation evidence. No judge flags are synthesized."""
from pathlib import Path
import math,hashlib,json,re,zipfile
def read(name):return json.loads(Path(name).read_text())
def sha(name):
    with open(name,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def validate_loader(name):
    root='loader/'+name
    p=read(root+'.proof.json');r=read(root+'.receipt.json')
    neg=read(root+'.negative.json')
    assert len(p['loaders'])==15 and neg['mutations_rejected']==240 and r['max_qubits']<=128
    assert sum(r['per_k'])==p['ccx_per_pass']==neg['ccx']==r['ccx_pass']
    assert all(x['clean_workspace'] and x['arbitrary_target_bits']==35 and x['phase_coefficients_zero'] and x['z_pow']==x['word_controls']==0 and x['valid_addresses']==1219 for x in p['loaders'])
    assert r['sha256']['submission.npz']==sha('edit45-measured.npz')
    assert r['zip_sha256']==sha(root+'.zip')
    with zipfile.ZipFile(root+'.zip') as z:
        assert len(z.infolist())==16 and z.testzip() is None
        for key,digest in r['sha256'].items():assert hashlib.sha256(z.read('dfthcsos/'+key)).hexdigest()==sha(root+'/'+key)==digest
    return dict(name=name,ccx_pass=r['ccx_pass'],per_k=r['per_k'],max_qubits=r['max_qubits'],hmr=r['hmr'],
                loaders=15,rejections=neg['mutations_rejected'],word_controls=0,z_pow=0,sha256=r['zip_sha256'])
def witness():
    z=read('live-rectangles.json')
    assert z['sha256']==sha('edit45-measured.npz')
    assert all(row['rank_floor']==[30,30] for row in z['loaders'])
    return dict(dead=z['dead'],size=z['cells'],rank_floor_per_split=30,max_control_delta=z['random_check_max'])
def math_table():
    out=read('official-math.json')
    for f in ('extra-official.json','middle-official.json','last-official.json'):
        if Path(f).is_file():
            other=read(f)
            assert all(other[k]==out[k] for k in ('verify_sha256','math_sha256','fcidump_sha256','fixed_sha256'))
            out['metrics'].update(other['metrics'])
            if 'continuous_only' in other:out['continuous_only']=other['continuous_only']
    return out
def main():
    source=math_table()
    measured=source['metrics']
    b=read('bounds.json')
    if Path('strong-bound.json').exists():b['strongedit']=read('strong-bound.json')
    # One-body words, offsets and coefficients can change while U and its
    # tree stay byte-identical. Only then carry the fixed-word relaxation over.
    for x,y in [('strongedit','tight45_0'),('edit48','clean/pos48'),('edit45','clean/pos45')]:
        if not Path(y+'-measured.npz').exists():continue
        with zipfile.ZipFile(x+'-measured.npz') as u,zipfile.ZipFile(y+'-measured.npz') as v:
            for entry in ['U.npy','tree_edges.npy']:
                assert u.read(entry)==v.read(entry),(x,y,entry)
        name=str(Path(y))
        b[name]=dict(b[x],same_projectors_as=x,achieved_mHa=source['metrics'][name]['error_2']*1000)
    limits=witness()
    compiled=[validate_loader(k) for k in ('diagnostic','diagnostic_wide') if Path('loader/'+k+'.negative.json').is_file()]
    stages=read('screen.json')
    original=read('continuous.json')
    strict=read('clean/strict-continuous.json') if Path('clean/strict-continuous.json').is_file() else []
    replay=read('clean/reproduced.json')
    expected=read('expected.json')
    for f,q in replay.items():
        real=sha('clean/'+f)
        assert q['sha256']==real
        if f in expected:
            assert real==expected[f]==sha(f)
            q['identical']=True
    proof={}
    for key in ['comparison','wide-comparison']:
        f=Path('clean/loader/'+key+'.json')
        if f.exists():
            z=read(f);assert z['archive_identical'] and all(z['matches'].values()) and len(z['matches'])==16
            proof[key]=z
    rows={key:v for key,v in measured.items() if not key.startswith('direct_')}
    assert len([1 for key in measured if key.startswith('direct_')])==14
    assert not any(row['pass_chemistry'] for row in measured.values())
    counts={}
    log=Path('polish.log').read_text()
    for part in log.split('polish full')[1:]:
        edits=[tuple(map(int,m)) for m in re.findall(r'edits \d+ (\d+) pairs (\d+)',part.split('start edit45')[0])]
        counts[part[:2]]=dict(accepted_moves=sum(x[0] for x in edits),paired_moves=sum(x[1] for x in edits))
    result=dict(status='FAILED_CHEMISTRY',official_salts_run=0,verified_shots=0,official_score=None,
        uploaded=False,source=source,continuous=original,continuation=strict,rounding=stages,
        continuous_tolerance=read('tolerant.json') if Path('tolerant.json').exists() else [],
        middle=read('middle.json') if Path('middle.json').exists() else {},
        edits=counts,bounds=b,diagnostic_compilers=compiled,dead=limits,cold_replay=replay,
        diagnostic_comparison=proof)
    Path('RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Recorded',len(rows),'trained measurements, 14 direct trees,',len(compiled),'compiler proofs,',len(replay),'cold matches')
    for k,v in rows.items():print(k,*[round(v[j]*1000,7) for j in ('error_1','error_2')],v['lambda_eff'])
    print(counts,compiled)
if __name__=='__main__':main()
