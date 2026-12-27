# SPDX-License-Identifier: Apache-2.0
"""Package a deterministic generator and check archived receipts against the exact release bytes."""
import sys,json,hashlib,zipfile,statistics,shutil,re
from pathlib import Path
w=Path(__file__).resolve().parent
s=w/'src'
o=s/'output'
l=w/'logs'
out=w/'out'
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def get(p):return json.loads(p.read_bytes())
def put(p,t):p.write_text(t.strip()+'\n',encoding='utf-8',newline='\n')
def pack(path,files):
    with zipfile.ZipFile(path,'w') as stream:
        for key,data in sorted(files.items()):
            assert not key.startswith('/') and '..' not in key.split('/')
            item=zipfile.ZipInfo(key,(2026,12,26,0,0,0))
            item.create_system=3
            item.external_attr=(0o100755 if key.endswith('.sh') else 0o100644)<<16
            stream.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(path) as a:
        assert a.testzip() is None
        assert set(files)==set(a.namelist())
        assert all(a.read(k)==b for k,b in files.items())
    print(path.name,len(files),sha(path))
def source():
    fs={}
    for p in s.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(s)
        if len(rel.parts)>1 and rel.parts[0] not in ('vendor','LICENSES'):continue
        if p.name=='MANIFEST.sha256':continue
        if p.suffix in ('.py','.ps1','.sh','.cpp'):
            assert 'SPDX-License-Identifier: Apache-2.0' in p.read_text(encoding='utf8')[:160],p
        else:assert rel.parts[0]=='LICENSES' or p.name in ('LICENSE','NOTICE','README.md','METHOD.md','expected.sha256'),rel
        fs[rel.as_posix()]=p.read_bytes()
    assert all(not name.endswith(('.kmb','.kmx','.dll','.npy','.npz','.exe')) for name in fs)
    put(s/'MANIFEST.sha256',''.join(digest(b)+'  '+name+'\n' for name,b in sorted(fs.items())))
    fs['MANIFEST.sha256']=(s/'MANIFEST.sha256').read_bytes()
    pack(w/'source.zip',fs)
    for k in ('NOTICE','LICENSE'):shutil.copyfile(s/k,w/k)
    for k in ('invsqrt.kmb','invsqrt.kmx','stages.json'):assert sha(out/k)==sha(o/k)
    with zipfile.ZipFile(w/'source.zip') as archive:
        for name in ('win_clean','linux_clean'):
            p=w/name
            p.mkdir(exist_ok=True)
            assert all((p/filename).resolve().is_relative_to(p) for filename in archive.namelist())
            archive.extractall(p)
def verify_archives():
    checks={}
    for rel in ['invsqrt.kmb','invsqrt.kmx','parent.kmx','stages.json']:
        data={name:sha(w/name/'output'/rel) for name in ('src','isolated','win_clean','linux_clean')}
        assert len(set(data.values()))==1
        checks[rel]=data
    for name in ('win_clean','linux_clean'):
        with zipfile.ZipFile(w/'source.zip') as archive:
            for file in archive.namelist():
                assert (w/name/file).read_bytes()==archive.read(file),file
    put(l/'rebuilds.json',json.dumps(dict(source_sha256=sha(w/'source.zip'),matches=checks),indent=2))
    print('All four artifacts reproduced byte for byte')
def evidence():
    verify_archives()
    h=sha(out/'invsqrt.kmb');t=sha(out/'invsqrt.kmx')
    assert h==sha(o/'invsqrt.kmb') and t==sha(o/'invsqrt.kmx')
    screen=get(o/'vqk.json');a=get(o/'alloutcome.json')
    assert screen['status']=='PASS' and screen['circuit_sha256']==h and screen['failed_shots']==0 and screen['verified_shots']==3133452
    assert a['child']==t[:12] and a['parent']==sha(o/'parent.kmx')[:12] and a['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
    assert a['n_rows']==3133452 and not a['uncovered_targets'] and not a['targets_skipped']
    proof=get(o/'measurement_proof.json');domain=get(o/'domain.json')
    assert proof['domain']==domain['rows']==3133452 and proof['residual_signs']==0
    assert proof['kmx_sha256']==domain['kmx_sha256']==t
    assert all(r['input_restored'] and r['scratch_clean'] for r in [proof,domain])
    assert domain['phase_mismatches']==domain['mask_mismatches']==domain['carry_mismatches']==0
    off=o/'official';st=get(off/'summary.json')
    assert st['complete'] and st['beats_62837_70'] and st['total_shots']==601622784
    assert st['circuit_sha256']==h
    rows=[];cost=[]
    for i,expected in enumerate(['','wave11-q36-A','wave11-q36-B']):
        r=get(off/f'verify_{i}.json');m=get(off/f'command_{i}.json')
        assert r['circuit_sha256']==m['circuit_sha256']==h
        assert r['verified_shots']==200540928 and r['status']=='PASS' and r['num_qubits']==36 and m['salt']==expected
        assert m['verifier_sha256']=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
        assert m['returncode']==0 and m['address_limit_mib']==960 and len(m['cpus'])==2 and m['peak_rss_kib']<1048576
        args=m['cmd']
        for k,v in [('--max-workers','2'),('--salt',expected),('--shots-per-x','64'),('--n-p','10')]:
            assert args[args.index(k)+1]==v
        assert st['results'][i]==dict(salt=expected,**r)
        rows.append('| {} | 200,540,928 | {:.9f} | {:,.9f} | {:,.1f} | {:,} |'.format(expected or 'Empty',r['toffoli_count'],r['score'],m['elapsed'],m['peak_rss_kib']))
        cost.append(r['score'])
    mean=statistics.mean(cost)
    assert mean==st['score_mean'] and max(cost)==st['score_max']
    summary=f"""# Local official results

**All three salts passed** on the same KMB. The mean score was **{mean:,.9f}**, a reduction of **{62837.700187814-mean:,.6f}** from the #41 three-salt mean. The worst run scored **{max(cost):,.9f}**. All three missed 61,500, 60,000 and the supplied 58,597.44 benchmark.

| Salt | Shots | Mean products | Score | Seconds | Peak process RSS in KiB |
|---|---:|---:|---:|---:|---:|
"""+"\n".join(rows)+f"""

Each serial invocation used the unmodified Google verifier in WSL under the project interpreter. The verifier ran with two workers pinned to CPUs 10 and 12, 64 shots per legal input and batches of 5,376. The launcher and each descendant inherited a 960 MiB virtual address limit. GNU time reports the peak for a process. The three receipts cover 601,622,784 simulated shots. This is local verification with no upload.

| Artifact | SHA-256 |
|---|---|
| KMB | {h} |
| KMX | {t} |
| Source archive | {sha(w/'source.zip')} |
| Official verifier | {m['verifier_sha256']} |
| Kickmix | {m['engine_sha256']} |

Independent Windows and WSL builds from the source archive reproduced both final files, the unsimplified parent and the stage ledger byte for byte. The evidence includes the raw official JSON, commands, timing, empty stderr files where applicable, all-input checks, sign proof, experimental logs and rebuild receipts.

"""
    extra="""
## Additional two-digit parking test

I also let each of the three high classes apply its own permutation of the two lowest dividend bits, keeping class seven fixed. The saturated code must distinguish x, 4x and their further legal powers-of-four relatives when the normalized mantissa is identical. Removing duplicate assignments on unused symbols and excluding collisions left 24 distinct admissible mappings on the 255 affected inputs. For arithmetic biases -3 through -6 all 96 free-intercept LPs already had negative margins on a necessary subset of 356 legal inputs. The largest numerical bound was -58,488,475,006.7 units. This screen uses the original routing and the true exponent for all inputs. It does not cover changing other digits, adding other controls or recoding the three exceptional inputs. The evidence includes research/permute.py and logs/permute.jsonl.

## Repeated carry phases

The frozen instruction stream has 174 guarded product instructions controlled by 117 distinct measurement bits. I packed the value at each of those measurements for all 3,133,452 legal inputs along the zero-outcome data path. These functions have rank 117 modulo constants over GF(2). No two are equal or complementary, so XORing duplicate signs on those raw measured functions offers no additional savings. There are already 21 instructions suppressing shorter repairs. This check is limited to the current measured functions. A different carry frame or holding a different wire could expose further reuse. The evidence includes research/repairs.py and logs/repairs.json.
"""
    put(w/'METHOD.md',summary+(s/'METHOD.md').read_text(encoding='utf-8')+extra)
    fs={}
    for name in ('permute.py','repairs.py'):fs['research/'+name]=(w/'research'/name).read_bytes()
    for p in o.rglob('*'):
        if p.is_file() and p.name not in ('invsqrt.kmb','invsqrt.kmx'):
            fs['output/'+p.relative_to(o).as_posix()]=p.read_bytes()
    for p in l.iterdir():
        if p.is_file() and not p.name.startswith('trial') and p.name not in ('aux.txt','proj.txt'):
            fs['logs/'+p.name]=p.read_bytes()
    for k in ('METHOD.md','LICENSE','NOTICE','release.py'):fs[k]=(w/k).read_bytes()
    for k in ('MANIFEST.sha256','expected.sha256'):fs[k]=(s/k).read_bytes()
    for k in ('stages.json','build.json'):fs['parent41/'+k]=(w/'base41'/'output'/k).read_bytes()
    fs['EVIDENCE.sha256']=''.join(digest(b)+'  '+name+'\n' for name,b in sorted(fs.items())).encode('ascii')
    pack(w/'evidence.zip',fs)
    files=['out/invsqrt.kmb','out/invsqrt.kmx','out/stages.json','source.zip','evidence.zip','METHOD.md','LICENSE','NOTICE','release.py']
    put(w/'SHA256SUMS.txt',''.join(sha(w/k)+'  '+k+'\n' for k in files))
    for line in (w/'SHA256SUMS.txt').read_text().splitlines():
        d,k=line.split('  ');assert d==sha(w/k)
    print(summary)
if __name__=='__main__':dict(source=source,rebuilds=verify_archives,evidence=evidence)[sys.argv[1]]()


