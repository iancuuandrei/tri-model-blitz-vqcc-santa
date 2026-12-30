# SPDX-License-Identifier: Apache-2.0
"""Package sources and complete, independently rechecked integer grids."""
from pathlib import Path
import os,json,sys,hashlib,zipfile,csv
from readback import HERE,digest,PINS
from resources import COST_PIN,VERIFY_PIN
from physics import savejson
def read(p):return json.loads(p.read_text())
def create(name,paths):
    dest=HERE/name
    files=sorted(set(paths))
    names=[p.relative_to(HERE).as_posix() for p in files]
    hashes=[f'{digest(p)}  {s}\n' for p,s in zip(files,names)]
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p,s in zip(files,names):
            assert p.is_file() and p.resolve().is_relative_to(HERE)
            z.write(p,s)
        z.writestr('CONTENTS.sha256',''.join(hashes))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert z.namelist()==names+['CONTENTS.sha256']
        for p,s in zip(files,names):
            assert hashlib.sha256(z.read(s)).hexdigest()==digest(p)
    print(name,len(files),dest.stat().st_size,digest(dest))
def main():
    report=read(HERE/'final_readbacks.json')
    physical=read(HERE/'post_sign_chemistry.json')
    assert len(report)==len(physical['archives'])
    observed={z['archive']:z['archive_sha256'] for z in report}
    assert observed=={z['path']:z['sha256'] for z in physical['archives']}
    files=sorted(HERE.glob('submission_*.npz'))+sorted((HERE/'variants').glob('submission_*.npz'))
    assert observed=={f.relative_to(HERE).as_posix():digest(f) for f in files}
    for path in files:
        assert digest(path)==read(path.with_suffix('.constraints.json'))['sha256']==read(path.with_suffix('.widths.json'))['sha256']
    assert read(HERE/'resources.json')['device_last_MiB']==0
    assert not read(HERE/'resources.json')['in_progress']
    for j in map(json.loads,(HERE/'helpers.jsonl').read_text().splitlines()):
        assert j['peak_commit']<1500000000 and j['peak_rss']<500000000 and not j['torch']
    src='''apex audit_vectors build bundle certify chain chart cholesky codes cold compact cotrain coupled
    deep_lock diagnose_widths duo endgame experiment fine flat focus follow gauge geometry grouped joint joint_moves
    monitor offset_fit order ordinary_extra orientation paired parallel_fit physical_verify physics provenance proxy push quantize
    readback relock report_data resources restore schedule scoreboard scout serial sharp sitecustomize
    states strict12 surface sweep tables test_chain test_stack topology train transition trees trim
    v5_guided variants verify_tables working_set'''.split()
    docs=[HERE/n for n in ('LICENSE','NOTICE','REPRODUCE.md','DEPENDENCIES.json')]+[p for p in (HERE/'notices').rglob('*') if p.is_file()]
    source=[HERE/(n+'.py') for n in src]+[HERE/n for n in ('chain.cpp','trellis.cpp','involution61.cpp')]+docs
    assert not any(p.suffix in ('.npz','.npy','.dll') for p in source)
    create('source.zip',source)
    aux=[HERE/n for n in ('RESULTS.md','releases.csv','all_releases.csv','candidate_ledger.csv','continuous.csv','probes.csv',
        'training.csv','chemistry.csv','workers.csv','devices.csv','gpu_final.csv','resources.json','shapes.csv','final_readbacks.json',
        'post_sign_chemistry.json','comparison.html','diagnostic_widths.csv','cpu_helpers.jsonl')]
    tables=[]
    for f in files:
        tables.extend(p for p in f.parent.glob(f.stem+'.*') if p.is_file())
    create('verified_tables.zip',tables+docs+aux)
if __name__=='__main__':main()



