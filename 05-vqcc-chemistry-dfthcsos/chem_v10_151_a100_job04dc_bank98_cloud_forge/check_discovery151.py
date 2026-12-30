# SPDX-License-Identifier: Apache-2.0
"""Small, isolated fixture. Uses real 04c/04d inputs and the full official verifier on Windows."""
import importlib,os,sys,shutil,tempfile
from pathlib import Path
assert '--cpu' in sys.argv and os.name=='nt'
m=importlib.import_module(next(Path.cwd().glob('job_04dc*.py')).stem)
args=m.parser()
np=m.np
assert 'torch' not in sys.modules
real=args.engine
backend=m.Backend(args,m.HERE/'check_discovery')
src=m.HERE.parent/'chem_v10_a100_overnight'
with tempfile.TemporaryDirectory(dir=m.HERE) as temp:
    args.engine=Path(temp)/'engine'
    args.backup=Path(temp)/'backup'
    def folder(sub,name,backup=True):
        folder=(args.backup if backup else args.engine/'runs')/sub/name
        folder.mkdir(parents=True,exist_ok=True)
        return folder
    for sub in m.SOURCES:
        (args.backup/sub).mkdir(parents=True)
    name='12_111_35'
    better=src/'job04d_winners'/name/'base_car5.npz'
    older=src/'job04c_winners'/name/'candidate.npz'
    shutil.copyfile(better,folder(m.SOURCES[3],name)/better.name)
    shutil.copyfile(older,folder(m.SOURCES[4],name)/older.name)
    shutil.copyfile(older,folder(m.SOURCES[5],name,False)/older.name)
    (folder(m.SOURCES[2],name)/'base_zc.npz').write_bytes(b'torn')
    with np.load(older) as z:
        np.savez(folder(m.SOURCES[0],name)/'base_car5.npz',**dict(dict(z),brot=np.int64(6)))
    name2='11_127_35'
    src2=src/'job04c_winners'/name2/'candidate.npz'
    shutil.copyfile(src2,folder(m.SOURCES[1],name2)/'base_zc.npz')
    scan=m.discover(args,backend)
    assert len(scan['tasks'])==2 and len(scan['rejected'])==2
    assert len(scan['probes'][name])==2 and scan['tasks'][0]['sha256']==m.sha(better)
    assert scan['tasks'][1]['sha256']==m.sha(src2)
    assert scan['tasks'][1]['strict_provenance']
    assert m.rss()<240000000 and 'torch' not in sys.modules
    m.write_json(m.HERE/'discovery_test.json',dict(status='PASS',fixture='temporary local and backup roots, actual 04c and 04d inputs, torn and six-bit negatives, one duplicate',
        peak_rss_bytes=m.rss(),script_sha256=m.sha(m.SELF),tasks=scan['tasks'],probes=scan['probes'],rejected=scan['rejected']))
    print('PASS',m.rss(),flush=True)
backend.close()
