# SPDX-License-Identifier: Apache-2.0
from core141 import *
from dfthcsos import verify as ver
import zipfile, shutil
release=root/'release'
fam=json.loads(Path('family.json').read_text())
race=json.loads(Path('race.json').read_text())
assert len(race)==15
for i,r in enumerate(race):
    assert i==r['k']
    chosen=next(x for x in r['results'] if x['source']==r['winner'])
    assert gd.sha256_file(release/f'angle_k_{i}.kmb')==chosen['verify']['sha256']
shutil.copyfile(root/'LICENSE',release/'LICENSE')
notice="""FeMoCo76o113e DF-THC-SOS | V10-TITAN 141 | 2026
SPDX-License-Identifier: Apache-2.0

New CPU refit of the numerical input to Astra 134. Its angle words and
tree remain unchanged. The coefficients have been optimized locally.
Refit tools adapt the Apache-2.0 work of #113 and #140. The loader
schedules were raced against #140. The upstream notices below describe
the original distributions. The verifier and data remain external.

--- Astra 134 ---
"""
(release/'NOTICE').write_text(notice+(gd.DIR_134/'src/NOTICE').read_text(encoding='utf8'),encoding='utf8',newline='\n')
files=['submission.npz']+[f'angle_k_{i}.kmb' for i in range(15)]+['tree_edges.npy','LICENSE','NOTICE']
assert sorted(files)==sorted(x.name for x in release.iterdir())
audit=ver.verify(release,format='kmb',shots_per_address=64,salt='v10-141-CPU')
print(audit,flush=True)
gd.safe_dump_json('official.json',dict(official=audit,peak=gd.peak_rss_bytes()))
assert audit['status']=='PASS' and audit['score']<259119820.09587416
assert audit['submission_sha256']==fam['family']['submission_or_family_sha256']
assert abs(audit['score']-fam['score']['walk_score'])<1e-4
with zipfile.ZipFile('best.zip','w') as archive:
    for fn in files:
        info=zipfile.ZipInfo(fn,(2026,1,1,0,0,0));info.create_system=0
        archive.writestr(info,(release/fn).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile('best.zip') as archive:
    assert archive.testzip() is None and archive.namelist()==files
    assert all(archive.read(k)==(release/k).read_bytes() for k in files)
print(gd.sha256_file('best.zip'),gd.peak_rss_bytes(),flush=True)
import faults141
faults141.main()
