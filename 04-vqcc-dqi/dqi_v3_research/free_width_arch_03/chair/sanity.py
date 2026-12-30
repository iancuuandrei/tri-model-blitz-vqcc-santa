# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joint as j
assert j.digest(j.R2/'RESEARCH.sha256')=='b3bcb585ee22934940a61fba424142f9dd0cdb35148c4cdb9d557aa16e6d2729'
n=0
for row in (j.R2/'RESEARCH.sha256').read_text().splitlines():
    h,name=row.split(maxsplit=1)
    f=(j.R2/name).resolve(strict=True)
    assert f.is_relative_to(j.R2) and f.suffix not in ('.kmx','.kmb') and j.digest(f)==h
    n+=1
assert n==84
assert j.source().shape==(102414,70) and j.extras().shape==(664,70)
assert j.receipt('frontier')['PROJECTED']['rows'][0]['price_T']==102228
print('VERIFIED',n,j.HERE3,j.budget3(),j.budget3(889,290),j.whole3(102228))
