# SPDX-License-Identifier: Apache-2.0
"""Retain the best already archived endgame state if an optional boundary refinement stopped."""
from endgame import *
from certify import verify_release
from pathlib import Path
if __name__=='__main__':
    name=sys.argv[1]
    folder=HERE/'runs'/name/'endgame'
    recs=[json.loads(path.read_text()) for path in folder.glob('candidates/*/dfthc_math.json')]
    best=min(recs,key=rank)
    assert best['gate']
    p=folder/'candidates'/best['stage']/'candidate.npz'
    assert best['archive_sha256']==digest(p)
    dst=HERE/('submission_'+STEMS[name]+'.npz')
    if not dst.exists():shutil.copyfile(p,dst)
    assert digest(dst)==digest(p)
    fresh=verify_release(dst,check_base=True,repeat=True)
    assert fresh['official']==best['official'] and fresh['post_sign']==best['post_sign']
    savejson(dst.with_suffix('.json'),dict(fresh,source=p.relative_to(HERE).as_posix()))
    savejson(folder/'best.json',best)
    savejson(folder/'report.json',dict(name=name,shape=best['shape'],best=best,published=[dst.name],device='cpu',stopped_at='normalization_boundary',rechecked=True))
    print(best['stage'],best['official'])
