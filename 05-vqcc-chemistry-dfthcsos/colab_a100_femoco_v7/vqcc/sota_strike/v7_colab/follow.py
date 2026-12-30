# SPDX-License-Identifier: Apache-2.0
"""GPU continuation from a V5 projected candidate. Every hard probe obeys its code."""
from apex import np, HERE, json, digest, gpu, splitmass, layout, savejson, decode, tensor
from quantize import Guided
from relock import angular_costs
from v5_guided import FixedBook, guided_class, relock
from tables import Checks

def train_follow(raw,native,log,name,source,steps='150'):
    prev=log.path.parent/source
    report=json.loads((prev/'report.json').read_text())
    path=HERE/report['path']
    assert path.resolve().is_relative_to(prev.resolve())
    assert digest(path)==report['best']['archive_sha256']
    book=FixedBook(path)
    meta=json.loads(path.with_suffix('.constraints.json').read_text())
    assert meta['parent']==json.loads((HERE/('submission_'+'_'.join(map(str,book.w.shape))+'.json')).read_text())['archive_sha256']
    r,b,c=book.w.shape
    tie=layout(r)[0]
    with Checks(log) as checks:
        eng=guided_class(Guided,gpu)(raw,tie,book.tree,c,native,log)
        eng.replay_radius2=.0009
        eng.checks=checks
        def probe(it,q,w):
            book.check(q)
            y=tensor(decode(q,book.tree),w,tie)
            log('probe',wave=it,e2_mHa=1000*np.linalg.norm(y.T@y-raw.M),
                changed=int((q!=book.q[76:]).sum()))
        if steps=='deep':
            from deep_lock import focused
            q,w=focused(eng,book,probe)
        else:
            q,w=relock(eng,book,angular_costs,splitmass,steps=int(steps),probe=probe)
        rec=checks.trial(eng,'relock_book',q,w,book.q[:76])
        archive=checks.path/rec['stage']/rec['archive']
        book.check(np.vstack((book.q[:76],q)),0)
        savejson(archive.with_suffix('.constraints.json'),dict(meta,sha256=digest(archive)))
        del eng
    return dict(status='book_locked',parent_sha256=digest(path),best=rec,path=str(archive.relative_to(HERE)))


