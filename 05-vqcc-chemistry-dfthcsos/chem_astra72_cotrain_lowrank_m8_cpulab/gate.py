# SPDX-License-Identifier: Apache-2.0
"""Single-process official gate, including recorded negative controls."""
from real import materialize
from lab import *
def verify(path,raw):
    d=load(path)
    if 'angle_words' not in d:
        d=materialize(np.vstack((d['one'],d['q'])),d['w'],d['o'],d['tree'])
    r=evaluate(d,raw)
    r.update(archive=path,sha256=sha(path),pins=pins)
    dump(Path(path).with_suffix('.official.json'),r)
    print(path,encode(r['metrics']),r['passed'],r['system'],flush=True)
if __name__=="__main__":
    raw=reference()
    for path in sys.argv[1:]:verify(path,raw)