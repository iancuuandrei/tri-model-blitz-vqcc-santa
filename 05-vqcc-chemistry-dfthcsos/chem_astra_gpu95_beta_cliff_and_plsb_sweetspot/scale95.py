# SPDX-License-Identifier: Apache-2.0
"""Fixed-word copy scaling diagnostic on a locally proven table."""
from scale94 import Copies
from receipt92 import *
from verify95 import read,validate
def main():
    checkenv()
    p=(HERE/sys.argv[1]).resolve();assert p.is_relative_to(HERE/'runs')
    dest=p.parent/(p.stem+'_scale');dest.mkdir()
    param=dict(np.load(p));old=read(p.with_suffix('.cpu.json'))
    assert digest(p)==old['sha256']
    f=p.parent/('proof' if p.stem=='initial' else p.stem+'.proof')/'proof.json'
    proof=read(f);validate(param['angle_words'],proof)
    fits=Copies(Raw(),param).optimize(dest)
    inp=load()
    for path in fits:
        q=Path(path);v=table(q,inp)
        assert np.array_equal(np.load(q)['angle_words'],param['angle_words'])
        v['fixed_words_sha256']=proof['word_sha256']
        v['projection_basis']=dict(status_tag='PROJECTED',ccx=proof['ccx'],proof=str(f.relative_to(HERE)).replace(chr(92),'/'),stage='before separate leader tuning')
        v['projection']=v['official']['lambda_eff']*405*proof['walk'] if v['passes'] else None
        savejson(q.with_suffix('.cpu.json'),v)
        print(q.name,v['official'],v['passes'],v['projection'],flush=True)
if __name__=='__main__':main()
