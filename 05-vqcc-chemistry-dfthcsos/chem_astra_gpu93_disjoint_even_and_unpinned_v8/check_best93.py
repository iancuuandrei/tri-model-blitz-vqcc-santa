# SPDX-License-Identifier: Apache-2.0
"""Reparse the selected archive, its raw reference and all gate streams in memory."""
from audit93 import *
def main():
    checkenv()
    rec=read(HERE/'independent_best.json')
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    f=HERE/rec['path']
    r=table(f,(ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()))
    assert r['passes'] and r['official']==rec['official'] and r['sha256']==rec['sha256']
    bundle=read(f.parent/'full/proof.json')
    assert bundle['archive_sha256']==r['sha256']
    q=np.load(f)['angle_words']
    v=trace(f.parent/'full',q,bundle['rows'],True)
    assert v==read(HERE/'RESULTS.json')['best_15_loader_proof']
    assert v['CCX']==sum(t['ccx'] for t in bundle['rows'])
    s=r['resources'];cost=r['official']['lambda_eff']*s['Q']*(s['T_nl']+2*v['CCX'])
    assert cost==read(HERE/'RESULTS.json')['best']['projected_score']
    print(dict(archive=r['sha256'],metrics=r['official'],CCX=v['CCX'],directed=v['checked'],mutations=v['mutations_rejected'],
        peak_width=v['max_width'],projected_score=cost,process=cpu_info()))
if __name__=='__main__':main()
