# SPDX-License-Identifier: Apache-2.0
"""Replay the quicker 3+8 route under a new root, then compare all outputs."""
from wideprefix import *
def verify(reference):
    root=Path.cwd()
    table=(root/'../direct45-measured.npz' if '--early' in sys.argv else root/'diagnostic/submission.npz').resolve(strict=True)
    os.environ.update(LOAD_NPZ=str(table),TEMP=str(root),TMP=str(root),USE_PAD='1',USE_JOINT='1')
    dest=root/'independent38'
    dest.mkdir()
    for k in range(15):
        process(root,table,k,dest)
        print('independent loader',k,flush=True)
    name='diagnostic_wide'
    compile_folder(table,[Path('independent38')],name)
    rec=package(name)
    expected=json.loads(Path(reference).read_text())
    matches={k:h==expected['sha256'][k] for k,h in rec['sha256'].items()}
    report=dict(matches=matches,zip_sha256=rec['zip_sha256'],archive_identical=rec['zip_sha256']==expected['zip_sha256'])
    Path('wide-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    assert all(matches.values()) and len(matches)==16 and report['archive_identical']
    print('Independent rebuild identical',flush=True)
if __name__=='__main__':verify(sys.argv[1])
