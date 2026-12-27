# SPDX-License-Identifier: Apache-2.0
"""Generate and independently compare serialized diagnostic output with a reference receipt."""
from pathlib import Path
import json,sys,hashlib,os
def run(path):
    from generic import run as generate
    from emit import compile_folder
    from archive import package
    source=Path('../edit45-measured.npz')
    root=Path('work_diagnostic');root.mkdir()
    target=root/'bank47'
    generate(source,target)
    compile_folder(source,[target],'diagnostic')
    actual=package('diagnostic')
    expected=json.loads(Path(path).read_text())
    matches={k:h==expected['sha256'][k] for k,h in actual['sha256'].items()}
    report=dict(matches=matches,zip_sha256=actual['zip_sha256'],
                archive_identical=actual['zip_sha256']==expected['zip_sha256'])
    Path('comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    assert len(matches)==16 and all(matches.values()) and report['archive_identical']
    print('Byte-identical archive and 16/16 matched',flush=True)
if __name__=='__main__':run(sys.argv[1])
