# SPDX-License-Identifier: Apache-2.0
"""Generate a local compressed source cache to reduce DrvFS random reads."""
import zipfile,hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent
def build():
    folder=here/'vendor/syed/dqi_source/src/controller_work'
    manifest=json.loads((here/'vendor_hashes.json').read_text())
    (here/'tmp').mkdir(exist_ok=True)
    with zipfile.ZipFile(here/'tmp/controller.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                b=path.read_bytes()
                assert hashlib.sha256(b).hexdigest()==manifest[path.relative_to(here).as_posix()]
                z.writestr(path.relative_to(folder).as_posix(),b)
if __name__=='__main__':build()

