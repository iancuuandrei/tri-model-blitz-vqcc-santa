# SPDX-License-Identifier: Apache-2.0
"""Import the local, pinned source-only compiler, including upstream notices."""
import hashlib, json, zipfile
from pathlib import Path
src=Path(__file__).resolve().parent.parent/'dqi_astra_q889_grand_fusion'/'source.zip'
prefix='04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion/'
digest=hashlib.sha256(src.read_bytes()).hexdigest()
assert digest=='0bb91dda61cd4b7b36cb6ac82939b86eba0531d833fa740323ef7ce2372bd4f8'
manifest={}
omit={'get_engine.py','bundle.py','rebuild.sh','METHOD.md','pick.py','results.py','show.py','audit_source.py','check_kit.py','width_study.py'}
with zipfile.ZipFile(src) as z:
    for name in z.namelist():
        if not name.startswith(prefix):continue
        rel=Path(name[len(prefix):])
        if rel.name in omit:continue
        assert '..' not in rel.parts and not rel.is_absolute() and rel.suffix not in ['.kmx','.kmb','.exe','.so']
        rel.parent.mkdir(exist_ok=True,parents=True)
        with rel.open('xb') as f:f.write(z.read(name))
        manifest[rel.as_posix()]=hashlib.sha256(rel.read_bytes()).hexdigest()
Path('parent_source.json').write_text(json.dumps(dict(parent=digest,files=manifest),indent=2))
