"""Materialize only the pinned baseline source and the Python subset of its inner archive."""
import safety,zipfile,hashlib
from pathlib import Path
w=Path(__file__).resolve().parent
def unzip(file,sha,dest,inner=False):
    with file.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    with zipfile.ZipFile(file)as z:
        names=[]
        for i in z.infolist():
            n=i.filename
            assert (dest/n).resolve().is_relative_to(dest)
            assert Path(n).suffix.lower() not in ('.kmx','.kmb')
            if not inner or (n.startswith('dqi_source/src/') and n.endswith(('.py','.json','.dat','.txt')) and i.file_size<500000):
                names.append(n)
        z.extractall(dest,names)
unzip(w.parent/'dqi_astra_council5_build55_q889/source.zip','78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387',w/'clean')
unzip(w/'clean/vendor/dqi_source.zip','49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763',w/'clean/stack/conf_build',True)
