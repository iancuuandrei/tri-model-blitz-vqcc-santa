# SPDX-License-Identifier: Apache-2.0
"""Build a local Windows Kickmix from the included Apache-2.0 Qualtran sources."""
from pathlib import Path
import os,runpy,sys,shutil,json,hashlib
import pybind11.setup_helpers as helpers
here=Path(__file__).resolve().parent
src=here/'native_sources'
work=here/'tmp/native_src'
d=json.loads((here/'native_hashes.json').read_text())
for name,sha in d.items():
    p=src/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    dest=work/name; dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(p,dest)
os.chdir(work)
os.environ.update(NPY_NUM_BUILD_JOBS='2',MAX_JOBS='2')
# The upstream setup module requests an unrestricted thread pool.
helpers.ParallelCompile=lambda: type('Single',(),{'install':lambda self:None})()
sys.argv=['setup.py','build_ext','--parallel=2','--inplace']
runpy.run_path('setup.py',run_name='__main__')

