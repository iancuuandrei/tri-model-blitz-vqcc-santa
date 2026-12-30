# SPDX-License-Identifier: Apache-2.0
"""Build the complete rank-62 source with native merged raw syndrome/endpoint cells."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;out=Path(sys.argv[sys.argv.index('--out')+1])
negative='--negative-fused-source' in sys.argv
if negative:sys.argv.remove('--negative-fused-source')
component=out/'code/component.py';raw=component.read_text();needle='inst = CE.install(V7)'
assert raw.count(needle)==1
raw=raw.replace(needle,"sys.path.insert(0,"+repr(str(HERE))+")\nimport inspect,textwrap,source_fusion_native as _fused_source\n_native_prefix=textwrap.dedent(_fused_source.patch(inspect.getsource(CE.Ext.prefix),"+str(negative)+"))\nexec(compile(_native_prefix,'<complete original fused raw syndrome>','exec'),CE.__dict__)\nCE.Ext.prefix=CE.prefix\n"+needle)
component.write_text(raw)
runner=HERE/'build_seed_repair.py'
exec(compile(runner.read_text(),str(runner),'exec'),dict(__name__='__main__',__file__=str(runner)))
