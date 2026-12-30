# SPDX-License-Identifier: Apache-2.0
"""Apply the rank-one Wronskian boundary to the production 889-qubit source."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
out=Path(sys.argv[sys.argv.index('--out')+1])
comp=out/'code/component.py';source=comp.read_text();mark='import confluent_ext as CE';assert source.count(mark)==1
prefix='sys.path.insert(0,'+repr(str(P))+')\nfrom rank_one_endpoint import install as _install_projected_boundary\n_install_projected_boundary()\n'
comp.write_text(source.replace(mark,prefix+mark))
parent=P/'build_whole_aligned.py';exec(compile(parent.read_text(),str(parent),'exec'),dict(__name__='__main__',__file__=str(parent)))
