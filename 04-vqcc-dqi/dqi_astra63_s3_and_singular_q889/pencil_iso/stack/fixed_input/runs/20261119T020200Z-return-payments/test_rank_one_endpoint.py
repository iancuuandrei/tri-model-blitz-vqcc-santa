# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import rank_one_endpoint
rank_one_endpoint.install()
source=P/'test_aligned_native.py'
exec(compile(source.read_text(),str(source),'exec'),dict(__name__='__main__',__file__=str(source)))
