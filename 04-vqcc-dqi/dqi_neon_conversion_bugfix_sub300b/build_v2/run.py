# SPDX-License-Identifier: Apache-2.0
import os,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
src=here/'fixed_input/runs/20261119T035200Z-dqi-split-finish/terminal_jet_latest.py'
sys.argv=[str(src),'--src',str(here/'conf_build'),'--official',str(here.parents[2]/'data/official'),'--out',str(here)]
sys.argv.extend('--rank62 --norm-pay --free-norm-pay --first-tail 17 --native-seed --terminal-guard --unconditional-scalar --cut 15 --base joint --variant timed-mask --consume-units --fuse-phase'.split())
sys.argv.append('--raw-only')
exec(compile(src.read_text(),str(src),'exec'),dict(__name__='__main__',__file__=str(src)))
